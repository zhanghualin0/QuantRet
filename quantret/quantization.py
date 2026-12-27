"""Round-to-nearest (RTN) fake quantization for post-training evaluation.

Quantized values are dequantized back to the working dtype, so the model runs
unchanged while every quantized tensor lies on a uniform integer grid.

    W   symmetric, one scale per output channel, clipping threshold chosen per
        channel to minimize the L_p reconstruction error;
    A   dynamic affine quantization of each linear-layer input, one range per
        token (one range per token and head at the attention output projection);
    KV  dynamic affine quantization of keys and values, one range per token
        and key-value head.

Ranges are fitted in FP32.  Vocabulary weights and learned scales stay
unquantized.
"""

from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn
from torch import Tensor

from .retraction import READER_SUFFIXES, WRITER_SUFFIXES

# The seven linear layers of every block.
LINEAR_SUFFIXES = tuple(name.removesuffix(".weight") for name in READER_SUFFIXES + WRITER_SUFFIXES)


def block_linears(model: nn.Module) -> list[tuple[str, nn.Linear]]:
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and name.endswith(LINEAR_SUFFIXES)
    ]


@torch.no_grad()
def quantize_weight_per_channel(
    weight: Tensor,
    bits: int = 4,
    norm: float = 2.4,
    grid: int = 100,
    max_shrink: float = 0.8,
) -> Tensor:
    """Symmetric RTN with one scale per output channel (row).

    Integers lie in [-2^(bits-1), 2^(bits-1) - 1].  For every row, the clipping
    thresholds r * (1 - i / grid), i = 0, ..., max_shrink * grid - 1, with
    r = max|w|, are searched for the smallest error sum |Q(w) - w|^norm.
    """
    rows = weight.float().reshape(weight.shape[0], -1)
    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax - 1
    radius = rows.abs().amax(dim=1).clamp_min(1e-5)
    best_scale = radius / qmax
    best_error = torch.full_like(radius, float("inf"))
    for index in range(int(max_shrink * grid)):
        scale = (radius * (1.0 - index / grid) / qmax).clamp_min(1e-8)
        dequantized = torch.round(rows / scale[:, None]).clamp(qmin, qmax) * scale[:, None]
        error = (dequantized - rows).abs().pow(norm).sum(dim=1)
        improved = error < best_error
        best_error = torch.where(improved, error, best_error)
        best_scale = torch.where(improved, scale, best_scale)
    quantized = torch.round(rows / best_scale[:, None]).clamp(qmin, qmax) * best_scale[:, None]
    return quantized.reshape(weight.shape).to(dtype=weight.dtype)


@torch.no_grad()
def fake_quant_affine(x: Tensor, bits: int = 4, group_size: int | None = None) -> Tensor:
    """Dynamic affine RTN along the last axis; every range includes zero.

    One range covers the whole last axis, or each consecutive ``group_size``
    entries of it.
    """
    width = x.shape[-1]
    if group_size is not None:
        if width % group_size != 0:
            raise ValueError(f"last dimension {width} is not divisible by group_size {group_size}")
        work = x.float().reshape(-1, width // group_size, group_size)
    else:
        work = x.float().reshape(-1, width)
    qmax = 2**bits - 1
    zero_tensor = torch.zeros((), device=x.device)
    lower = torch.minimum(work.amin(dim=-1, keepdim=True), zero_tensor)
    upper = torch.maximum(work.amax(dim=-1, keepdim=True), zero_tensor)
    empty = (lower == 0) & (upper == 0)
    lower = torch.where(empty, torch.full_like(lower, -1.0), lower)
    upper = torch.where(empty, torch.full_like(upper, 1.0), upper)
    scale = (upper - lower).clamp_min(1e-8) / qmax
    zero_point = torch.round(-lower / scale)
    quantized = torch.round(work / scale).add(zero_point).clamp(0, qmax)
    return ((quantized - zero_point) * scale).reshape_as(x).to(dtype=x.dtype)


@torch.no_grad()
def quantize_weights_(model: nn.Module, bits: int = 4) -> int:
    """Quantize the seven linear weight matrices of every block in place."""
    linears = block_linears(model)
    for _, module in linears:
        module.weight.copy_(quantize_weight_per_channel(module.weight, bits=bits))
    return len(linears)


def add_activation_quantizers(model: nn.Module, bits: int = 4) -> list[torch.utils.hooks.RemovableHandle]:
    """Quantize the input of every block linear layer; returns the hook handles."""
    head_dim = model.config.head_dim

    def hook(group_size: int | None):
        def quantize_input(_module: nn.Module, inputs: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
            return (fake_quant_affine(inputs[0], bits=bits, group_size=group_size), *inputs[1:])

        return quantize_input

    handles = []
    for name, module in block_linears(model):
        # The attention output projection reads concatenated heads.
        group_size = head_dim if name.endswith("attn.o_proj") else None
        handles.append(module.register_forward_pre_hook(hook(group_size)))
    return handles


def set_kv_quantization(model: nn.Module, bits: int | None = 4) -> None:
    """Quantize post-RoPE keys and projected values per token and head."""
    quantizer = None if bits is None else partial(fake_quant_affine, bits=bits, group_size=model.config.head_dim)
    for block in model.blocks:
        block.attn.kv_quantizer = quantizer
