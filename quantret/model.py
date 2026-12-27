"""QuantRet decoder: a hyperspherical Transformer with a Qwen3-like backbone.

The backbone uses grouped-query causal attention, RoPE and SwiGLU feed-forward
branches.  QuantRet replaces the normalization layers and additive residuals
with spherical retractions:

* the residual stream stays on the sphere of radius sqrt(d_model);
* queries and keys are retracted to radius sqrt(head_dim) after RoPE;
* each branch output is retracted and mixed into the residual stream with one
  learned coefficient per sublayer (one scalar for all channels);
* a learned orthogonal map connects the tied vocabulary table to the residual
  stream, and the per-token logit scale is decoupled from its gradient scale.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .retraction import sphere


@dataclass
class QuantRetConfig:
    vocab_size: int = 151936
    d_model: int = 1024
    n_layers: int = 28
    n_q_heads: int = 16
    n_kv_heads: int = 8
    head_dim: int = 128
    d_ff: int = 3072
    ctx_len: int = 2048
    rope_theta: float = 1_000_000.0
    # Forward value of the residual coefficients at initialization.
    residual_init: float = 0.05
    # Retract the SwiGLU features to radius sqrt(d_ff) before the down
    # projection.  For a bias-free down projection this only rescales the
    # branch output by a positive per-token factor, which the residual update
    # normalizes away; the reported checkpoints were trained with it enabled.
    pre_down_retraction: bool = True

    def __post_init__(self) -> None:
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for rotary embeddings")

    def to_dict(self) -> dict:
        return asdict(self)


class DecoupledLogitScale(torch.autograd.Function):
    """z = s * L in the forward pass, with dz/dL fixed to ``backward_scale``.

    Standard backpropagation would multiply the gradient entering the network
    by the learned scale s.  Here the scale receives its ordinary gradient
    (dz/ds = L) while the raw scores receive a fixed one.
    """

    @staticmethod
    def forward(ctx, raw_logits: Tensor, scale: Tensor, backward_scale: float) -> Tensor:
        ctx.save_for_backward(raw_logits)
        ctx.scale_shape = scale.shape
        ctx.backward_scale = float(backward_scale)
        return raw_logits * scale

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, Tensor, None]:
        (raw_logits,) = ctx.saved_tensors
        grad_raw = grad_output * ctx.backward_scale
        grad_scale = (grad_output * raw_logits).sum_to_size(ctx.scale_shape)
        return grad_raw, grad_scale, None


def rope_cos_sin(
    seq_len: int, head_dim: int, theta: float, device: torch.device, dtype: torch.dtype
) -> tuple[Tensor, Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()[None, :, None, :].to(dtype=dtype)
    sin = emb.sin()[None, :, None, :].to(dtype=dtype)
    return cos, sin


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return (x * cos) + (rotated * sin)


def repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    """Repeat key/value heads for grouped-query attention."""
    if n_rep == 1:
        return x
    batch, n_kv_heads, seq_len, head_dim = x.shape
    x = x[:, :, None, :, :].expand(batch, n_kv_heads, n_rep, seq_len, head_dim)
    return x.reshape(batch, n_kv_heads * n_rep, seq_len, head_dim)


class Attention(nn.Module):
    def __init__(self, config: QuantRetConfig) -> None:
        super().__init__()
        self.config = config
        d_q = config.n_q_heads * config.head_dim
        d_kv = config.n_kv_heads * config.head_dim
        self.q_proj = nn.Linear(config.d_model, d_q, bias=False)
        self.k_proj = nn.Linear(config.d_model, d_kv, bias=False)
        self.v_proj = nn.Linear(config.d_model, d_kv, bias=False)
        self.o_proj = nn.Linear(d_q, config.d_model, bias=False)
        # Positive score scale per query head, stored in log coordinates.
        self.attention_temperature_log = nn.Parameter(torch.zeros(config.n_q_heads))
        # Optional key/value quantizer for post-training evaluation.
        self.kv_quantizer = None

    def forward(self, x: Tensor) -> Tensor:
        cfg = self.config
        batch, seq_len, _ = x.shape
        cos, sin = rope_cos_sin(seq_len, cfg.head_dim, cfg.rope_theta, x.device, x.dtype)
        q = self.q_proj(x).view(batch, seq_len, cfg.n_q_heads, cfg.head_dim)
        k = self.k_proj(x).view(batch, seq_len, cfg.n_kv_heads, cfg.head_dim)
        v = self.v_proj(x).view(batch, seq_len, cfg.n_kv_heads, cfg.head_dim)
        # Queries and keys are retracted after RoPE; values stay unnormalized.
        q = sphere(apply_rope(q, cos, sin), radius=math.sqrt(cfg.head_dim))
        k = sphere(apply_rope(k, cos, sin), radius=math.sqrt(cfg.head_dim))
        if self.kv_quantizer is not None:
            k = self.kv_quantizer(k)
            v = self.kv_quantizer(v)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q = q * self.attention_temperature_log.exp().view(1, cfg.n_q_heads, 1, 1)
        n_rep = cfg.n_q_heads // cfg.n_kv_heads
        out = F.scaled_dot_product_attention(
            q,
            repeat_kv(k, n_rep),
            repeat_kv(v, n_rep),
            is_causal=True,
            scale=cfg.head_dim**-0.5,
        )
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, cfg.n_q_heads * cfg.head_dim)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, config: QuantRetConfig) -> None:
        super().__init__()
        self.config = config
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)
        # Positive scalars in log coordinates.  The up scale cancels under the
        # branch normalization and is kept for checkpoint compatibility.
        self.gate_scale_log = nn.Parameter(torch.zeros(()))
        self.up_scale_log = nn.Parameter(torch.zeros(()))

    def forward(self, x: Tensor) -> Tensor:
        gate = self.gate_proj(x) * self.gate_scale_log.exp()
        up = self.up_proj(x) * self.up_scale_log.exp()
        features = F.silu(gate) * up
        if self.config.pre_down_retraction:
            features = sphere(features, radius=math.sqrt(self.config.d_ff))
        return self.down_proj(features)


class Block(nn.Module):
    def __init__(self, config: QuantRetConfig) -> None:
        super().__init__()
        self.config = config
        self.attn = Attention(config)
        self.mlp = MLP(config)
        # One residual coefficient per sublayer for all channels.  The stored
        # scalars start at d_model^-0.5 and are rescaled so that the forward
        # coefficients start at ``residual_init``.
        store_init = config.d_model**-0.5
        self.alpha = nn.Parameter(torch.full((), store_init))
        self.beta = nn.Parameter(torch.full((), store_init))
        self.coefficient_multiplier = config.residual_init / store_init

    def coefficient(self, stored: Tensor) -> Tensor:
        return (stored.abs() * self.coefficient_multiplier).clamp(max=1.0)

    def residual_update(self, state: Tensor, branch: Tensor, stored: Tensor) -> Tensor:
        """S((1 - lambda) * H + lambda * S(F)) on the sphere of radius sqrt(d_model)."""
        radius = math.sqrt(self.config.d_model)
        target = sphere(branch, radius=radius)
        return sphere(state + self.coefficient(stored) * (target - state), radius=radius)

    def forward(self, x: Tensor) -> Tensor:
        z = self.residual_update(x, self.attn(x), self.alpha)
        return self.residual_update(z, self.mlp(z), self.beta)


class QuantRetLM(nn.Module):
    def __init__(self, config: QuantRetConfig) -> None:
        super().__init__()
        self.config = config
        # Tied vocabulary table E with unit row norms (see ParameterRetraction).
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        # Orthogonal vocabulary map R, updated with Cayley steps.
        self.rot1 = nn.Linear(config.d_model, config.d_model, bias=False)
        # Per-token logit scale s, initialized to d_model^-0.5.
        self.logit_scale_param = nn.Parameter(
            torch.full((config.vocab_size,), config.d_model**-0.5)
        )
        # True once the rotation and the sqrt(d) factor are absorbed into the table.
        self.fused = False
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.tok_embeddings.weight, mean=0.0, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        nn.init.orthogonal_(self.rot1.weight)

    def forward(self, input_ids: Tensor, labels: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        scale = self.config.d_model**0.5
        rotation = self.rot1.weight
        # Effective table E* = sqrt(d) * E R^T at the input and the output.
        hidden = self.tok_embeddings(input_ids)
        if not self.fused:
            hidden = (hidden @ rotation.mT) * scale
        for block in self.blocks:
            hidden = block(hidden)
        if not self.fused:
            hidden = hidden @ rotation
        raw_logits = F.linear(hidden, self.tok_embeddings.weight)
        if not self.fused:
            raw_logits = raw_logits * scale
        logits = DecoupledLogitScale.apply(
            raw_logits, self.logit_scale_param, self.config.d_model**-0.5
        )
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def fused_embedding(self) -> Tensor:
        """Effective table sqrt(d) * E R^T with rows renormalized to radius sqrt(d)."""
        radius = self.config.d_model**0.5
        table = (self.tok_embeddings.weight @ self.rot1.weight.mT) * radius
        return sphere(table, radius=radius, dim=1)

    @torch.no_grad()
    def fuse_rotation_(self) -> None:
        """Absorb the rotation into the stored table for inference (in place)."""
        if not self.fused:
            self.tok_embeddings.weight.copy_(self.fused_embedding())
            self.fused = True
