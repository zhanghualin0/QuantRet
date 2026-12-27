"""Activation and parameter retractions.

A retraction normalizes its argument onto a set of fixed norm.  Activation
retractions are part of the forward graph.  Parameter retractions run after
every optimizer step and define the three QuantRet variants:

    frob  ||W||_F = sqrt(d_out)
    spec  ||W||_2 = sqrt(d_out / d_in)
    obl   reader rows have norm 1, writer columns have norm sqrt(d_out / d_in)

Weights use the PyTorch convention W in R^{d_out x d_in}.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

RETRACTIONS = ("frob", "spec", "obl")

# Readers map the residual stream to branch features; writers map branch
# features back to the residual stream.
READER_SUFFIXES = (
    "attn.q_proj.weight",
    "attn.k_proj.weight",
    "attn.v_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
)
WRITER_SUFFIXES = ("attn.o_proj.weight", "mlp.down_proj.weight")


def sphere(x: Tensor, radius: float | None = None, dim: int = -1, eps: float = 1e-8) -> Tensor:
    """Spherical retraction S_r(x) = r * x / ||x||_2 along ``dim``.

    The default radius sqrt(D) gives unit RMS per component.  The norm is
    computed in FP32 regardless of the autocast dtype.
    """
    if radius is None:
        radius = math.sqrt(x.shape[dim])
    work = x.float()
    norm = work.norm(dim=dim, keepdim=True).clamp_min(eps)
    return (work * (float(radius) / norm)).to(dtype=x.dtype)


@torch.no_grad()
def retract_frob_(weight: Tensor, radius: float, eps: float = 1e-8) -> Tensor:
    """Rescale a matrix to a fixed Frobenius norm."""
    norm = weight.float().norm().clamp_min(eps)
    return weight.mul_((float(radius) / norm).to(dtype=weight.dtype))


@torch.no_grad()
def retract_rows_(weight: Tensor, radius: float, eps: float = 1e-8) -> Tensor:
    """Rescale every row (output feature) to a fixed norm."""
    norm = weight.float().norm(dim=1, keepdim=True).clamp_min(eps)
    return weight.mul_((float(radius) / norm).to(dtype=weight.dtype))


@torch.no_grad()
def retract_cols_(weight: Tensor, radius: float, eps: float = 1e-8) -> Tensor:
    """Rescale every column (input coordinate) to a fixed norm."""
    norm = weight.float().norm(dim=0, keepdim=True).clamp_min(eps)
    return weight.mul_((float(radius) / norm).to(dtype=weight.dtype))


@torch.no_grad()
def spectral_norm_power_iteration(
    weight: Tensor,
    iterations: int,
    initial_v: Tensor | None = None,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor]:
    """Estimate ||W||_2 and return the right singular vector for warm starts."""
    work = weight.float()
    if initial_v is None:
        v = torch.ones(work.shape[1], device=work.device, dtype=work.dtype)
    else:
        v = initial_v.to(device=work.device, dtype=work.dtype)
    v = v / v.norm().clamp_min(eps)
    for _ in range(max(1, int(iterations))):
        u = work @ v
        u = u / u.norm().clamp_min(eps)
        v = work.mT @ u
        v = v / v.norm().clamp_min(eps)
    return (work @ v).norm(), v


@torch.no_grad()
def retract_spec_(
    weight: Tensor,
    radius: float,
    iterations: int,
    initial_v: Tensor | None = None,
) -> Tensor:
    """Rescale a matrix so that its estimated spectral norm equals ``radius``.

    Returns the right singular vector estimate used to warm-start the next call.
    """
    sigma, v = spectral_norm_power_iteration(weight, iterations, initial_v)
    target = torch.as_tensor(float(radius), device=sigma.device, dtype=sigma.dtype)
    weight.mul_((target / sigma.clamp_min(1e-8)).to(dtype=weight.dtype))
    return v


class ParameterRetraction:
    """Post-step retraction of the hidden matrices and the vocabulary table.

    Call the instance once at initialization and once after every optimizer
    step.  Gradients, momentum and optimizer state stay in ambient coordinates.
    """

    def __init__(
        self,
        kind: str,
        power_iterations: int = 2,
        initial_power_iterations: int = 16,
    ) -> None:
        if kind not in RETRACTIONS:
            raise ValueError(f"unknown retraction {kind!r}; expected one of {RETRACTIONS}")
        self.kind = kind
        self.power_iterations = power_iterations
        self.initial_power_iterations = initial_power_iterations
        # Warm-start vectors for the spectral variant, keyed by parameter name.
        self.power_vectors: dict[str, Tensor] = {}

    @torch.no_grad()
    def __call__(self, model: torch.nn.Module) -> None:
        for name, weight in model.named_parameters():
            is_reader = name.endswith(READER_SUFFIXES)
            is_writer = name.endswith(WRITER_SUFFIXES)
            if not (is_reader or is_writer):
                continue
            d_out, d_in = weight.shape
            if self.kind == "frob":
                retract_frob_(weight, math.sqrt(d_out))
            elif self.kind == "spec":
                initial_v = self.power_vectors.get(name)
                iterations = (
                    max(self.power_iterations, self.initial_power_iterations)
                    if initial_v is None
                    else self.power_iterations
                )
                self.power_vectors[name] = retract_spec_(
                    weight, math.sqrt(d_out / d_in), iterations, initial_v
                )
            elif is_reader:
                retract_rows_(weight, 1.0)
            else:
                retract_cols_(weight, math.sqrt(d_out / d_in))
        # The stored vocabulary table has unit row norms.
        retract_rows_(model.tok_embeddings.weight, 1.0)
