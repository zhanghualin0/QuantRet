"""Optimizer for QuantRet.

Three update rules run inside one optimizer:

* hidden matrices     Muon (Newton-Schulz matrix-sign direction of the
                      Nesterov momentum), followed by the post-step retraction
                      in ``retraction.ParameterRetraction``;
* vocabulary rotation Cayley step that keeps the matrix orthogonal;
* everything else     Adam (vocabulary table and learnable scales).

The Newton-Schulz iteration follows the public Muon implementation
(https://github.com/KellerJordan/Muon).  The Cayley step implements Cayley SGD
with momentum: J. Li, L. Fuxin, S. Todorovic, "Efficient Riemannian
Optimization on the Stiefel Manifold via the Cayley Transform", ICLR 2020.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .retraction import READER_SUFFIXES, WRITER_SUFFIXES

ROTATION_NAME = "rot1.weight"


def newton_schulz5(grad: Tensor, steps: int = 5) -> Tensor:
    """Approximate the matrix sign (orthogonal polar factor) of ``grad``."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = grad.bfloat16() if grad.is_cuda else grad.float()
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * gram @ gram) @ x
    if transposed:
        x = x.mT
    return x.to(dtype=grad.dtype)


def muon_update(grad: Tensor, momentum: Tensor, beta: float, ns_steps: int) -> Tensor:
    momentum.lerp_(grad, 1.0 - beta)
    update = newton_schulz5(grad.lerp(momentum, beta), ns_steps)
    return update * max(1.0, update.size(-2) / update.size(-1)) ** 0.5


@torch.no_grad()
def cayley_update_(
    rotation: Tensor,
    grad: Tensor,
    momentum: Tensor,
    lr: float,
    beta: float = 0.95,
    iterations: int = 5,
    q: float = 0.5,
    eps: float = 1e-8,
) -> None:
    """Cayley SGD with momentum (Li et al., 2020, Algorithm 1), computed in FP32.

    With X = R^T, whose columns are orthonormal, and G the gradient at X:

        M     <- beta * M - G
        W_hat  = M X^T - 0.5 * X (X^T M X^T)
        W      = W_hat - W_hat^T
        alpha  = min(lr, 2q / (||W||_1 + eps))
        Y      = X + (alpha / 2) * W (X + Y)      fixed point, from Y = X + alpha * M
        X     <- Y
        M     <- W X

    The fixed point is the Cayley transform (I - alpha/2 W)^-1 (I + alpha/2 W) X
    of the skew-symmetric W, so X stays orthogonal.  ``momentum`` stores M and
    is updated in place.
    """
    r = rotation.float()
    x = (r / r.norm(dim=1, keepdim=True).clamp_min(eps)).t()
    momentum.mul_(beta).sub_(grad.float().t())
    m_xt = momentum @ x.t()
    w_hat = m_xt - 0.5 * (x @ (x.t() @ m_xt))
    w = w_hat - w_hat.t()
    alpha = torch.clamp(2.0 * q / (torch.linalg.matrix_norm(w, ord=1) + eps), max=lr)
    y = x + alpha * momentum
    for _ in range(iterations):
        y = x + (alpha / 2) * (w @ (x + y))
    rotation.copy_(y.t().to(dtype=rotation.dtype))
    momentum.copy_(w @ x)


class MuonCayleyAdam(torch.optim.Optimizer):
    """Muon for hidden matrices, Cayley steps for the rotation, Adam for the rest."""

    def __init__(self, param_groups: list[dict]) -> None:
        super().__init__(param_groups, defaults={})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            rule = group["rule"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                state = self.state[param]
                if rule == "muon":
                    if not state:
                        state["momentum_buffer"] = torch.zeros_like(param)
                    update = muon_update(
                        param.grad, state["momentum_buffer"], group["momentum"], group["ns_steps"]
                    )
                    param.add_(update, alpha=-group["lr"])
                elif rule == "cayley":
                    if not state:
                        state["momentum_buffer"] = torch.zeros(
                            param.size(1), param.size(0), device=param.device, dtype=torch.float32
                        )
                    cayley_update_(
                        param, param.grad, state["momentum_buffer"], group["lr"], beta=group["momentum"]
                    )
                else:
                    if not state:
                        state["exp_avg"] = torch.zeros_like(param)
                        state["exp_avg_sq"] = torch.zeros_like(param)
                        state["step"] = 0
                    state["step"] += 1
                    beta1, beta2 = group["betas"]
                    exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                    exp_avg.lerp_(param.grad, 1.0 - beta1)
                    exp_avg_sq.lerp_(param.grad.square(), 1.0 - beta2)
                    avg_hat = exp_avg / (1.0 - beta1 ** state["step"])
                    sq_hat = exp_avg_sq / (1.0 - beta2 ** state["step"])
                    param.add_(avg_hat / (sq_hat.sqrt() + group["eps"]), alpha=-group["lr"])
        return loss


def build_optimizer(model: torch.nn.Module, muon_lr: float = 0.01, adam_lr: float = 1e-3) -> MuonCayleyAdam:
    """Assign every trainable parameter to its update rule."""
    muon, cayley, adam = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name == ROTATION_NAME:
            cayley.append(param)
        elif name.endswith(READER_SUFFIXES) or name.endswith(WRITER_SUFFIXES):
            muon.append(param)
        else:
            adam.append(param)
    return MuonCayleyAdam(
        [
            {"params": muon, "rule": "muon", "lr": muon_lr, "momentum": 0.95, "ns_steps": 5},
            # The rotation follows the Muon learning rate and schedule.
            {"params": cayley, "rule": "cayley", "lr": muon_lr, "momentum": 0.95},
            {"params": adam, "rule": "adam", "lr": adam_lr, "betas": (0.9, 0.95), "eps": 1e-10},
        ]
    )
