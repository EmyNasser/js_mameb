"""Shared utilities for the JS-MoMEB model (activation, norm, counting)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor


class RMSNorm(nn.Module):
    """Root-mean-square layer normalisation used by the Mamba blocks."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        out = x * torch.rsqrt((x.float().pow(2)).mean(-1, keepdim=True) + self.eps)
        return (out.type_as(x) * self.weight)


def siwu(x: Tensor) -> Tensor:
    """Silu activation (shared, matches mamba typical gating)."""
    return F.silu(x)


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": int(total),
        "trainable": int(trainable),
        "non_trainable": int(total - trainable),
    }


def parameter_breakdown(model: nn.Module) -> list:
    """Returns a list of (module_path, n_params) for every child module."""
    rows = []
    for name, mod in model.named_children():
        rows.append((name, sum(p.numel() for p in mod.parameters())))
        for sub_name, sub in mod.named_children():
            rows.append((f"{name}.{sub_name}",
                         sum(p.numel() for p in sub.parameters())))
    return rows


def flops_per_block_large(d_core, n_tokens, n_state, k, e, extra=0):
    """Rough FLOP estimate for one JS-MoMEB block (spatial scan dominated)."""
    # SSM scan: per step L * B * D * N multiply-adds across both A and B terms
    scan_ops = 2 * n_tokens * d_core * n_state * (k + 1)
    proj_ops = 4 * n_tokens * d_core * d_core
    return int(scan_ops + proj_ops + extra)