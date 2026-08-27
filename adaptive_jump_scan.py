"""Adaptive jump scanner.

Turns the predicted jump offsets into a valid permutation of the token
sequence, runs a module (eg. an AJS-Mamba expert) along that permutation and
scatters the output back to the original order.

A permutation is constructed as
    target[i] = (i + offset[i]) mod L
    perm      = stable_argsort(target)
so that the scan is guaranteed to visit each token exactly once even when
offsets are not globally consistent.

The scanner also reports diagnostic statistics (mean / std of the effective
jump size) that get logged during training (the "jump" telemetry).
"""
import torch
import torch.nn as nn
from torch import Tensor


class AdaptiveJumpScanner(nn.Module):
    """stateless, purely functional scanner used inside every AJS expert."""

    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor, offsets: Tensor):
        """
        x       : [B, L, C]
        offsets : [B, L] long values in [-R, +R]
        returns : y [B, L, C] scanned output in the original order,
                  and a dict with 'perm' / 'inv_perm' / 'jump' statistics.
        """
        B, L, _ = x.shape
        dev = x.device
        idx = torch.arange(L, device=dev).unsqueeze(0).expand(B, L)
        target = (idx + offsets) % L
        perm = torch.argsort(target, dim=-1, stable=True)       # [B, L]
        inv = torch.argsort(perm, dim=-1)
        stats = {
            "perm": perm,
            "inv_perm": inv,
            "mean_jump": float(offsets.float().abs().mean().item()),
            "std_jump": float(offsets.float().var().sqrt().item()),
            "n_distinct_orders": int((perm - idx).abs().sum(-1).gt(0).sum().item()),
        }
        return perm, inv, stats

    def extra_repr(self):
        return "adaptive jump scan (identity init)"