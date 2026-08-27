"""Spatial experts of the JS-MoMEB block.

`num_experts` independent AJS-Mamba experts (each an instance of
`AJS_Mamba`) model the spatial structure of the token sequence.  Only the
top-k experts selected by the MoE router are executed for a given patch.

Each expert receives the (possibly reordered by the adaptive jump scan)
token sequence and returns a feature-delta that is residual-added by the
block.
"""
import torch
import torch.nn as nn
from torch import Tensor

from .ajs_mamba import AJS_Mamba


class SpatialExpert(nn.Module):
    """One spatial AJS-Mamba expert."""

    def __init__(self, d_model: int, d_core: int = 64, n_state: int = 16,
                 d_jump: int = 16, kernel: int = 3, jump_radius: int = 4):
        super().__init__()
        self.mamba = AJS_Mamba(d_in=d_model, d_core=d_core, n_state=n_state,
                               d_jump=d_jump, kernel=kernel,
                               jump_radius=jump_radius)

    def forward(self, x: Tensor, perm: Tensor, aff: Tensor) -> Tensor:
        return self.mamba(x, perm, aff)

    def extra_repr(self):
        return super().extra_repr()


class SpatialExpertList(nn.Module):
    """Container for all `num_experts` AJS-Mamba spatial experts."""

    def __init__(self, num_experts: int, d_model: int, d_core: int = 64,
                 n_state: int = 16, d_jump: int = 16, kernel: int = 3,
                 jump_radius: int = 4):
        super().__init__()
        self.num_experts = num_experts
        self.experts = nn.ModuleList([
            SpatialExpert(d_model, d_core, n_state, d_jump, kernel, jump_radius)
            for _ in range(num_experts)
        ])

    def forward_selected(self, x: Tensor, perm: Tensor, aff: Tensor,
                         sel: Tensor, weights: Tensor) -> Tensor:
        """
        x       : [B, L, C]
        perm    : [B, L] int64 adaptive scan order
        aff     : [B, L, d_jump]
        sel     : [B, k] int64 selected expert ids
        weights : [B, k] softmax weights
        returns merged weighted output [B, L, C]
        """
        B, k = sel.shape
        outs = {}
        for idx in sel.flatten().unique().tolist():
            outs[idx] = self.experts[idx](x, perm, aff)   # full batch per expert
        slices = [outs[sel[b, j].item()][b]
                  for b in range(B) for j in range(k)]
        stk = torch.stack(slices).view(B, k, *x.shape[1:])
        return (stk * weights.unsqueeze(-1).unsqueeze(-1)).sum(1)

    def extra_repr(self):
        return f"num experts = {self.num_experts}"