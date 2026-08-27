"""Dynamic Perturbation Fusion (DPF).

Fuses the spatial (AJS-Mamba experts) and the spectral (shared spectral
experts) branches under the guidance of the estimated uncertainty.

DPF dimensions:
    gate     : [B, L, C]   (dynamic per-channel fusion ratios)
    fused    : [B, L, C]   (perturbation-fused representation)
    residual : [B, L, C]   (uncertainty-gated output)

Concretely:
    alpha     = sigmoid( proj(cat[spatial, spectral, uncertainty]) )
    fused     = alpha * spatial + (1 - alpha) * spectral
    gate      = sigmoid( proj(cat[fused, uncertainty]) )
    out       = fused * gate + spatial * (1 - gate)

The second gate is the "perturbation" term: when uncertainty is small
(confident), the fused representation passes through; when uncertainty is
large, the branch is reverted to the more conservative spatial estimate.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class DynamicPerturbationFusion(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.alpha_proj = nn.Linear(3 * d_model, d_model)
        self.gate_proj = nn.Linear(2 * d_model, d_model)

    def forward(self, spatial: Tensor, spectral: Tensor,
                uncertainty: Tensor) -> Tensor:
        """spatial/spectral : [B, L, C]; uncertainty : [B, L, 1] -> [B, L, C]"""
        u = uncertainty.expand_as(spatial)
        alpha = torch.sigmoid(self.alpha_proj(
            torch.cat([spatial, spectral, u], dim=-1)))
        fused = alpha * spatial + (1 - alpha) * spectral
        gate = torch.sigmoid(self.gate_proj(
            torch.cat([fused, u], dim=-1)))
        out = fused * gate + spatial * (1 - gate)
        return out

    def extra_repr(self):
        return "DPF gate dimensions = d_model"