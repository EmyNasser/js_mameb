"""Mixture-of-Experts router for the JS-MoMEB block.

Two routers live here:

* `MoERouter`            : maps (features, uncertainty) -> routing logits
                           for the `num_experts` spatial AJS-Mamba experts.
* `TopKRouter`           : selects the top-k experts per patch (token
                           sequence), returns selection weights and an
                           auxiliary load-balancing loss.

Routing granularity is the patch (token sequence): the router logits are
averaged over the tokens of a patch, and the top-k experts selected by that
patch-level logit are the only spatial experts that are executed.

The router is *uncertainty-conditioned*: the uncertainty map of the block is
concatenated to the features before routing, so that uncertain regions are
routed towards more conservative experts.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .utils import RMSNorm


class MoERouter(nn.Module):
    def __init__(self, d_model: int, num_experts: int, hidden: int = 64):
        super().__init__()
        self.num_experts = num_experts
        self.norm = RMSNorm(d_model + 1)
        self.mlp = nn.Sequential(
            nn.Linear(d_model + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, num_experts),
        )
        with torch.no_grad():
            self.mlp[-1].weight.data.mul_(0.05)

    def forward(self, x: Tensor, uncertainty: Tensor) -> Tensor:
        """x : [B, L, C], uncertainty : [B, L, 1] -> logits [B, L, E]."""
        h = torch.cat([x, uncertainty], dim=-1)
        return self.mlp(self.norm(h))


class TopKRouter(nn.Module):
    def __init__(self, top_k: int = 1, num_experts: int = 4,
                 aux_weight: float = 0.01):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.aux_weight = aux_weight

    def forward(self, logits: Tensor):
        """
        logits : [B, L, E]
        returns (selected_idx [B, k], weights [B, k], aux_loss scalar)
        """
        B, L, E = logits.shape
        k = self.top_k
        # per-patch (per-token-sequence) decision by averaging over tokens
        patch_logits = logits.mean(dim=1)                      # [B, E]
        vals, idx = patch_logits.topk(k, dim=-1)               # [B, k]
        weights = F.softmax(vals, dim=-1)                      # [B, k]
        # auxiliary load-balancing loss over per-token routing decisions
        token_weights = F.softmax(logits.view(-1, E), dim=-1)  # [B*L, E]
        freq = token_weights.mean(dim=0)                       # [E]
        target = torch.full_like(freq, 1.0 / E)
        aux = F.mse_loss(freq, target)
        return idx, weights, self.aux_weight * aux

    def extra_repr(self):
        return f"top_k={self.top_k}, num_experts={self.num_experts}"