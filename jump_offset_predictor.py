"""Jump-offset predictor.

Predicts, for every token of the spatial sequence, a discrete *jump offset*
within [-jump_radius, +jump_radius] and a continuous *jump affinity* vector
of dimension `d_jump`.

The discrete offsets define the adaptive scan order (see adaptive_jump_scan):
the token visited t steps ahead is i + offset[i] (wrap-around).  The
continuous affinity is folded back into the AJS-Mamba state update so that
the adaptive scanning policy remains trainable end-to-end.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .utils import RMSNorm


class JumpOffsetPredictor(nn.Module):
    def __init__(self, d_in: int, d_jump: int = 16, jump_radius: int = 4,
                 hidden: int = 64):
        super().__init__()
        self.d_jump = d_jump
        self.jump_radius = jump_radius
        n_offsets = 2 * jump_radius + 1
        self.norm = RMSNorm(d_in)
        self.proj = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_offsets + d_jump),
        )
        # no center bias: the scan-order policy is free to jump as soon as
        # the Gumbel-exploration of the offsets indicates it is useful
        with torch.no_grad():
            self.proj[-1].weight.data.mul_(0.1)

    def forward(self, x: Tensor):
        """x : [B, L, C] -> offsets [B, L] int64 in [-J, J],
                           affinity [B, L, d_jump] float, logits [B, L, 2J+1]"""
        h = self.norm(x)
        logits = self.proj(h)                                  # [B, L, 2J+1 + d_jump]
        off_logits, aff = torch.split(logits, [2 * self.jump_radius + 1,
                                               self.d_jump], dim=-1)
        offsets = off_logits.argmax(-1) - self.jump_radius      # [B, L]
        return offsets, aff, off_logits

    def sample_offsets(self, off_logits: Tensor, temperature: float = 1.0):
        """Gumbel-max sampling of the scan order (training-time exploration).

        Each token draws its jump offset from the predicted categorical
        distribution; a straight-through style discrete sample is returned so
        the adaptive scan order becomes genuinely stochastic during training.
        """
        gumbel = -torch.log(-torch.log(
            torch.rand_like(off_logits) + 1e-6) + 1e-6)
        noisy = off_logits / temperature + gumbel
        return noisy.argmax(-1) - self.jump_radius

    def extra_repr(self):
        return (f"d_in={self.d_in}, d_jump={self.d_jump}, "
                f"jump_radius={self.jump_radius}")