"""Uncertainty-Aware Refinement Blocks (UARB).

After multi-level fusion the representation is refined by a short chain of
UARB modules.  Each UARB:
    * extracts spatial-spectral context with a depth-wise separable conv,
    * re-estimates a per-pixel uncertainty map,
    * gates the refined features by (1 - uncertainty) so that only
      confidently refined content is propagated (residual refinement).

The final UARB uncertainty is returned to the loss as the sample-level
estimate used by UGCL.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class UARB(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=1),
            nn.BatchNorm2d(d_model),
            nn.SiLU(),
            nn.Conv2d(d_model, d_model, kernel_size=1),
            nn.BatchNorm2d(d_model),
            nn.SiLU(),
        )
        self.u_conv = nn.Conv2d(d_model, 1, kernel_size=1)
        with torch.no_grad():
            self.u_conv.bias.data.fill_(0.0)

    def forward(self, x: Tensor):
        """x : [B, C, P, P] -> (refined [B, C, P, P], uncertainty [B, 1, P, P])"""
        h = self.conv(x)
        u = torch.sigmoid(self.u_conv(h))
        g = 1.0 - u
        out = x + h * g
        return out, u

    def extra_repr(self):
        return "uncertainty-aware gated refinement"