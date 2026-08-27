"""Uncertainty Estimator.

Estimates a per-token aleatoric/epistemic uncertainty map from the feature
cube.  The uncertainty (in [0, 1]) is used to
    * condition the MoE router (uncertainty-conditioned routing),
    * modulate the Dynamic Perturbation Fusion gate,
    * weight the UGCL contrastive and calibration terms of the loss.

Uncertainty dimensions: [B, 1, 1, 1] (uncertainty channels = 1).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class UncertaintyEstimator(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(d_in, d_in, kernel_size=1),
            nn.BatchNorm2d(d_in),
            nn.SiLU(),
            nn.Conv2d(d_in, 1, kernel_size=1),
        )
        # initialise to produce modest uncertainty (~0.35) at start
        with torch.no_grad():
            self.net[-1].bias.data.fill_(-0.6)

    def forward(self, cube: Tensor) -> Tensor:
        """cube : [B, C, P, P] -> uncertainty map [B, 1, P, P]."""
        u = self.net(cube)
        return torch.sigmoid(u)

    def extra_repr(self):
        return "uncertainty channels = 1"