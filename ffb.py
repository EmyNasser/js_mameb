"""Feature Fusion Blocks (FFB) for multi-level feature fusion.

MultiLevelFeatureFusion collects the outputs of every JS-MoMEB block (plus
the convolutional stem) and fuses them through a chain of FeatureFusionBlock
modules, giving short paths from early fine-grained detail to late semantic
content.  Each FFB is a small attention-free gated fusion:

    ffb(a, b) = a + gated(conv1x1(cat[a, b]))
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class FeatureFusionBlock(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(2 * d_model, d_model, kernel_size=1),
            nn.BatchNorm2d(d_model),
            nn.SiLU(),
            nn.Conv2d(d_model, d_model, kernel_size=1),
        )

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        return a + self.fuse(torch.cat([a, b], dim=1))

    def extra_repr(self):
        return "gate = conv1x1(cat[a,b])"


class MultiLevelFeatureFusion(nn.Module):
    def __init__(self, d_model: int, num_ffb: int = 2):
        super().__init__()
        self.ffbs = nn.ModuleList([FeatureFusionBlock(d_model)
                                   for _ in range(num_ffb)])

    def forward(self, feats: list) -> Tensor:
        """feats : list of [B, C, P, P] at different levels -> fused cube.

        With num_ffb == 0 the multi-level fusion is disabled and the last
        block output is returned unchanged (used by the ablation study).
        """
        if not self.ffbs:
            return feats[-1]
        h = feats[0]
        for f in feats[1:]:
            for ffb in self.ffbs:
                h = ffb(h, f)
        return h

    def extra_repr(self):
        return f"num FFB = {len(self.ffbs)}"