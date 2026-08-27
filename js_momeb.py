"""JS-MoMEB: Jump-Scan Mixture-of-Experts Mamba for hyperspectral
image classification.

End-to-end data flow:

    Input HSI cube [B, Bands, P, P]
        -> InputProjection            (spectral compression conv1x1)
        -> ConvFeatureExtractor       (spatial-spectral conv stem)
        -> JS-MoMEB Block x N         (AJS-Mamba spatial MoE + shared
                                       spectral Mamba + DPF + residual)
        -> MultiLevelFeatureFusion    (FeatureFusionBlocks)
        -> UncertaintyAwareRefinement (UARB x N_ud)
        -> ClassificationHead         (GAP + dropout + linear)
        -> logits + penult features + sample uncertainty
        -> UGCLLoss (training)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .js_momeb_block import JS_MoMEBBlock
from .ffb import MultiLevelFeatureFusion
from .uarb import UARB
from .spectral_experts import SharedSpectralExperts


class InputProjection(nn.Module):
    """PCA-reduced bands -> d_model channels (spectral compression)."""

    def __init__(self, in_bands: int, d_model: int):
        super().__init__()
        self.conv = nn.Conv2d(in_bands, d_model, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)

    def extra_repr(self):
        return f"conv1x1, in_bands->d_model"


class ConvFeatureExtractor(nn.Module):
    """Spatial-spectral convolutional feature extraction (BN + SiLU)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.conv = nn.Conv2d(d_model, d_model, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(d_model)

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(self.bn(self.conv(x)))


class ClassificationHead(nn.Module):
    def __init__(self, d_model: int, n_classes: int,
                 dropout: float = 0.4):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, n_classes)

    def forward(self, x: Tensor):
        """x : [B, C, P, P] -> (feat [B, C], logits [B, nclass])"""
        f = self.pool(x).flatten(1)
        logits = self.fc(self.drop(f))
        return f, logits


class JS_MoMEB(nn.Module):
    def __init__(self, n_bands: int = 30, patch_size: int = 9,
                 n_classes: int = 16, d_model: int = 64,
                 num_blocks: int = 3, num_experts: int = 4,
                 top_k: int = 1, num_spectral: int = 2,
                 d_core: int = 64, n_state: int = 16,
                 d_jump: int = 16, jump_radius: int = 4,
                 kernel: int = 3, spectral_d_core: int = 48,
                 num_ffb: int = 2, num_uarb: int = 2,
                 dropout: float = 0.4,
                 use_ajs: bool = True, use_spectral: bool = True,
                 use_uncertainty: bool = True, use_dpf: bool = True):
        super().__init__()
        self.d_model = d_model
        self.patch_size = patch_size
        self.num_blocks = num_blocks
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_spectral = num_spectral
        self.n_state = n_state
        self.d_jump = d_jump

        self.input_projection = InputProjection(n_bands, d_model)
        self.conv_extractor = ConvFeatureExtractor(d_model)

        # shared spectral experts: ONE instance reused by every block
        self.shared_spectral = SharedSpectralExperts(
            num_spectral, patch_size * patch_size, spectral_d_core,
            n_state, d_model) if use_spectral else None

        self.blocks = nn.ModuleList([
            JS_MoMEBBlock(d_model, patch_size, num_experts, top_k,
                          num_spectral, d_core, n_state, d_jump,
                          jump_radius, kernel, spectral_d_core,
                          use_ajs, use_spectral, use_uncertainty, use_dpf)
            for _ in range(num_blocks)
        ])

        self.ffb = MultiLevelFeatureFusion(d_model, num_ffb)
        self.uarbs = nn.ModuleList([UARB(d_model) for _ in range(num_uarb)])
        self.head = ClassificationHead(d_model, n_classes, dropout)

    def forward(self, x: Tensor, debug: bool = False):
        """x : [B, n_bands, P, P].

        Returns logits, penultimate features, sample uncertainty, shapes dict.
        """
        B = x.size(0)
        shapes = {} if debug else None

        z = self.input_projection(x)
        if debug:
            shapes["input"] = list(x.shape)
            shapes["after_input_projection"] = list(z.shape)
        z = self.conv_extractor(z)
        if debug:
            shapes["after_conv_extractor"] = list(z.shape)

        feats = [z]
        aux = 0.0
        jump_stats = []
        for i, blk in enumerate(self.blocks):
            z, (shp, js) = blk(z, self.shared_spectral, debug)
            if debug:
                for k, v in shp.items():
                    shapes[f"block_{i + 1}.{k}"] = v
            aux = aux + getattr(blk, "_last_aux", 0.0)
            jump_stats.append(js)
        self._last_aux = aux
        self._last_jump_stats = jump_stats

        fused = self.ffb(feats)
        if debug:
            shapes["after_ffb"] = list(fused.shape)

        u_final = None
        for j, uarb in enumerate(self.uarbs):
            fused, u_map = uarb(fused)
            if debug:
                shapes[f"after_uarb_{j + 1}"] = list(fused.shape)
            u_final = u_map

        feat, logits = self.head(fused)
        if debug:
            shapes["before_head"] = list(feat.shape)
            shapes["output"] = list(logits.shape)

        # sample-level uncertainty estimate (mean over spatial tokens)
        if u_final is not None:
            unc = u_final.mean(dim=(1, 2, 3))
        else:
            unc = torch.zeros(B, device=x.device)
        return logits, feat, unc, shapes

    @property
    def last_jump_stats(self):
        return getattr(self, "_last_jump_stats", [])

    @property
    def last_aux_loss(self):
        return getattr(self, "_last_aux", 0.0)

    def extra_repr(self):
        return (f"d_model={self.d_model}, num_blocks={self.num_blocks}, "
                f"num_experts={self.num_experts}, top_k={self.top_k}, "
                f"n_state={self.n_state}, d_jump={self.d_jump}")