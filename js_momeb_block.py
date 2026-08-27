"""JS-MoMEB block (Jump-Scan Mixture-of-Experts Mamba block).

Composition of one block:

    Input Feature [B, L, C]
      |
      |-- UncertaintyEstimator ---------> u [B, L, 1]
      |
      |-- Feature Projection (residual)  +-- MoERouter (uncertainty-conditioned)
      |                                        |
      |                                   TopKRouter (top-k, patch level)
      |                                        |
      |                          +-------------+------------------+
      |                          | (top-k spatial)     (shared spectral)
      |                          v                    v
      |                 SpatialExpertList       SharedSpectralExperts
      |                 (AJS-Mamba experts)     (spectral Mamba experts)
      |                          |                    |
      |                          v                    v
      |                 JumpOffsetPredictor     Spectral Modelling
      |                          |
      |                          v
      |                  AdaptiveJumpScanner (perm / inv / stats)
      |                          |
      |                          v
      |               Adaptive Jump Scan (inside each AJS expert)
      |                          |
      +--------------------------+---------------------
                              v
                      DynamicPerturbationFusion
                              |
                              v
                      Residual Norm (residual + RMSNorm)
                              |
                              v
                            Output [B, L, C]

Features are processed in token layout [B, L, C] with L = P*P and returned
in cube layout [B, C, P, P] by the caller.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .utils import RMSNorm
from .uncertainty import UncertaintyEstimator
from .router import MoERouter, TopKRouter
from .spatial_experts import SpatialExpertList
from .jump_offset_predictor import JumpOffsetPredictor
from .adaptive_jump_scan import AdaptiveJumpScanner
from .dpf import DynamicPerturbationFusion


class JS_MoMEBBlock(nn.Module):
    def __init__(self, d_model: int, patch_size: int, num_experts: int = 4,
                 top_k: int = 1, num_spectral: int = 2, d_core: int = 64,
                 n_state: int = 16, d_jump: int = 16, jump_radius: int = 4,
                 kernel: int = 3, spectral_d_core: int = 48,
                 use_ajs: bool = True, use_spectral: bool = True,
                 use_uncertainty: bool = True, use_dpf: bool = True):
        super().__init__()
        self.d_model = d_model
        self.n_tokens = patch_size * patch_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_spectral = num_spectral
        self.use_ajs = use_ajs
        self.use_spectral = use_spectral
        self.use_uncertainty = use_uncertainty
        self.use_dpf = use_dpf

        self.uncertainty = UncertaintyEstimator(d_model) if use_uncertainty \
            else None
        self.router = MoERouter(d_model, num_experts)
        self.topk = TopKRouter(top_k, num_experts)
        self.spatial_experts = SpatialExpertList(
            num_experts, d_model, d_core, n_state, d_jump, kernel, jump_radius)
        self.jump_predictor = JumpOffsetPredictor(
            d_model, d_jump, jump_radius) if use_ajs else None
        self.scanner = AdaptiveJumpScanner() if use_ajs else None
        self.spectral_gate = nn.Linear(d_model, num_spectral)
        self.dpf = DynamicPerturbationFusion(d_model) if use_dpf else None
        self.norm = RMSNorm(d_model)

    def forward(self, cube: Tensor, spectral_shared, debug=False):
        """cube : [B, C, P, P] -> (out [B, C, P, P], stats dict)"""
        B, C, P, P = cube.shape
        x = cube.flatten(2).transpose(1, 2)            # [B, L, C]
        shapes = {} if debug else None

        if self.uncertainty is not None:
            u_map = self.uncertainty(cube)
        else:
            # ablation: no uncertainty estimator -> neutral (0.5) gates
            u_map = torch.zeros(B, 1, P, P, device=cube.device)
        u = u_map.flatten(2).transpose(1, 2)           # [B, L, 1]

        # adaptive jump-scan order
        js_stats = {"mean_jump": 0.0, "n_distinct_orders": 0}
        if self.use_ajs and self.jump_predictor is not None:
            offsets, aff, off_logits = self.jump_predictor(x)
            if self.training:
                # Gumbel exploration of the scan order during training
                offsets = self.jump_predictor.sample_offsets(off_logits)
            perm, inv, js_stats = self.scanner(x, offsets)
        else:
            # ablation: fixed raster scan order (no adaptive jumping)
            offsets = None
            aff = None
            off_logits = None
            perm = None

        # uncertainty-conditioned top-k routing of spatial experts
        logits = self.router(x, u)                     # [B, L, E]
        sel, wts, aux = self.topk(logits)

        spatial = self.spatial_experts.forward_selected(x, perm, aff,
                                                        sel, wts)   # [B, L, C]
        # shared spectral experts (tied across blocks)
        if self.use_spectral and spectral_shared is not None:
            spectral = spectral_shared(x)              # [B, L, C]
        else:
            spectral = None                            # ablation: no spectral

        if self.use_dpf and self.dpf is not None:
            fused = self.dpf(spatial,
                             spectral if spectral is not None else spatial,
                             u)                        # [B, L, C]
        else:
            fused = spatial + (spectral if spectral is not None else 0.0)
        out = self.norm(x + fused)                     # residual norm
        self._last_aux = aux                           # router aux loss

        if debug:
            shapes.update({
                "block_in": list(x.shape),
                "uncertainty": list(u.shape),
                "routing_logits": list(logits.shape),
                "selected_experts": list(sel.shape),
                "spatial_experts_out": list(spatial.shape),
                "spectral_experts_out": list(spectral.shape if spectral
                                              is not None else spatial.shape),
                "dpf_fused": list(fused.shape),
                "block_out": list(out.shape),
                "jump_offsets": list(off_logits.shape) if off_logits
                                is not None else list(offsets.shape)
                                if offsets is not None else [],
                "mean_jump": js_stats["mean_jump"],
            })
        return out.transpose(1, 2).reshape(B, C, P, P), (shapes, js_stats)

    def extra_repr(self):
        return (f"d_model={self.d_model}, n_tokens={self.n_tokens}, "
                f"num_experts={self.num_experts}, top_k={self.top_k}, "
                f"num_spectral={self.num_spectral}, "
                f"use_ajs={self.use_ajs}, use_spectral={self.use_spectral}, "
                f"use_uncertainty={self.use_uncertainty}, "
                f"use_dpf={self.use_dpf}")