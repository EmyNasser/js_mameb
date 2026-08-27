"""Adaptive Jump-Scanning Mamba (AJS-Mamba) core.

This module implements a selective state-space scan on a token sequence with
an *adaptive jump offset*: the scan order is derived from a predicted offset
map so that the hidden state propagates along a learned, non-trivial path
through the spatial grid.

The scan itself is a pure-PyTorch implementation of the selective SSM used in
Mamba (no fused CUDA kernels required), so it runs anywhere torch runs and is
fully differentiable.

Config dimensions used across the model:
    d_core  : hidden width of the SSM (D state-space dimension)
    n_state : state dimension N of the SSM (Mamba state dimensions)
    d_jump  : width of the continuous jump-affinity embedding
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor

from .utils import RMSNorm
from .ssm_scan import selective_scan


class AJS_Mamba(nn.Module):
    """
    A single AJS-Mamba core operating on a token sequence [B, L, D_in].

    Adaptive jump scanning:
        * a jump-offset predictor emits, for each token, a discrete offset
          within [-jump_radius, +jump_radius] and a continuous affinity vector
          `jump_aff` of width `d_jump`;
        * the offsets define a permutation of the sequence; the selective scan
          (including its depth-wise causal conv) runs along that permutation;
        * a jump-scan returns the sequence to the original order and folds the
          continuous affinity into the SSM state update (residual bias term).

    The number of parameters of the module (and thus "Mamba state dimensions")
    are fully configurable via d_core / n_state / d_jump.
    """

    def __init__(self, d_in: int, d_core: int = 64, n_state: int = 16,
                 d_jump: int = 16, kernel: int = 3, jump_radius: int = 4):
        super().__init__()
        self.d_in = d_in
        self.d_core = d_core
        self.n_state = n_state
        self.d_jump = d_jump
        self.kernel = kernel
        self.jump_radius = jump_radius

        self.norm = RMSNorm(d_in)
        self.in_proj = nn.Linear(d_in, d_core * 2, bias=False)
        self.conv1d = nn.Conv1d(d_core, d_core, kernel_size=kernel,
                                groups=d_core, padding=kernel - 1, bias=False)
        self.x_proj_b = nn.Linear(d_core, 2 * n_state, bias=False)
        self.dt_proj = nn.Linear(d_core, d_core, bias=True)
        self.am_log = nn.Parameter(torch.randn(d_core, n_state))
        self.out_proj = nn.Linear(d_core, d_in, bias=False)
        # bias for dt to keep it positive (initialised to keep decay sane)
        with torch.no_grad():
            self.dt_proj.bias.data.add_(1.0)
        self._B = nn.Parameter(torch.randn(n_state, n_state) * 0.1)
        self._C = nn.Parameter(torch.randn(n_state, n_state) * 0.1)

        # adaptive jump attention: weight embedding + affinity for policy grads
        self.jump_bias = nn.Parameter(torch.zeros(d_core, n_state))
        self.aff_proj = nn.Linear(d_jump, d_core, bias=False)

    def forward(self, x: Tensor, jump_perm: Tensor = None,
                jump_aff: Tensor = None):
        """
        x          : [B, L, d_in]
        jump_perm  : [B, L] int64 permutation indices (adaptive scan order).
        jump_aff   : [B, L, d_jump] continuous jump affinity embedding.
        returns    : [B, L, d_in] (residual already added by caller block)
        """
        B, L, _ = x.shape
        h = self.norm(x)
        h, z = self.in_proj(h).chunk(2, dim=-1)
        h = F.silu(h)
        if jump_perm is not None:
            h_r = torch.gather(h, 1, jump_perm.unsqueeze(-1).expand(B, L, h.size(-1)))
        else:
            h_r = h

        h_conv = h_r.transpose(1, 2)                           # [B, D, L]
        h_conv = self.conv1d(h_conv)[..., :L].transpose(1, 2)   # causal, [B, L, D]

        dt = F.softplus(self.dt_proj(h_conv) )                  # [B, L, D]
        u = F.silu(h_conv)                                       # [B, L, D]
        bc = self.x_proj_b(u)
        b_proj, c_proj = bc.split([self.n_state, self.n_state], dim=-1)
        Bm = F.softplus(b_proj) @ self._B                      # [B, L, N]
        Cm = F.softplus(c_proj) @ self._C                      # [B, L, N]
        A = -torch.exp(self.am_log.abs())                        # [D, N]

        policy_bias = None
        dz = None
        if jump_aff is not None:
            # fold the predicted jump affinity continuation into the policy
            # bias: the affine bias is a residual term of the SSM update so
            # gradients reach the jump-offset predictor through it.
            policy_bias = torch.einsum('bli,dn->bld', jump_aff,
                                        self.jump_bias)          # [B, L, D]
            dz = self.aff_proj(jump_aff)                         # [B, L, D]

        dt = dt + 1e-3
        y = selective_scan(u, dt, A, Bm, Cm,
                           dx=dz if dz is not None else None)
        if policy_bias is not None:
            y = y + policy_bias

        if jump_perm is not None:
            inv = torch.argsort(jump_perm, dim=-1)               # inverse perm
            y = torch.gather(y, 1, inv.unsqueeze(-1).expand(B, L, y.size(-1)))
        y = F.silu(y) * z
        out = self.out_proj(y)
        return out

    def extra_repr(self):
        return (f"d_in={self.d_in}, d_core={self.d_core}, n_state={self.n_state}, "
                f"d_jump={self.d_jump}, kernel={self.kernel}, "
                f"jump_radius={self.jump_radius}")