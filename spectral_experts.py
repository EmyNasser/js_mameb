"""Shared spectral Mamba experts.

The spectral branch of the JS-MoMEB block models cross-channel (band)
correlations with `num_spectral` selective state-space experts.  The experts
are *shared*: the same trainable module is invoked by every JS-MoMEB block,
so the spectral modelling cost does not grow with the number of blocks.

Implementation (scan along the band/channel axis):
    x : [B, L, C] token sequence, C learned spectral-spatial channels
    s = x.transpose(1, 2)                    # [B, C, L]  -> time axis = C
    s = Linear(L -> d_core)(s)               # [B, C, d_core] spatial signature
    causal depth-wise conv along the band axis C
    selective scan over C (state carries the embedded spatial signature)
    out = Linear(d_core -> L) and transpose back to [B, L, C]
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .ajs_mamba import selective_scan


class SpectralMambaExpert(nn.Module):
    """One spectral scanning expert (scan along the band/channel axis)."""

    def __init__(self, n_tokens: int, d_core: int = 48, n_state: int = 16):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_core = d_core
        self.n_state = n_state
        self.in_proj = nn.Linear(n_tokens, d_core)
        self.conv = nn.Conv1d(d_core, d_core, kernel_size=3, padding=2,
                              groups=d_core, bias=False)
        self.x_proj_b = nn.Linear(d_core, 2 * n_state)
        self.dt_proj = nn.Linear(d_core, d_core)
        self.am_log = nn.Parameter(torch.randn(d_core, n_state))
        self._B = nn.Parameter(torch.randn(n_state, n_state) * 0.1)
        self._C = nn.Parameter(torch.randn(n_state, n_state) * 0.1)
        self.out_proj = nn.Linear(d_core, n_tokens)
        with torch.no_grad():
            self.dt_proj.bias.data.fill_(0.8)

    def forward(self, x: Tensor) -> Tensor:
        """x : [B, L, C] -> [B, L, C] (spectral-modelled output)."""
        B, L, C = x.shape
        s = x.transpose(1, 2)                      # [B, C, L]
        s = F.silu(self.in_proj(s))                # [B, C, d_core]
        sc = self.conv(s.transpose(1, 2))[..., :C] # depthwise conv over band axis
        sc = sc.transpose(1, 2)                    # [B, C, d_core]
        u = F.silu(sc)
        dt = F.softplus(self.dt_proj(u)) + 1e-3    # [B, C, d_core]
        b_, c_ = self.x_proj_b(u).split([self.n_state, self.n_state], dim=-1)
        Bm = F.softplus(b_) @ self._B              # [B, C, N]
        Cm = F.softplus(c_) @ self._C              # [B, C, N]
        A = -torch.exp(self.am_log.abs())          # [d_core, N]
        y = selective_scan(u, dt, A, Bm, Cm, dx=None)   # [B, C, d_core]
        out = self.out_proj(y).transpose(1, 2)     # [B, L, C]
        return out

    def extra_repr(self):
        return f"n_tokens={self.n_tokens}, d_core={self.d_core}, n_state={self.n_state}"


class SharedSpectralExperts(nn.Module):
    """`num_spectral` spectral experts invoked (and thus shared) across all
    JS-MoMEB blocks; combined with a per-token soft gate."""

    def __init__(self, num_spectral: int, n_tokens: int, d_core: int = 48,
                 n_state: int = 16, d_model: int = 64):
        super().__init__()
        self.num_spectral = num_spectral
        self.experts = nn.ModuleList([
            SpectralMambaExpert(n_tokens, d_core, n_state)
            for _ in range(num_spectral)
        ])
        self.gate = nn.Linear(d_model, num_spectral)

    def forward(self, x: Tensor) -> Tensor:
        """x : [B, L, C] -> gated combination of the S spectral experts."""
        B, L, C = x.shape
        g = F.softmax(self.gate(x.mean(dim=1, keepdim=True).expand(B, L, -1)),
                      dim=-1)                                # [B, L, S]
        acc = None
        for i, e in enumerate(self.experts):
            o = e(x)
            acc = o * g[..., i:i + 1] if acc is None else acc + o * g[..., i:i + 1]
        return acc

    def extra_repr(self):
        return f"num spectral experts = {self.num_spectral} (shared across blocks)"