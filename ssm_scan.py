"""Fast pure-PyTorch selective scan with a custom autograd.Function.

The naive reference loop builds a deep autograd graph (one node per scan
step), which makes training ~20x slower than necessary.  This module
implements the same recurrent SSM with a manual forward and a closed-form
backward, so the whole scan is a single autograd node.

Forward (elementwise in D and N):
    h_0 = 0
    h[t+1] = dA[t] * h[t] + dB[t] * x[t]      dA = exp(dt*A), dB = dt*B
    y[t]   = (h[t+1] . C[t]).sum(N)           (+ dx term if given)
"""
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.autograd import Function


class SelectiveScanFn(Function):
    @staticmethod
    def forward(ctx, u, dt, A, B, C, dx=None):
        """u:[B,L,D] dt:[B,L,D] A:[D,N] B:[B,L,N] C:[B,L,N] dx:[B,L,D]|None
        -> y:[B,L,D]"""
        Bsz, L, D = u.shape
        N = A.shape[1]
        A4 = A.unsqueeze(0).unsqueeze(0)                 # [1,1,D,N]
        dA = torch.exp(dt.unsqueeze(-1) * A4)            # [B,L,D,N]
        dB = dt.unsqueeze(-1) * B.unsqueeze(2)           # [B,L,D,N]
        x = u.unsqueeze(-1)                              # [B,L,D,1]

        h = torch.zeros(Bsz, D, N, device=u.device, dtype=u.dtype)
        hs = torch.empty_like(dA)                        # h[t+1]
        hs_prev = torch.empty_like(dA)                   # h[t]
        y = torch.empty(Bsz, L, D, device=u.device, dtype=u.dtype)
        if dx is not None:
            dxb = dx.unsqueeze(-1)                       # [B,L,D,1]
            for t in range(L):
                hs_prev[:, t] = h
                h = dA[:, t] * h + dB[:, t] * x[:, t]
                hs[:, t] = h
                y[:, t] = (h * C[:, t].unsqueeze(1)).sum(-1) \
                          + (h * dxb[:, t]).sum(-1)
        else:
            for t in range(L):
                hs_prev[:, t] = h
                h = dA[:, t] * h + dB[:, t] * x[:, t]
                hs[:, t] = h
                y[:, t] = (h * C[:, t].unsqueeze(1)).sum(-1)
        ctx.save_for_backward(u, dt, A, B, C, dA, dB, hs, hs_prev, x,
                              dx if dx is not None else u.new_zeros(()))
        ctx.has_dx = dx is not None
        return y

    @staticmethod
    def backward(ctx, g_y):
        (u, dt, A, B, C, dA, dB, hs, hs_prev, x,
         dx) = ctx.saved_tensors
        Bsz, L, D = u.shape
        N = A.shape[1]
        use_dx = ctx.has_dx

        gC = torch.zeros_like(C)
        gA = torch.zeros_like(A)
        gdt = torch.zeros_like(dt)
        gB = torch.zeros_like(B)
        gx = torch.zeros_like(u)
        gdx = torch.zeros_like(u) if use_dx else None

        v = torch.zeros(Bsz, D, N, device=u.device, dtype=u.dtype)
        A_u = A.unsqueeze(0)                          # [1,D,N]
        for t in range(L - 1, -1, -1):
            # full adjoint of state h[t+1]
            v_t1 = v + g_y[:, t, :, None] * C[:, t, :][:, None, :]
            if use_dx:
                v_t1 = v_t1 + g_y[:, t, :, None] * dx[:, t, :][:, :, None]

            ht1 = hs[:, t]                             # h[t+1]
            ht0 = hs_prev[:, t]                        # h[t]
            xt = x[:, t]                               # [B,D,1]

            gC[:, t] = (g_y[:, t, :, None] * ht1).sum(1)
            if use_dx:
                gdx[:, t] = (g_y[:, t, :, None] * ht1).sum(-1)

            gdA = v_t1 * ht0
            gdB = v_t1 * xt
            gx[:, t] = (dB[:, t] * v_t1).sum(-1)

            gdt[:, t] = (gdA * dA[:, t] * A_u).sum(-1) \
                + (gdB * B[:, t][:, None, :]).sum(-1)
            gA = gA + (gdA * dA[:, t] * dt[:, t][:, :, None]).sum(0)
            gB[:, t] = (gdB * dt[:, t][:, :, None]).sum(1)
            v = dA[:, t] * v_t1

        return gx, gdt, gA, gB, gC, gdx


def selective_scan(u, dt, A, B, C, dx=None):
    """Fast selective scan (single autograd node)."""
    return SelectiveScanFn.apply(u, dt, A, B, C, dx)


def _gradcheck():
    """Verify against the naive autograd loop."""
    from torch.autograd import gradcheck
    torch.manual_seed(0)
    B, L, D, N = 1, 7, 8, 4

    def naive(u, dt, A, Bm, C, dx):
        A4 = A.unsqueeze(0).unsqueeze(0)
        dA = torch.exp(dt.unsqueeze(-1) * A4)
        dB = dt.unsqueeze(-1) * Bm.unsqueeze(2)
        x = u.unsqueeze(-1)
        h = torch.zeros((B, D, N), device=u.device, dtype=u.dtype)
        y = torch.empty(B, L, D, device=u.device, dtype=u.dtype)
        dxb = dx.unsqueeze(-1)
        for t in range(L):
            h = dA[:, t] * h + dB[:, t] * x[:, t]
            y[:, t] = (h * C[:, t].unsqueeze(1)).sum(-1) + \
                      (h * dxb[:, t]).sum(-1)
        return y

    u = torch.randn(B, L, D, requires_grad=True)
    dt = torch.rand(B, L, D).requires_grad_()
    A = -torch.rand(D, N).requires_grad_()
    Bm = torch.randn(B, L, N).requires_grad_()
    C = torch.randn(B, L, N).requires_grad_()
    dx = torch.randn(B, L, D).requires_grad_()

    y1 = naive(u, dt, A, Bm, C, dx)
    g1 = torch.autograd.grad(y1.sum(), [u, dt, A, Bm, C, dx])
    y2 = selective_scan(u, dt, A, Bm, C, dx)
    g2 = torch.autograd.grad(y2.sum(), [u, dt, A, Bm, C, dx])
    for a, b, name in zip(g1, g2, ["u", "dt", "A", "B", "C", "dx"]):
        err = (a - b).abs().max().item()
        print(f"grad {name}: max abs err {err:.3e}")
    ok = all((a - b).abs().max().item() < 1e-5 for a, b in zip(g1, g2))
    print("gradcheck:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    _gradcheck()