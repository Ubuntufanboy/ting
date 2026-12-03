"""Fallback (a): Mamba-1 on the sm_61 `selective_scan_cuda` extension built from source (needed only on sm_61 GPUs).
Wrapper ported from the earlier pal/sepv6/model.py; checked against the naive recurrence in
pal.s6.profile before it is timed."""
from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


def load_ext():
    for p in (os.environ.get("MAMBA_BUILD", "mamba_build"),
              os.environ.get("MAMBA_SRC", "mamba")):
        if p not in sys.path:
            sys.path.append(p)
    import selective_scan_cuda
    return selective_scan_cuda


class _Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, delta, A, B, C, D):
        ss = load_ext()
        u, delta, A, B, C, D = (t.contiguous() for t in (u, delta, A, B, C, D))
        B4, C4 = B.unsqueeze(1), C.unsqueeze(1)
        out, x, *_ = ss.fwd(u, delta, A, B4, C4, D, None, None, False)
        ctx.save_for_backward(u, delta, A, B4, C4, D, x)
        return out

    @staticmethod
    def backward(ctx, dout):
        ss = load_ext()
        u, delta, A, B4, C4, D, x = ctx.saved_tensors
        du, dd, dA, dB, dC, dD, *_ = ss.bwd(u, delta, A, B4, C4, D, None, None, dout.contiguous(), x,
                                            None, None, False, False)
        return du, dd, dA, dB.squeeze(1), dC.squeeze(1), dD


selective_scan = _Scan.apply


class Mamba1Branch(nn.Module):
    def __init__(self, d, state=16, conv=4, dt_min=1e-3, dt_max=1e-1):
        super().__init__()
        load_ext()
        self.S, self.rank = state, max(1, math.ceil(d / 16))
        self.in_proj = nn.Linear(d, 2 * d, bias=False)
        self.conv = nn.Conv1d(d, d, conv, groups=d, padding=conv - 1)
        self.x_proj = nn.Linear(d, self.rank + 2 * state, bias=False)
        self.dt_proj = nn.Linear(self.rank, d)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, state + 1, dtype=torch.float32)).repeat(d, 1))
        self.D = nn.Parameter(torch.ones(d))
        self.out_proj = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            dt = torch.exp(torch.rand(d) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.A_log._no_wd = self.D._no_wd = self.dt_proj.bias._no_wd = True

    def forward(self, u):  # [N, L, d]
        L = u.shape[1]
        x, z = self.in_proj(u).chunk(2, -1)
        x = F.silu(self.conv(x.transpose(1, 2))[..., :L])           # [N, d, L]
        dbl = self.x_proj(x.transpose(1, 2))
        delta, B, C = dbl.split([self.rank, self.S, self.S], -1)
        delta = F.softplus(self.dt_proj(delta)).transpose(1, 2)
        y = selective_scan(x, delta, -torch.exp(self.A_log), B.transpose(1, 2), C.transpose(1, 2), self.D)
        return self.out_proj(y.transpose(1, 2) * F.silu(z))
