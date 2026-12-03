"""Gate 1.1: full FP32 training-step profile, one config per clean process.

    python -m pal.s6.profile --all --out gate11.json      (spawns one process per row)
    python -m pal.s6.profile --one '<json>'              (one row)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import torch

from .loss import banquet_l1snr
from .model import Config, SepNet, count_params

BASE = dict(backbone="dual", bands="mel60", D=128, L=6, time_op="mamba2")
ROWS = {
    "bsrnn": dict(backbone="bsrnn", bands="musical64", D=128, L=8),
    "mamba2": dict(BASE),
    "mamba1": dict(BASE, time_op="mamba1"),
    "gru": dict(BASE, time_op="gru"),
    "rope": dict(BASE, time_op="rope"),
    "mamba2_D192": dict(BASE, D=192),
    "mamba2_L8": dict(BASE, L=8),
    "mamba2_bandml": dict(BASE, film="band_ml"),
    "mamba2_q32": dict(BASE, ssm_q=32),
    "mamba2_q16": dict(BASE, ssm_q=16),
    "mamba2_q32_nockpt": dict(BASE, ssm_q=32, ckpt=False),
    "mamba1_nockpt": dict(BASE, time_op="mamba1", ckpt=False),
    "gru_nockpt": dict(BASE, time_op="gru", ckpt=False),
}


def check_mamba1():
    from .mamba1 import selective_scan
    torch.manual_seed(0)
    N, d, L, S = 2, 8, 50, 16
    u = torch.randn(N, d, L, device="cuda")
    delta = torch.rand(N, d, L, device="cuda") * 0.1
    A = -torch.rand(d, S, device="cuda") * 4
    B, C = torch.randn(N, S, L, device="cuda"), torch.randn(N, S, L, device="cuda")
    D = torch.randn(d, device="cuda")
    out = selective_scan(u, delta, A, B, C, D)
    h = torch.zeros(N, d, S, device="cuda")
    ys = []
    for t in range(L):
        h = torch.exp(delta[:, :, t, None] * A[None]) * h + delta[:, :, t, None] * B[:, None, :, t] * u[:, :, t, None]
        ys.append((h * C[:, None, :, t]).sum(-1) + D * u[:, :, t])
    ref = torch.stack(ys, -1)
    return float((out - ref).abs().max() / ref.abs().max())


def one(spec):
    cfg = Config(**spec["cfg"])
    B, secs, steps, warm = spec["batch"], spec["seconds"], spec["steps"], spec["warm"]
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    res = {"name": spec["name"], "batch": B, "seconds": secs}
    if cfg.time_op == "mamba1" and cfg.backbone == "dual":
        res["mamba1_forward_rel_err"] = check_mamba1()
    m = SepNet(cfg).to(dev).train()
    res["params_M"] = round(count_params(m) / 1e6, 3)
    opt = torch.optim.AdamW(m.parameters(), 1e-4)
    n = int(secs * 44100)
    x = torch.randn(B, 2, n, device=dev) * 0.1
    q = torch.randn(B, 768, device=dev)
    tgt = x * 0.5
    losses = []
    for i in range(warm + steps):
        if i == warm:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
        opt.zero_grad(set_to_none=True)
        out = m(x, q)
        loss, _ = banquet_l1snr(out, tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0)
        opt.step()
        losses.append(loss.detach())
    torch.cuda.synchronize()
    sps = (time.time() - t0) / steps
    free, total = torch.cuda.mem_get_info()
    res.update(sec_per_step=round(sps, 4), samples_per_s=round(B / sps, 3),
               steps_per_h=int(3600 / sps),
               gib_alloc=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
               gib_reserved=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2),
               mem_free_gib=round(free / 2 ** 30, 2), mem_total_gib=round(total / 2 ** 30, 2),
               finite=bool(torch.isfinite(torch.stack(losses)).all()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--one")
    ap.add_argument("--rows", default=",".join(ROWS))
    ap.add_argument("--batches", default="2,4")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--out", default="gate11.json")
    a = ap.parse_args()
    if a.one:
        print("ROW " + json.dumps(one(json.loads(a.one))), flush=True)
        return
    results = []
    for name in a.rows.split(","):
        for B in (int(b) for b in a.batches.split(",")):
            spec = {"name": name, "cfg": ROWS[name], "batch": B, "seconds": a.seconds,
                    "steps": a.steps, "warm": a.warm}
            p = subprocess.run([sys.executable, "-m", "pal.s6.profile", "--one", json.dumps(spec)],
                               capture_output=True, text=True, timeout=900)
            rows = [l for l in p.stdout.splitlines() if l.startswith("ROW ")]
            if rows:
                r = json.loads(rows[0][4:])
            else:
                r = {"name": name, "batch": B, "seconds": a.seconds, "error": (p.stderr or "")[-600:]}
            results.append(r)
            print(json.dumps(r), flush=True)
            json.dump(results, open(a.out, "w"), indent=1)
    print("PROFILE_DONE", flush=True)


if __name__ == "__main__":
    main()
