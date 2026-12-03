"""Learned objectifier: Lin-CAE mix latent chunk -> a variable number of object latents (permutation-invariant slots).

Data: latent_cache.py npz files. One example is one 10 s codec chunk [64, 108] of a real mix encoding. Targets are the
track's stems grouped by instrument class (summed latents; the codec is approximately additive), keeping the groups
that are active in that chunk. Training uses Hungarian matching between K slots and the active targets. The loss is
MSE on matched slots plus BCE on slot existence; everything is scaled by the chunk's mix RMS.

Model: a time transformer over the mix chunk, then axial blocks over (slot, time) tokens.

Resumable: writes last.pt every --ckpt_min minutes and resumes from it. It stops at --hours of training wall clock
and then writes DONE. Validation logs per-class latent SNR of the matched slot, alongside the "mix as estimate"
baseline.
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

MUSDB_CLASS = {"drums": "Drums", "bass": "Bass", "other": "other"}


def load_split(dirs, min_rel_db=-30.0, limit=None):
    """Returns a list of (z_mix [N,64,F] f16, groups [G,N,64,F] f16, active [G,N] bool, classes [G])."""
    files = sorted(f for d in dirs for f in glob.glob(os.path.join(d, "*.npz")))[:limit]
    out = []
    for f in files:
        try:
            d = np.load(f)
            zm, zs, info = d["z_mix"], d["z_stems"], json.loads(str(d["info"]))
        except Exception as e:
            print("skip", f, repr(e), flush=True)
            continue
        cls = [MUSDB_CLASS.get(i["inst_class"], i["inst_class"]) if os.path.basename(f).startswith("musdb") else i["inst_class"]
               for i in info]
        names = sorted(set(cls))
        groups = np.stack([zs[[j for j, c in enumerate(cls) if c == n]].astype(np.float32).sum(0) for n in names])
        e_mix = (zm.astype(np.float32) ** 2).mean((1, 2)) + 1e-8
        e_g = (groups ** 2).mean((2, 3))
        active = 10 * np.log10(e_g / e_mix + 1e-12) > min_rel_db
        keep = e_mix > 1e-5  # drop silent chunks
        if not keep.any():
            continue
        out.append((zm[keep], groups[:, keep].astype(np.float16), active[:, keep], names))
    return out


class Sampler:
    def __init__(self, data, k, seed=0):
        self.data, self.k = data, k
        n = np.array([d[0].shape[0] for d in data], np.float64)
        self.p = n / n.sum()
        self.rng = np.random.default_rng(seed)

    def batch(self, b):
        x = np.zeros((b, 64, 108), np.float32)
        y = np.zeros((b, self.k, 64, 108), np.float32)
        m = np.zeros((b, self.k), bool)
        cls = [[None] * self.k for _ in range(b)]
        for i, t in enumerate(self.rng.choice(len(self.data), b, p=self.p)):
            zm, g, act, names = self.data[t]
            c = self.rng.integers(zm.shape[0])
            x[i] = zm[c]
            idx = np.flatnonzero(act[:, c])[: self.k]
            y[i, : len(idx)] = g[idx, c]
            m[i, : len(idx)] = True
            for j, gi in enumerate(idx):
                cls[i][j] = names[gi]
        return x, y, m, cls


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, h, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        h = self.n1(x)
        x = x + self.att(h, h, h, need_weights=False)[0]
        return x + self.ff(self.n2(x))


class Objectifier(nn.Module):
    def __init__(self, k=12, d=384, heads=6, enc_layers=4, dec_layers=4, frames=108):
        super().__init__()
        self.k = k
        self.inp = nn.Linear(64, d)
        self.pos = nn.Parameter(torch.randn(1, frames, d) * 0.02)
        self.enc = nn.ModuleList(Block(d, heads) for _ in range(enc_layers))
        self.slot = nn.Parameter(torch.randn(1, k, 1, d) * 0.5)
        self.t_blocks = nn.ModuleList(Block(d, heads) for _ in range(dec_layers))
        self.s_blocks = nn.ModuleList(Block(d, heads) for _ in range(dec_layers))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64))
        self.exist = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, x):  # x [B,64,F] (scaled) -> slots [B,K,64,F], exist logits [B,K]
        B, _, Fr = x.shape
        h = self.inp(x.transpose(1, 2)) + self.pos
        for blk in self.enc:
            h = blk(h)
        t = h[:, None] + self.slot  # [B,K,F,d]
        d = t.shape[-1]
        for tb, sb in zip(self.t_blocks, self.s_blocks):
            t = tb(t.reshape(B * self.k, Fr, d)).reshape(B, self.k, Fr, d)
            t = sb(t.transpose(1, 2).reshape(B * Fr, self.k, d)).reshape(B, Fr, self.k, d).transpose(1, 2)
        return self.out(t).transpose(2, 3), self.exist(t.mean(2)).squeeze(-1)


def match(pred, y, m):
    """Hungarian matching per example. Returns (slot index, target index) pairs per example."""
    with torch.no_grad():
        cost = ((pred[:, :, None] - y[:, None]) ** 2).mean((3, 4)).float().cpu().numpy()  # [B,K,K]
    pairs = []
    for b in range(pred.shape[0]):
        tj = np.flatnonzero(m[b])
        if len(tj) == 0:
            pairs.append((np.zeros(0, int), tj))
            continue
        r, c = linear_sum_assignment(cost[b][:, tj])
        pairs.append((r, tj[c]))
    return pairs


def losses(model, x, y, m, dev, sum_w):
    s = x.pow(2).mean((1, 2), keepdim=True).sqrt() + 1e-4  # per-chunk mix RMS
    xs, ys = x / s, y / s[:, None]
    pred, ex = model(xs)
    pairs = match(pred, ys, m)
    bi = np.concatenate([np.full(len(r), b) for b, (r, _) in enumerate(pairs)]).astype(int)
    si = np.concatenate([r for r, _ in pairs]).astype(int)
    ti = np.concatenate([c for _, c in pairs]).astype(int)
    rec = F.mse_loss(pred[bi, si].float(), ys[bi, ti].float()) if len(bi) else pred.sum() * 0
    tgt_ex = torch.zeros_like(ex)
    tgt_ex[bi, si] = 1
    exl = F.binary_cross_entropy_with_logits(ex.float(), tgt_ex.float())
    on = torch.sigmoid(ex)[:, :, None, None]
    sml = F.mse_loss((pred * on).sum(1).float(), xs.float())
    return rec + 0.1 * exl + sum_w * sml, (rec.item(), exl.item(), sml.item()), (pred, ex, pairs, xs, ys)


@torch.no_grad()
def validate(model, sampler, dev, n_batches, bsz):
    model.eval()
    per = {}
    tot = []
    for _ in range(n_batches):
        x, y, m, cls = sampler.batch(bsz)
        x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            loss, parts, (pred, ex, pairs, xs, ys) = losses(model, x, y, m, dev, 0.0)
        tot.append(parts[0])
        for b, (r, c) in enumerate(pairs):
            for si, ti in zip(r, c):
                t, p = ys[b, ti].float(), pred[b, si].float()
                snr = 10 * torch.log10(t.pow(2).sum() / ((t - p).pow(2).sum() + 1e-8)).item()
                base = 10 * torch.log10(t.pow(2).sum() / ((t - xs[b]).pow(2).sum() + 1e-8)).item()
                per.setdefault(cls[b][ti], []).append((snr, base))
    model.train()
    rows = {k: (float(np.mean([a for a, _ in v])), float(np.mean([b for _, b in v])), len(v)) for k, v in per.items()}
    return float(np.mean(tot)), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--bsz", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--sum_w", type=float, default=0.1)
    ap.add_argument("--val_every", type=int, default=2000)
    ap.add_argument("--ckpt_min", type=float, default=10.0)
    ap.add_argument("--limit", type=int, default=None, help="tracks per split (smoke tests)")
    ap.add_argument("--max_steps", type=int, default=None)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "DONE")):
        print("already done")
        return
    t0 = time.time()
    tr, va = load_split(a.train, limit=a.limit), load_split(a.val, limit=a.limit)
    print(f"loaded {len(tr)} train / {len(va)} val tracks, {sum(d[0].shape[0] for d in tr)} train chunks in {time.time() - t0:.0f}s", flush=True)
    act = np.concatenate([d[2].sum(0) for d in tr])
    print(f"active groups per chunk: mean {act.mean():.2f} max {act.max()} (K={a.k}); groups per track mean {np.mean([len(d[3]) for d in tr]):.1f}", flush=True)
    model = Objectifier(k=a.k, d=a.d, enc_layers=a.layers, dec_layers=a.layers).to(dev)
    print("params", sum(p.numel() for p in model.parameters()) / 1e6, "M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    step, used = 0, 0.0
    ck = os.path.join(a.out, "last.pt")
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); step, used = st["step"], st["used_s"]
        print("resumed at step", step, flush=True)
    budget = a.hours * 3600
    total_steps_est = None
    trs, vas = Sampler(tr, a.k, seed=step), Sampler(va, a.k, seed=12345)
    t_last_ck, t_start = time.time(), time.time() - used
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    best = float("inf")
    while True:
        used = time.time() - t_start
        if used > budget or (a.max_steps and step >= a.max_steps):
            break
        frac = used / budget
        lr = a.lr * min(1.0, step / 1000) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.95 + 0.05)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y, m, _ = trs.batch(a.bsz)
        x, y = torch.from_numpy(x).to(dev, non_blocking=True), torch.from_numpy(y).to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            loss, parts, _ = losses(model, x, y, m, dev, a.sum_w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 100 == 0:
            print(f"step {step} rec {parts[0]:.4f} exist {parts[1]:.4f} sum {parts[2]:.4f} lr {lr:.2e} {used / 3600:.2f}h", flush=True)
        if step % a.val_every == 0 or (a.max_steps and step == a.max_steps):
            vl, rows = validate(model, vas, dev, 20 if not a.limit else 2, a.bsz)
            print(f"VAL step {step} rec {vl:.4f}", flush=True)
            for k, (snr, base, n) in sorted(rows.items(), key=lambda r: -r[1][2]):
                print(f"   {k:22} slotSNR {snr:6.2f} dB  mixSNR {base:6.2f} dB  n {n}", flush=True)
            log.write(json.dumps({"step": step, "hours": used / 3600, "val_rec": vl, "per_class": rows}) + "\n"); log.flush()
            if vl < best:
                best = vl
                torch.save({"model": model.state_dict(), "step": step, "args": vars(a), "val_rec": vl}, os.path.join(a.out, "best.pt"))
        if time.time() - t_last_ck > a.ckpt_min * 60:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "used_s": time.time() - t_start, "args": vars(a)}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            t_last_ck = time.time()
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "used_s": time.time() - t_start, "args": vars(a)}, ck)
    open(os.path.join(a.out, "DONE"), "w").write(f"{step}\n")
    print("done", step, flush=True)


if __name__ == "__main__":
    main()
