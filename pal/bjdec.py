"""Banquet-JEPA decoder ("Banquet-JEPA.md", Decoder): latents of the frozen JEPA (pal.bjepa) -> a mask on the mixture.

Dec reads the mixture's band-split STFT at sepmask's resolution (n_fft 4096 / hop 1024). That is the resolution P was
scored at, so promptsep.measures and the fixed crops carry over unchanged. The target latent comes at 50 Hz and is
linearly interpolated to the decoder's frames. It is added to every band token of its frame and FiLM'd into each axial
layer. The output is a per-bin sigmoid mask.

Training runs with the JEPA and Audio-JEPA frozen (eval, no_grad), so no reconstruction gradient reaches them. Arms:
- "pred": conditioned on the predicted latent, which is what inference has;
- "oracle": conditioned on E of the true target. This is the ceiling: what a perfect prediction would give, and so how
  much the latent itself carries.

Loss: P's recipe for one output. L1 on masked magnitudes (plain and ^0.3), plus (1 - recall) + (1 - purity) in the power
domain, with purity taken against the rest of the mixture. Targets under -20 dB of the mixture are weighted quiet_w.
Absent queries are pushed to zero.

Evaluation uses promptsep's 600 fixed validation crops (draw_eval, reproduced here so the stems' ids are kept). The
prompts are those P had: same-song, bank (inst_class) and absent. Added is bankfine, a bank clip of the stem's fine
label whose target is every part of that fine label. Rows are promptsep.eval_prompt's, so summary, paired and
crop_check apply.

  python -m pal.bjdec train --jepa PATH --arm pred|oracle --train DIR... --val DIR... --cache DIR --out DIR --slakh_root DIR --ajepa PATH
  python -m pal.bjdec eval --dec NAME PATH ... --val DIR... --bank DIR... --cache DIR --slakh_root DIR --ajepa PATH --out res.json
"""
import argparse
import json
import math
import os
import threading
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import ajepa, qenc
from .bjepa import EDGE_J, HOP_J, Fine, batch_to, clip_n, j_forward, libraries, load_ckpt as load_jepa, samplers
from .promptsep import (Library, PromptSampler, crop_check, crop_tensors, eval_prompt, group, load_act, load_ckpt as load_p,
                        load_named, mean, measures, paired, rms_norm, siblings, summary)
from .sepmask import EDGE, FS, HOP, NB, Attn, band_edges, stft
from .switch_diag import family


class Dec(nn.Module):
    def __init__(self, d=128, heads=4, layers=4, dz=256, frames=260, ckpt=True):
        super().__init__()
        e = band_edges()
        self.nb, self.wmax = len(e) - 1, max(b - a for a, b in zip(e[:-1], e[1:]))
        idx = torch.zeros(self.nb, self.wmax, dtype=torch.long)
        valid = torch.zeros(self.nb, self.wmax, dtype=torch.bool)
        for i, (a, b) in enumerate(zip(e[:-1], e[1:])):
            idx[i, :b - a] = torch.arange(a, b)
            valid[i, :b - a] = True
        self.register_buffer("idx", idx, persistent=False)
        self.register_buffer("valid", valid, persistent=False)
        self.w_in = nn.Parameter(torch.randn(self.nb, self.wmax, d) / math.sqrt(self.wmax))
        self.b_in = nn.Parameter(torch.zeros(self.nb, d))
        self.band = nn.Parameter(torch.randn(self.nb, d) * 0.02)
        self.pos = nn.Parameter(torch.randn(frames, d) * 0.02)
        self.z_in = nn.Linear(dz, d)
        self.film = nn.ModuleList(nn.Linear(dz, 2 * d) for _ in range(layers))
        for f in self.film:
            nn.init.zeros_(f.weight)
            nn.init.zeros_(f.bias)
        self.t_blocks = nn.ModuleList(Attn(d, heads) for _ in range(layers))
        self.b_blocks = nn.ModuleList(Attn(d, heads) for _ in range(layers))
        self.n_out = nn.LayerNorm(d)
        self.w_out = nn.Parameter(torch.randn(self.nb, d, self.wmax) / math.sqrt(d))
        self.b_out = nn.Parameter(torch.zeros(self.nb, self.wmax))
        self.ckpt = ckpt

    def _blk(self, blk, x):
        return checkpoint(blk, x, use_reentrant=False) if self.ckpt and self.training else blk(x)

    def forward(self, mag, z):  # mag [B, NB, T] RMS-normalised; z [B, T, dz] at these frames -> logits [B, NB, T]
        B, _, T = mag.shape
        f = mag.pow(0.5).transpose(1, 2)[:, :, self.idx] * self.valid
        x = torch.einsum("btnw,nwd->btnd", f, self.w_in) + self.b_in + self.band + self.pos[:T, None] + self.z_in(z)[:, :, None]
        d = x.shape[-1]
        for tb, bb, fl in zip(self.t_blocks, self.b_blocks, self.film):
            g, b = fl(z).chunk(2, -1)
            x = x * (1 + g[:, :, None]) + b[:, :, None]
            x = self._blk(tb, x.transpose(1, 2).reshape(B * self.nb, T, d)).view(B, self.nb, T, d).transpose(1, 2)
            x = self._blk(bb, x.reshape(B * T, self.nb, d)).view(B, T, self.nb, d)
        y = torch.einsum("btnd,ndw->btnw", self.n_out(x), self.w_out) + self.b_out
        out = y.new_zeros(B, T, NB)
        out[:, :, self.idx[self.valid]] = y[:, :, self.valid]
        return out.permute(0, 2, 1)


def to_frames(z, T_out, edge=EDGE_J):
    """Edge-trimmed latents z [B, Tz, dz] at hop 882 (row t is the frame at sample (t + edge) * 882) -> [B, T_out, dz]
    at the decoder's hop 1024, linearly interpolated, held at the ends."""
    pos = (torch.arange(T_out, device=z.device, dtype=torch.float32) * (HOP / HOP_J) - edge).clamp(0, z.shape[1] - 1)
    i0 = pos.floor().long()
    i1 = (i0 + 1).clamp(max=z.shape[1] - 1)
    w = (pos - i0)[None, :, None]
    return z[:, i0] * (1 - w) + z[:, i1] * w


def dcost(est, tgt, n0, n1):  # [Q, F, T] magnitudes, per-row norms [Q] -> [Q]
    return (est - tgt).abs().mean((1, 2)) / n0 + (est.clamp_min(1e-8).pow(0.3) - tgt.clamp_min(1e-8).pow(0.3)).abs().mean((1, 2)) / n1


def d_loss(dec, o, mix, tg, a, oracle):
    z = o["zt"] if oracle else o["zp"]
    qm, sel, pres = o["qmix"], o["sel"], o["present"]
    X = stft(mix)
    mag = X.abs()
    T = mag.shape[-1]
    zf = to_frames(z, T)
    with torch.autocast("cuda", dtype=torch.float16, enabled=mix.is_cuda and ajepa.AMP):
        lg = dec(rms_norm(mag)[qm], zf)
    M = torch.sigmoid(lg.float())
    mq = mag[qm]
    est = M * mq
    tw = tg.flatten(0, 1)[sel]
    Tg = stft(tw).abs()
    Rg = stft(mix[qm] - tw).abs()
    n0, n1 = mq.mean((1, 2)) + 1e-8, mq.clamp_min(1e-8).pow(0.3).mean((1, 2)) + 1e-8
    M2 = M.pow(2)
    nt, nr = (M2 * Tg.pow(2)).sum((1, 2)), (M2 * Rg.pow(2)).sum((1, 2))
    rec, pur = nt / (Tg.pow(2).sum((1, 2)) + 1e-8), nt / (nt + nr + 1e-8)
    db = 10 * torch.log10(Tg.pow(2).sum((1, 2)) / (mq.pow(2).sum((1, 2)) + 1e-8) + 1e-12)
    wq = torch.where(db > -20, 1.0, a.quiet_w)
    l_on = a.l1_w * dcost(est, Tg, n0, n1) + (2 - rec - pur) * wq
    l_off = a.spare_w * a.l1_w * dcost(est, torch.zeros_like(est), n0, n1)
    loss = torch.where(pres, l_on, l_off).mean()
    leak = 10 * torch.log10(est.pow(2).sum((1, 2)) / (mq.pow(2).sum((1, 2)) + 1e-8) + 1e-12)
    parts = {"rec": rec[pres].mean() if pres.any() else loss * 0, "pur": pur[pres].mean() if pres.any() else loss * 0}
    if (~pres).any():
        parts["absent_leak_db"] = leak[~pres].mean()
    return loss, parts


def build(args, ckpt=True):
    return Dec(args["d"], args["heads"], args["layers"], args["dz"], ckpt=ckpt)


def load_q(ja, a, dev):
    """The frozen query encoder the JEPA checkpoint was trained with (its saved --qenc), so the two cannot disagree."""
    kind = ja.get("qenc") or "ajepa"
    q = qenc.load(kind, dev, a.ajepa, a.passt_home or ja.get("passt_home"))
    print("query encoder", kind, "(from the JEPA checkpoint)", flush=True)
    return q


def jepa_args(a, ja):
    """The JEPA run's data settings, with this run's paths, limit and sampler seed."""
    ns = argparse.Namespace(**ja)
    for k in ("train", "val", "cache", "act_train", "act_val", "limit", "slakh_root"):
        setattr(ns, k, getattr(a, k))
    ns.seed = a.seed + 17
    ns.same_p = a.same_p
    return ns


def train(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "DONE")):
        print("already done")
        return
    jepa, ja = load_jepa(a.jepa, dev)
    jepa.requires_grad_(False)
    aj = load_q(ja, a, dev)
    ns = jepa_args(a, ja)
    lib_tr, lib_va, f_tr, f_va = libraries(ns)
    torch.manual_seed(a.seed)
    a.dz = ja["dz"]
    dec = build(vars(a)).to(dev)
    print("decoder params", round(sum(p.numel() for p in dec.parameters()) / 1e6, 3), "M | arm", a.arm, "| jepa", a.jepa, flush=True)
    opt = torch.optim.AdamW(dec.parameters(), lr=a.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda" and ajepa.AMP)
    mt = ajepa.MemTrack(dev)
    ajepa.fail_hook(dev)
    smp, vs = samplers(ns, lib_tr, lib_va, f_tr, f_va)
    q = prefetch_q(smp, a)
    val_batches = [vs.batch(a.bsz) for _ in range(a.val_batches)]
    arng = np.random.default_rng(a.seed + 99)
    oracle = a.arm == "oracle"
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    last = [time.time()]

    def watchdog():
        while True:
            time.sleep(60)
            if time.time() - last[0] > a.stall_min * 60:
                print(f"STALL: no step for {a.stall_min} min, exiting", flush=True)
                os._exit(3)

    threading.Thread(target=watchdog, daemon=True).start()

    def validate(step):
        dec.eval()
        vl = {}
        with torch.no_grad():
            for bt in val_batches:
                b = batch_to(bt, dev)
                l, p = d_loss(dec, j_forward(jepa, aj, b, None, oracle=oracle, pred=not oracle), b[0], b[1], a, oracle)
                for k, v in {"loss": l, **p}.items():
                    vl.setdefault(k, []).append(float(v))
        dec.train()
        vl = {k: round(float(np.mean(v)), 4) for k, v in vl.items()}
        print(f"VAL step {step} {json.dumps(vl)}", flush=True)
        log.write(json.dumps({"step": step, "val": vl}) + "\n")
        log.flush()
        last[0] = time.time()

    step, bad, t_start = 0, 0, time.time()
    dec.train()
    while step < a.max_steps:
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.5 * (1 + math.cos(math.pi * step / a.max_steps)) * 0.95 + 0.05)
        for g in opt.param_groups:
            g["lr"] = lr
        b = batch_to(q.get(), dev)
        with torch.no_grad():
            o = j_forward(jepa, aj, b, arng, oracle=oracle, pred=not oracle)
        loss, parts = d_loss(dec, o, b[0], b[1], a, oracle)
        if not torch.isfinite(loss):
            bad += 1
            if bad >= 50:
                print("NAN: 50 non-finite losses in a row, exiting", flush=True)
                os._exit(4)
            continue
        bad = 0
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(dec.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        last[0] = time.time()
        mt.tick()
        if step % 50 == 0 or step <= 3:
            pp = {k: round(float(v), 4) for k, v in parts.items()}
            print(f"step {step} loss {loss.item():.4f} {json.dumps(pp)} lr {lr:.2e} {(time.time() - t_start) / 3600:.3f}h{mt}", flush=True)
        if step % a.val_every == 0 or step == a.max_steps:
            validate(step)
    torch.save({"model": dec.state_dict(), "step": step, "args": vars(a)}, os.path.join(a.out, "final.pt"))
    open(os.path.join(a.out, "DONE"), "w").write(f"{step}\n")
    print("done", step, flush=True)


def prefetch_q(smp, a):
    from .sepmask import prefetch
    return prefetch(smp, a.bsz, threads=a.threads)


# ---------------- evaluation ----------------

def draw_crops(lib_va, lib_bank, f_va, f_bank, n, seed, moises_p, np_):
    """promptsep.draw_eval, unchanged in every draw, with each crop's part ids kept; then one bankfine prompt per
    eligible stem from a separate rng, so the crops and P's prompts stay those of P's runs (crop_check verifies it)."""
    smp = PromptSampler(lib_va, 16, 6.0, moises_p, seed=seed, augment=False, prompts=False)
    out = []
    for i in range(n):
        mix, parts, labs, ids, src, _ = smp.one_p()
        t, w = ids[0][0], ids[0][2]
        y = np.stack(parts)
        X = stft(torch.from_numpy(y))
        P = X.abs().pow(2)
        E = P.sum((1, 2))
        own = P >= 0.5 * P.sum(0, keepdim=True).clamp_min(1e-12)
        db = (10 * torch.log10(E / (E.sum() + 1e-12) + 1e-12)).numpy()
        own_e = ((P * own).sum((1, 2)) / (E + 1e-12)).numpy()
        rng = np.random.default_rng(1000 + i)
        elig = [j for j in range(len(parts)) if db[j] > -20 and own_e[j] > 0.05]
        pr = {}
        for j in elig:
            tj, gj, wj = ids[j]
            a = lib_va.clip(rng, tj, gj, np_, avoid_w=wj)
            if a is not None:
                pr[f"same:{j}"] = (a.astype(np.float16), [j])
            p2 = lib_bank.pick(rng, src, labs[j], set())
            b = lib_bank.clip(rng, *p2, np_) if p2 else None
            if b is not None:
                pr[f"bank:{j}"] = (b.astype(np.float16), [q for q in range(len(parts)) if labs[q] == labs[j]])
        here = {(a_, b_) for a_, b_, _ in ids}
        cand = [g for g in lib_va.keep[t] if (t, g) not in here]
        for g in (list(rng.permutation(cand)) if cand else [])[:4]:
            a = lib_va.clip(rng, t, int(g), np_)
            if a is not None:
                pr["absent_same"] = (a.astype(np.float16), [])
                break
        fams = {family(c) for c in labs} | {"winds"}
        cb = [c for s, c in lib_bank.labels if s == src and family(c) not in fams]
        for c in (list(rng.permutation(len(cb))) if cb else [])[:4]:
            p2 = lib_bank.pick(rng, src, cb[c], set())
            b = lib_bank.clip(rng, *p2, np_) if p2 else None
            if b is not None:
                pr["absent_bank"] = (b.astype(np.float16), [])
                break
        js = [j for j in elig if f"same:{j}" in pr]
        joint = sorted(int(x) for x in rng.permutation(js)[:4]) if len(js) >= 2 else []
        fl = [f_va.lab[a_][b_] for a_, b_, _ in ids]
        rng2 = np.random.default_rng(500000 + i)
        for j in elig:
            if fl[j] is None:
                continue
            p2 = f_bank.pick(rng2, src, fl[j], set())
            b = clip_n(lib_bank, rng2, *p2, np_) if p2 else None
            if b is not None:
                pr[f"bankfine:{j}"] = (b.astype(np.float16), [q for q in range(len(parts)) if fl[q] == fl[j]])
        out.append({"i": i, "src": src, "y": y.astype(np.float16), "labs": labs, "fine": fl, "elig": elig, "db": db, "prompts": pr, "joint": joint})
    return out


@torch.no_grad()
def eval_dec(jepa, aj, dec, crops, dev, oracle, chunk=8):
    """Single prompts only: same, bank, bankfine, absent_same, absent_bank (no joint inputs: one output per query)."""
    rows = []
    for c in crops:
        y, X, Xm, Po, Pw = crop_tensors(c, dev)
        n = y.shape[1]
        mixw = y.sum(0)
        keys = [k for k in c["prompts"]]
        for r0 in range(0, len(keys), chunk):
            ks = keys[r0:r0 + chunk]
            R = len(ks)
            clips = [c["prompts"][k][0].astype(np.float32) for k in ks]
            mems = [c["prompts"][k][1] for k in ks]
            L = max(len(x) for x in clips)
            qc = torch.zeros(1, R, L, device=dev)
            tg = torch.zeros(1, R, n, device=dev)
            for r, (x, mem) in enumerate(zip(clips, mems)):
                qc[0, r, :len(x)] = torch.from_numpy(x).to(dev)
                if mem:
                    tg[0, r] = y[mem].sum(0)
            ql = np.array([[len(x) for x in clips]])
            qk = torch.tensor([[1 if m else 2 for m in mems]], dtype=torch.int8, device=dev)
            o = j_forward(jepa, aj, (mixw[None], tg, qc, ql, qk), None, oracle=oracle, pred=not oracle)
            z = o["zt"] if oracle else o["zp"]
            mag = Xm.abs()[None].expand(R, -1, -1).contiguous()
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda" and ajepa.AMP):
                lg = dec(rms_norm(mag), to_frames(z, mag.shape[-1]))
            M = torch.sigmoid(lg.float())
            for r, (k, mem) in enumerate(zip(ks, mems)):
                kind = k.split(":")[0]
                if not mem:
                    lk = float(10 * torch.log10((M[r] * Xm.abs()).pow(2).sum() / (Xm.abs().pow(2).sum() + 1e-12) + 1e-12))
                    rows.append({"crop": c["i"], "src": c["src"], "kind": kind, "leak_db": round(lk, 2)})
                    continue
                g = int(k.split(":")[1])
                row = measures(M[r], X, Xm, Po, Pw, y, mem, siblings(c, g, mem), n)
                rows.append({"crop": c["i"], "src": c["src"], "j": g, "lab": c["labs"][g], "fine": c["fine"][g], "grp": group(c["labs"][g]),
                             "kind": kind, "n_mem": len(mem), **row})
    return rows


def mark_both(rows, crops):
    both = {(c["i"], j) for c in crops for j in c["elig"] if f"same:{j}" in c["prompts"] and f"bank:{j}" in c["prompts"]}
    for r in rows:
        if "j" in r:
            r["both"] = (r["crop"], r["j"]) in both
    return rows


def evaluate(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    va, van = load_named(a.val, a.limit, os.path.join(a.cache, "val"))
    bk, bkn = load_named(a.bank, a.limit, os.path.join(a.cache, "train"))
    lib_va = Library(va, van, load_act(a.act_val, a.val, a.limit, os.path.join(a.cache, "val")))
    lib_bk = Library(bk, bkn, load_act(a.act_train, a.bank, a.limit, os.path.join(a.cache, "train")))
    f_va, f_bk = Fine(lib_va, a.slakh_root), Fine(lib_bk, a.slakh_root)
    t = time.time()
    crops = draw_crops(lib_va, lib_bk, f_va, f_bk, a.crops, 4343, 0.5, int(4.0 * FS))
    av = Counter(k.split(":")[0] + "/" + c["src"] for c in crops for k in c["prompts"])
    print(f"{len(crops)} crops in {time.time() - t:.0f}s | prompts {json.dumps(dict(sorted(av.items())))}", flush=True)
    res = {"avail": dict(av), "rows": {}}
    qs = {}  # query encoders by kind, loaded on first use
    for name, path in a.p_ckpt:  # P checkpoints re-scored on these crops: the same-crop check, and P with bankfine prompts
        t = time.time()
        model, args = load_p(path, dev)
        res["rows"][name] = mark_both(eval_prompt(model, crops, dev, args["nmax"]), crops)
        print(name, f"{time.time() - t:.0f}s", json.dumps(summary(res["rows"][name])), flush=True)
        del model
    for name, path in a.dec:
        t = time.time()
        st = torch.load(path, map_location=dev)
        da = st["args"]
        dec = build(da, ckpt=False).to(dev)
        dec.load_state_dict(st["model"])
        dec.eval()
        jepa, ja = load_jepa(a.jepa_override or da["jepa"], dev)
        kind = ja.get("qenc") or "ajepa"
        if kind not in qs:
            qs[kind] = load_q(ja, a, dev)
        rows = mark_both(eval_dec(jepa, qs[kind], dec, crops, dev, da["arm"] == "oracle"), crops)
        res["rows"][name] = rows
        print(name, f"{time.time() - t:.0f}s", json.dumps(summary(rows)), flush=True)
        json.dump(res, open(a.out + ".tmp", "w"))
        os.replace(a.out + ".tmp", a.out)
        del dec, jepa
    json.dump(res, open(a.out + ".tmp", "w"))
    os.replace(a.out + ".tmp", a.out)


def j_readings(R, ref):
    """'Banquet-JEPA.md', Decoder readings. R: this kernel's rows {"J0", "J1" (pred), "J0o" (oracle), "P0s" (re-scored)};
    ref: stored P rows {"P{i}@18000" (d96 long), "P{i}s@6000" (d96 short), "Z{i}@6000" (d192 6k)}."""
    out = {}
    M = ("pur", "sisdr", "rec", "kept")
    for i in (0, 1):
        J = R.get(f"J{i}")
        if not J:
            continue
        o = {}
        for tag, P in (("p18k", ref.get(f"P{i}@18000")), ("p6k", ref.get(f"P{i}s@6000")), ("z6k", ref.get(f"Z{i}@6000"))):
            if not P:
                continue
            for m in M:
                o[f"J1_{tag}_same_{m}"] = paired(J, P, "same", "same", "pool_seen", metric=m)
                o[f"J1_{tag}_bank_{m}"] = paired(J, P, "bank", "bank", "pool_seen", unique=True, metric=m)
        O = R.get(f"J{i}o") or R.get("J0o")
        if O:
            for m in ("pur", "sisdr"):
                o[f"J2_oracle_minus_pred_bank_{m}"] = paired(O, J, "bank", "bank", "pool_seen", unique=True, metric=m)
                o[f"J2_oracle_minus_pred_same_{m}"] = paired(O, J, "same", "same", "pool_seen", metric=m)
                P = ref.get(f"P{i}@18000")
                if P:
                    o[f"J2_oracle_minus_p18k_same_{m}"] = paired(O, P, "same", "same", "pool_seen", metric=m)
        o["J3_moises_bank_minus_same"] = paired(J, J, "bank", "same", "pool_seen", src="moises", unique=True)
        o["J3_slakh_bank_minus_same"] = paired(J, J, "bank", "same", "pool_seen", src="slakh", unique=True)
        for k in ("absent_same", "absent_bank"):
            v = [r["leak_db"] for r in J if r.get("kind") == k]
            o["J4_" + k] = {"n": len(v), "median_db": round(float(np.median(v)), 2) if v else None}
        sib = [x for r in J if r.get("kind") == "same" and r.get("grp") == "pool_seen" for x in r["sib"]]
        o["J4_R3_sib"] = {"n": len(sib), "mean": mean(sib)}
        bf = [r for r in J if r.get("kind") == "bankfine" and r.get("grp") == "pool_seen"]
        o["J5_bankfine"] = {"n": len(bf), **{m: mean([r[m] for r in bf]) for m in ("sisdr", "pur", "rec")}}
        bfs = [r for r in J if r.get("kind") == "bankfine" and r.get("src") == "slakh" and r.get("grp") == "pool_seen"]
        bks = {(r["crop"], r["j"]): r for r in J if r.get("kind") == "bank" and r.get("src") == "slakh" and r.get("grp") == "pool_seen"}
        pairs = [(r, bks[(r["crop"], r["j"])]) for r in bfs if (r["crop"], r["j"]) in bks]
        fs = [x for r in bf for x in r["sib"]]  # bankfine members are every part of the fine label, so sib = same family, other fine label
        o["J5_fine_sib"] = {"n": len(fs), "mean": mean(fs)}
        o["J5_slakh_bankfine_minus_bank"] = {"n": len(pairs), **{m: mean([x[m] - y[m] for x, y in pairs]) for m in ("sisdr", "pur", "rec")}}
        P18 = ref.get(f"P{i}@18000")
        for m in ("pur", "sisdr"):  # J6, descriptive: winds, the family held out of training ("Banquet-JEPA.md", 6)
            if P18:
                o[f"J6_winds_p18k_same_{m}"] = paired(J, P18, "same", "same", "winds", metric=m)
                o[f"J6_winds_p18k_bank_{m}"] = paired(J, P18, "bank", "bank", "winds", unique=True, metric=m)
            if O:
                o[f"J6_winds_oracle_minus_pred_same_{m}"] = paired(O, J, "same", "same", "winds", metric=m)
                o[f"J6_winds_oracle_minus_pred_bank_{m}"] = paired(O, J, "bank", "bank", "winds", unique=True, metric=m)
        out[f"seed{i}"] = o
    O3, O9, P18 = R.get("J0o3k"), R.get("J0o"), ref.get("P0@18000")
    if O3:  # descriptive: the oracle on S0's step_3000.pt against the one on its final ("Banquet-JEPA.md", 6)
        o = {}
        for m in ("pur", "sisdr"):
            if O9:
                o[f"oracle3k_minus_oracle9k_same_{m}"] = paired(O3, O9, "same", "same", "pool_seen", metric=m)
                o[f"oracle3k_minus_oracle9k_bank_{m}"] = paired(O3, O9, "bank", "bank", "pool_seen", unique=True, metric=m)
            if P18:
                o[f"oracle3k_minus_p18k_same_{m}"] = paired(O3, P18, "same", "same", "pool_seen", metric=m)
        out["oracle3k"] = o
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--jepa", default=None)
    ap.add_argument("--jepa_override", default=None)
    ap.add_argument("--arm", choices=["pred", "oracle"], default="pred")
    ap.add_argument("--train", nargs="+", default=[])
    ap.add_argument("--val", nargs="+", default=[])
    ap.add_argument("--bank", nargs="+", default=[])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--slakh_root", required=True)
    ap.add_argument("--ajepa", required=True)
    ap.add_argument("--passt_home", default=None, help="pal-passt dir; default: the JEPA checkpoint's own --passt_home")
    ap.add_argument("--act_train", default=None)
    ap.add_argument("--act_val", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--same_p", type=float, default=0.0)
    ap.add_argument("--l1_w", type=float, default=0.5)
    ap.add_argument("--quiet_w", type=float, default=0.25)
    ap.add_argument("--spare_w", type=float, default=1.0)
    ap.add_argument("--bsz", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--max_steps", type=int, default=6000)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--val_batches", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--stall_min", type=float, default=20.0)
    ap.add_argument("--dec", nargs=2, action="append", metavar=("NAME", "PATH"), default=[])
    ap.add_argument("--p_ckpt", nargs=2, action="append", metavar=("NAME", "PATH"), default=[])
    ap.add_argument("--crops", type=int, default=600)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
