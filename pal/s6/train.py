"""Training loop (FP32 only). Used unchanged by the experiment arms and by the long production run.

Production-run behaviour (unknown wall-clock budget): linear warmup, then constant LR; the LR is
only lowered by a validation plateau (--plateau) or by hand (write the new multiplier into
<out>/lr_mult). `last.pt` is rewritten atomically every --save-minutes and `--resume` continues from
it; `best.pt` tracks the best EMA validation macro SNR; <out>/STOP stops cleanly.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing
import os
import shutil
import sys
import time

import numpy as np
import torch

from .data import (FS, ItemAudio, SampleCfg, TrainSet, load_queries, load_songs, query_stats,
                   val_items)
from .evaluate import run_items, summary
from .loss import banquet_l1snr, l1snr_per_item, mr_stft
from .model import Config, SepNet, config_dict, count_params


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--manifest", default=os.path.join(os.path.dirname(__file__), "split_artist5.json"))
    ap.add_argument("--out", required=True)
    # model
    for f, d in Config().__dict__.items():
        if isinstance(d, bool):
            continue
        ap.add_argument("--" + f.replace("_", "-"), type=type(d), default=None)
    ap.add_argument("--no-ckpt", action="store_true")
    ap.add_argument("--presence", action="store_true")
    # data
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--neg-ratio", type=float, default=0.0)
    ap.add_argument("--remix-p", type=float, default=0.0)
    ap.add_argument("--drop-p", type=float, default=0.0)
    ap.add_argument("--random-query-p", type=float, default=0.25)
    ap.add_argument("--sampler", choices=["balanced", "cooccur"], default="balanced")
    # optimisation
    ap.add_argument("--opt", choices=["adamw", "adam"], default="adamw")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500, help="optimizer steps")
    ap.add_argument("--clip", type=float, default=10.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--loss", choices=["l1snr", "l1snr_dbm", "mr_replace", "mr_add"], default="l1snr")
    ap.add_argument("--classes", default=None, help="comma-separated: query only these classes")
    ap.add_argument("--warm-classes", default=None,
                    help="stage 0: query only these classes for the first --warm-class-steps steps")
    ap.add_argument("--warm-class-steps", type=int, default=0)
    ap.add_argument("--alpha-hold", type=int, default=0,
                    help="soft group targets: alpha = 1 (whole VDBO group) until this step ...")
    ap.add_argument("--alpha-decay", type=int, default=0,
                    help="... then linear decay to --alpha-floor over this many steps")
    ap.add_argument("--alpha-floor", type=float, default=0.0,
                    help="end value; <out>/alpha_floor (a number) overrides it live")
    ap.add_argument("--alpha-start", type=float, default=1.0,
                    help="alpha before --alpha-hold (1 = the whole group)")
    ap.add_argument("--cross-floor", type=float, default=None,
                    help="separate end value for same-VDBO-group stems of a different parent, same "
                         "start/hold/decay (default: follow alpha); <out>/cross_floor overrides it live")
    ap.add_argument("--coarse-until", type=int, default=0,
                    help="stage 0: target = the whole VDBO group of the queried class until this step")
    ap.add_argument("--coarse-anneal", type=int, default=0,
                    help="then the share of group targets falls linearly to 0 over this many steps")
    ap.add_argument("--warm-loss", choices=["none", "snr"], default="none",
                    help="stage 0 loss for the first --warm-loss-steps steps (snr = L2 energy ratio)")
    ap.add_argument("--warm-loss-steps", type=int, default=0)
    ap.add_argument("--mr-weight", type=float, default=1.0)
    ap.add_argument("--dbm-eps", type=float, default=1e-3,
                    help="DecibelMatch power floor; query-bandit uses 1e-3 (-30 dB)")
    ap.add_argument("--dbm-weight", type=float, default=1.0)
    ap.add_argument("--pres-weight", type=float, default=1.0)
    ap.add_argument("--lr-half-life", type=float, default=0,
                    help="exponential LR decay half-life in training samples (0 = constant). Banquet's "
                         "StepLR 0.98 per 8192 samples is a half-life of about 281000")
    ap.add_argument("--plateau", type=int, default=0, help="evals without a new best before LR x factor")
    ap.add_argument("--plateau-factor", type=float, default=0.5)
    ap.add_argument("--min-lr-mult", type=float, default=0.1)
    ap.add_argument("--train-only", default=None,
                    help="comma-separated parameter-name prefixes to train (freeze the rest)")
    # run control
    ap.add_argument("--hours", type=float, default=0.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-batch", type=int, default=4)
    ap.add_argument("--val-per", type=int, default=2)
    ap.add_argument("--val-max", type=int, default=0, help="subsample validation items (smoke)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-minutes", type=float, default=15.0)
    ap.add_argument("--keep-every", type=int, default=0, help="also keep step_N.pt snapshots")
    ap.add_argument("--init", default=None)
    ap.add_argument("--continue-from", default=None,
                    help="warm-add a module mid-run: model and EMA loaded by name, the step is kept (so "
                         "stage schedules and LR decay continue), fresh optimizer, LR re-warmup")
    ap.add_argument("--rewarmup", type=int, default=300)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overfit", type=int, default=0, help="sanity: train on this many fixed examples")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


def make_cfg(a):
    c = Config()
    for f in c.__dict__:
        v = getattr(a, f, None)
        if v is not None and not isinstance(getattr(c, f), bool):
            setattr(c, f, v)
    c.ckpt = not a.no_ckpt
    c.presence = a.presence
    return c


def make_optim(model, a):
    decay, plain = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # no weight decay on norm gains, biases, SSM step/decay parameters or per-band bias tables
        leaf = n.split(".")[-1]
        no_wd = (getattr(p, "_no_wd", False) or p.ndim <= 1 or "gain" in n
                 or leaf in ("A_log", "D", "dt_bias") or ".b1." in n or ".b2." in n
                 or n.startswith("encoder.bias"))
        (plain if no_wd else decay).append(p)
    cls = torch.optim.AdamW if a.opt == "adamw" else torch.optim.Adam
    wd = a.wd if a.opt == "adamw" else 0.0
    return cls([{"params": decay, "weight_decay": wd}, {"params": plain, "weight_decay": 0.0}], lr=a.lr)


def compute_loss(a, out, tgt, present, step=10 ** 12):
    if a.warm_loss == "snr" and step < a.warm_loss_steps:
        from .loss import neg_snr_per_item
        from .model import stft
        audio = neg_snr_per_item(out["audio"], tgt)
        spec = neg_snr_per_item(torch.view_as_real(out["spec"]), torch.view_as_real(stft(tgt)))
        parts = {"snrloss_audio": audio.detach(), "snrloss_spec": spec.detach()}
        w = present.float()
        loss = ((audio + spec) * w).sum() / w.sum().clamp_min(1.0)
    elif a.loss == "l1snr":
        loss, parts = banquet_l1snr(out, tgt, present=present)
    elif a.loss == "l1snr_dbm":      # query-bandit both_l1snrdbm.yml
        from .loss import banquet_dbm
        from .model import stft
        tspec = stft(tgt)
        audio = l1snr_per_item(out["audio"], tgt)
        spec = l1snr_per_item(torch.view_as_real(out["spec"]), torch.view_as_real(tspec))
        dbm = banquet_dbm(out, tgt, tspec, a.dbm_eps)
        parts = {"l1snr_audio": audio.detach(), "l1snr_spec": spec.detach(), "dbm": dbm.detach()}
        w = present.float()
        loss = ((audio + spec + a.dbm_weight * dbm) * w).sum() / w.sum().clamp_min(1.0)
    else:
        w = present.float()
        den = w.sum().clamp_min(1.0)
        if a.loss == "mr_replace":     # waveform L1SNR + MR-STFT (replaces the spectral L1SNR)
            base = l1snr_per_item(out["audio"], tgt)
            parts = {"l1snr_audio": base.detach()}
        else:
            _, parts = banquet_l1snr(out, tgt, present=present)
            from .model import stft
            base = l1snr_per_item(out["audio"], tgt) + l1snr_per_item(
                torch.view_as_real(out["spec"]), torch.view_as_real(stft(tgt)))
        mr = mr_stft(out["audio"], tgt)
        parts["mr"] = mr.detach()
        loss = ((base + a.mr_weight * mr) * w).sum() / den
    if "pres_logit" in out:
        pos = present.float()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(out["pres_logit"], pos)
        parts["bce"] = bce.detach()
        loss = loss + a.pres_weight * bce
    return loss, parts


def atomic_save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def collate(rows):
    return {k: (torch.stack([r[k] for r in rows]) if torch.is_tensor(rows[0][k])
                else torch.tensor([r[k] for r in rows])) for k in rows[0]}


def main(argv=None):
    a = parse(argv)
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    train_songs = load_songs(a.pack, a.manifest, (1, 2, 3))
    val_songs = load_songs(a.pack, a.manifest, (4,))
    queries = load_queries(a.queries)
    qdim = next(iter(queries.values())).shape[-1]
    scfg = SampleCfg(seconds=a.seconds, neg_ratio=a.neg_ratio, remix_p=a.remix_p, drop_p=a.drop_p,
                     random_query_p=a.random_query_p, sampler=a.sampler)
    items = val_items(val_songs, train_songs, a.seconds, per=a.val_per)
    keep = set(a.classes.split(",")) if a.classes else None
    if keep:
        items = [it for it in items if it["cls"] in keep]
    if a.val_max:
        items = items[::max(1, len(items) // a.val_max)][:a.val_max]

    cfg = make_cfg(a)
    cfg.q_dim = qdim
    model = SepNet(cfg)
    qm, qs = query_stats(train_songs, queries)
    model.q_mean.copy_(torch.from_numpy(qm))
    model.q_std.copy_(torch.from_numpy(qs))
    start_step, best, bad_evals, lr_mult_auto = 0, -1e9, 0, 1.0
    resume_path = os.path.join(a.out, "last.pt")
    ck, cont_ema, rewarm_from = None, None, None
    if a.resume and os.path.exists(resume_path):
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        rewarm_from = ck.get("rewarm_from")
        start_step, best = ck["step"], ck["best"]
        bad_evals, lr_mult_auto = ck.get("bad_evals", 0), ck.get("lr_mult_auto", 1.0)
        if ck.get("val_items") != len(items):
            # a score from a different validation set must not gate best.pt
            print(f"RESUME resets best ({best:.3f} was on {ck.get('val_items')} items, now {len(items)})",
                  flush=True)
            best, bad_evals = -1e9, 0
        print(f"RESUME from step {start_step} best {best:.3f}", flush=True)
    elif a.continue_from:
        src = torch.load(a.continue_from, map_location="cpu", weights_only=False)
        cur = model.state_dict()
        extra = sorted(set(src["model"]) - set(cur))
        assert not extra, f"checkpoint has weights this config lacks: {extra[:6]}"
        bad = [k for k, v in src["model"].items() if cur[k].shape != v.shape]
        assert not bad, f"shape mismatch in --continue-from: {bad[:6]}"
        model.load_state_dict(src["model"], strict=False)
        cont_ema = src.get("ema")
        start_step = rewarm_from = src["step"]
        print(f"CONTINUE from {a.continue_from} at step {start_step}: {len(src['model'])}/{len(cur)} tensors, "
              f"new: {sorted(set(cur) - set(src['model']))[:8]}; fresh optimizer, re-warmup {a.rewarmup} steps",
              flush=True)
    elif a.init:
        src = torch.load(a.init, map_location="cpu", weights_only=False)
        sd = src.get("ema") or src["model"]
        cur = model.state_dict()
        take = {k: v for k, v in sd.items() if k in cur and cur[k].shape == v.shape}
        model.load_state_dict(take, strict=False)
        print(f"INIT {a.init}: loaded {len(take)}/{len(cur)} tensors; missing "
              f"{sorted(set(cur) - set(take))[:12]}", flush=True)
    model.to(dev).train()
    if a.train_only:
        pre = tuple(a.train_only.split(","))
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith(pre))
    opt = make_optim(model, a)
    ema = copy.deepcopy(model).eval().requires_grad_(False) if a.ema > 0 else None
    if ck is not None:
        opt.load_state_dict(ck["opt"])
        if ema is not None and ck.get("ema"):
            ema.load_state_dict(ck["ema"])
    if cont_ema and ema is not None:  # shared weights keep their average; new modules start at init
        ema.load_state_dict(cont_ema, strict=False)

    warm_set = set(a.warm_classes.split(",")) if a.warm_classes else None
    in_warm = bool(warm_set) and start_step < a.warm_class_steps

    def coarse_share(s):
        if not a.coarse_until:
            return 0.0
        if s < a.coarse_until:
            return 1.0
        if a.coarse_anneal <= 0:
            return 0.0
        return round(max(0.0, 1.0 - (s - a.coarse_until) / a.coarse_anneal), 1)

    def make_set(warm, start_index):
        cfg_now = copy.copy(scfg)
        cfg_now.coarse_p = coarse_share(start_index)
        d = TrainSet(train_songs, queries, cfg_now, seed=a.seed, start_index=start_index, alpha=alpha_v,
                     alpha_cross=cross_v)
        if warm:
            d.restrict(warm_set)
        elif keep:
            d.restrict(keep)
        return d

    def make_loader(d):
        return iter(torch.utils.data.DataLoader(
            d, batch_size=a.batch, num_workers=a.workers, collate_fn=collate,
            pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0,
            prefetch_factor=3 if a.workers else None,
            multiprocessing_context="fork" if a.workers else None))

    def alpha_at(s, which="alpha_floor"):
        if not a.alpha_hold:
            return 0.0
        if s < a.alpha_hold:
            return a.alpha_start
        floor = a.alpha_floor if which == "alpha_floor" else a.cross_floor
        try:
            with open(os.path.join(a.out, which)) as f:
                floor = min(max(float(f.read().strip()), 0.0), 1.0)
        except (OSError, ValueError):
            pass
        frac = min(1.0, (s - a.alpha_hold) / max(1, a.alpha_decay))
        return a.alpha_start - frac * (a.alpha_start - floor)

    alpha_v = multiprocessing.get_context("fork").Value("d", alpha_at(start_step)) if a.alpha_hold else None
    cross_v = None
    if a.alpha_hold and a.cross_floor is not None:
        cross_v = multiprocessing.get_context("fork").Value("d", alpha_at(start_step, "cross_floor"))
        print(f"STAGE cross-parent soft targets: {cross_v.value:.3f} at step {start_step}, floor {a.cross_floor}",
              flush=True)
    if a.alpha_hold:
        print(f"STAGE soft group targets: alpha {alpha_at(start_step):.3f} at step {start_step}, hold "
              f"{a.alpha_hold}, decay {a.alpha_decay}, floor {a.alpha_floor}", flush=True)
    ds = make_set(in_warm, start_step)
    coarse_now = coarse_share(start_step)
    if a.coarse_until:
        print(f"STAGE coarse VDBO-group target share {coarse_now} at step {start_step}", flush=True)
    if a.overfit:
        it = iter(ds)
        fixed = [next(it) for _ in range(a.overfit)]

        def cycle():
            i = 0
            while True:
                yield collate([fixed[(i + j) % len(fixed)] for j in range(a.batch)])
                i += a.batch
        loader = cycle()
    else:
        loader = make_loader(ds)
    if in_warm:
        print(f"STAGE0 query classes {sorted(warm_set)} until step {a.warm_class_steps}", flush=True)
    if a.overfit:
        val_audio = None
    else:
        val_audio = ItemAudio(items, val_songs, queries, a.seconds)

    n_par = count_params(model)
    info = {"params_trainable": n_par, "params_total": count_params(model, False),
            "cfg": config_dict(model), "args": vars(a), "train_songs": len(train_songs),
            "val_songs": len(val_songs), "val_items": len(items), "classes": ds.classes,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu"}
    json.dump(info, open(os.path.join(a.out, "run.json"), "w"), indent=1)
    print(f"RUN params {n_par / 1e6:.3f} M train_songs {len(train_songs)} val_items {len(items)} "
          f"classes {len(ds.classes)} gpu {info['gpu']}", flush=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a")

    def emit(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()

    def snapshot(step, extra=None):
        d = {"model": model.state_dict(), "ema": ema.state_dict() if ema is not None else None,
             "opt": opt.state_dict(), "step": step, "best": best, "bad_evals": bad_evals,
             "val_items": len(items), "rewarm_from": rewarm_from,
             "lr_mult_auto": lr_mult_auto, "cfg": config_dict(model), "args": vars(a)}
        d.update(extra or {})
        return d

    def validate(step):
        nonlocal best, bad_evals, lr_mult_auto
        t = time.time()
        recs = {}
        nets = [("ema", ema)] if ema is not None else []
        nets.append(("raw", model))
        for name, net in nets:
            res = run_items(net, val_audio, dev, a.val_batch, swap=True)
            recs[name] = summary(res)
            json.dump(res, open(os.path.join(a.out, f"val_{name}_{step:07d}.json"), "w"))
        score = max(r["macro"] for r in recs.values())
        which = max(recs, key=lambda k: recs[k]["macro"])
        emit({"type": "val", "step": step, "hours": (time.time() - t0) / 3600,
              "val_s": time.time() - t, **{k: v for k, v in recs.items()}})
        print("VAL step %d %s" % (step, json.dumps(recs)), flush=True)
        if math.isfinite(score) and score > best + 0.02:
            best, bad_evals = score, 0
            s = snapshot(step, {"val": recs, "best_weights": which})
            if which == "raw":
                s["ema"] = None
            atomic_save(s, os.path.join(a.out, "best.pt"))
        else:
            bad_evals += 1
            if a.plateau and bad_evals >= a.plateau and lr_mult_auto > a.min_lr_mult:
                lr_mult_auto = max(a.min_lr_mult, lr_mult_auto * a.plateau_factor)
                bad_evals = 0
                print(f"PLATEAU lr multiplier -> {lr_mult_auto}", flush=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    step, nonfinite = start_step, 0
    t0 = time.time()
    last_save, t_log, wait = time.time(), time.time(), 0.0
    acc_parts = {}
    n_since = 0
    while True:
        if a.max_steps and step >= a.max_steps:
            break
        if a.hours and time.time() - t0 > a.hours * 3600:
            break
        if os.path.exists(os.path.join(a.out, "STOP")):
            print("STOP file found", flush=True)
            break
        mult = lr_mult_auto
        try:
            with open(os.path.join(a.out, "lr_mult")) as f:
                mult = float(f.read().strip())
        except (OSError, ValueError):
            pass
        if a.coarse_until and not a.overfit and step % 50 == 0 and coarse_share(step) != coarse_now:
            coarse_now = coarse_share(step)
            ds = make_set(in_warm, step)
            loader = make_loader(ds)
            print(f"STAGE coarse VDBO-group target share {coarse_now} from step {step}", flush=True)
        if in_warm and step >= a.warm_class_steps:
            in_warm = False
            ds = make_set(False, step)
            loader = make_loader(ds)
            print(f"STAGE1 all {len(ds.classes)} query classes from step {step}", flush=True)
        if a.lr_half_life > 0:
            mult *= max(a.min_lr_mult, 0.5 ** (step * a.batch * a.accum / a.lr_half_life))
        lr = a.lr * mult * min(1.0, (step + 1) / max(1, a.warmup))
        if rewarm_from is not None:
            lr *= min(1.0, (step - rewarm_from + 1) / max(1, a.rewarmup))
        if alpha_v is not None:
            alpha_v.value = alpha_at(step)
        if cross_v is not None:
            cross_v.value = alpha_at(step, "cross_floor")
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        lval = 0.0
        for _ in range(a.accum):
            tw = time.time()
            b = next(loader)
            wait += time.time() - tw
            mix = b["mix"].to(dev, non_blocking=True)
            tgt = b["target"].to(dev, non_blocking=True)
            q = b["q"].to(dev, non_blocking=True)
            present = b["present"].to(dev)
            out = model(mix, q)
            loss, parts = compute_loss(a, out, tgt, present, step)
            (loss / a.accum).backward()
            lval += float(loss.detach()) / a.accum
            with torch.no_grad():
                m = present.bool()
                if m.any():
                    est = out["audio"][m]
                    parts["snr"] = 10 * torch.log10((tgt[m].pow(2).sum((1, 2)) + 1e-8) /
                                                    ((est - tgt[m]).pow(2).sum((1, 2)) + 1e-8))
                    parts["level_db"] = 10 * torch.log10((est.pow(2).mean((1, 2)) + 1e-12) /
                                                         (tgt[m].pow(2).mean((1, 2)) + 1e-12))
                for k, v in parts.items():
                    acc_parts.setdefault(k, []).append(v.float().reshape(-1).cpu())
        gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], a.clip)
        if not (math.isfinite(lval) and torch.isfinite(gn)):
            nonfinite += 1
            print(f"NONFINITE step {step} loss {lval} gn {float(gn)} (consecutive {nonfinite})", flush=True)
            opt.zero_grad(set_to_none=True)
            if nonfinite >= 20:
                print("FATAL 20 consecutive non-finite steps", flush=True)
                sys.exit(3)
            continue
        nonfinite = 0
        opt.step()
        step += 1
        n_since += 1
        acc_parts.setdefault("loss", []).append(torch.tensor([lval]))
        acc_parts.setdefault("grad_norm", []).append(gn.reshape(1).cpu())
        if ema is not None:
            d = min(a.ema, (step + 1) / (step + 10))
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(p, 1 - d)
        if step % a.log_every == 0 or step == start_step + 1:
            dt = (time.time() - t_log) / max(n_since, 1)
            rec = {"type": "train", "step": step, "hours": (time.time() - t0) / 3600, "lr": lr,
                   "alpha": alpha_at(step),
                   "alpha_cross": cross_v.value if cross_v is not None else alpha_at(step),
                   "sec_per_step": dt, "data_wait_frac": wait / max(time.time() - t_log, 1e-9),
                   "samples": (step) * a.batch * a.accum}
            for k, v in acc_parts.items():
                x = torch.cat(v)
                rec[k] = float(x.median() if k in ("snr", "grad_norm", "level_db") else x.mean())
                if k == "grad_norm":
                    rec["grad_norm_p95"] = float(x.quantile(0.95))
            if dev.type == "cuda":
                rec["gib_alloc"] = torch.cuda.max_memory_allocated() / 2 ** 30
                rec["gib_reserved"] = torch.cuda.max_memory_reserved() / 2 ** 30
            emit(rec)
            print("TRAIN " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                      for k, v in rec.items() if k != "type"), flush=True)
            acc_parts, n_since, wait, t_log = {}, 0, 0.0, time.time()
        if val_audio is not None and a.val_every and step % a.val_every == 0:
            tv = time.time()
            validate(step)
            atomic_save(snapshot(step), resume_path)
            last_save = time.time()
            t_log += time.time() - tv
        if time.time() - last_save > a.save_minutes * 60:
            atomic_save(snapshot(step), resume_path)
            last_save = time.time()
        if a.keep_every and step % a.keep_every == 0:
            atomic_save({k: v for k, v in snapshot(step).items() if k != "opt"},
                        os.path.join(a.out, f"step_{step:07d}.pt"))
        if shutil.disk_usage(a.out).free < 2 * 2 ** 30:
            print("FATAL less than 2 GiB free", flush=True)
            sys.exit(4)

    if val_audio is not None and a.val_every and step % a.val_every != 0 and step > start_step:
        validate(step)
    atomic_save(snapshot(step), resume_path)
    print(f"DONE step {step} hours {(time.time() - t0) / 3600:.3f} best {best:.3f}", flush=True)


if __name__ == "__main__":
    main()
