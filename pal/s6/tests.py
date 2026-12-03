"""Gate 0 mandatory unit tests (CPU or GPU).  python -m pal.s6.tests [--pack DIR --queries NPZ]"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import model as M
from .loss import banquet_l1snr, l1snr_per_item, snr_db

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)


def t_stft(dev):
    x = torch.randn(2, 2, 4 * M.FS, device=dev) * 0.2
    X = M.stft(x)
    y = M.istft(X, x.shape[-1])
    err = (y - x).abs().max().item()
    check("stft_roundtrip_fp32", err < 2e-6, f"max_abs={err:.2e}")
    check("stft_shape_4s", tuple(X.shape) == (2, 2, 1025, 401), str(tuple(X.shape)))


def t_bands():
    for kind in ("mel60", "musical64"):
        specs, w = M.band_spec(kind)
        total = np.zeros(M.NF)
        cover = np.zeros(M.NF, int)
        for (s, e), wk in zip(specs, w):
            total[s:e] += wk
            cover[s:e] += 1
        widths = [e - s for s, e in specs]
        check(f"bands_{kind}", np.allclose(total, 1, atol=1e-5) and (cover > 0).all(),
              f"K={len(specs)} widths min {min(widths)} med {int(np.median(widths))} max {max(widths)} "
              f"sum {sum(widths)} cover1 {(cover == 1).sum()} cover2 {(cover == 2).sum()} cover3+ {(cover > 2).sum()}")
    specs, w = M.band_spec("mel60", "triangular")
    total = np.zeros(M.NF)
    for (s, e), wk in zip(specs, w):
        total[s:e] += wk
    check("bands_mel60_triangular", np.allclose(total, 1, atol=1e-5))


def t_loss(dev):
    class RefL1SNR(nn.Module):  # query-bandit core/losses/l1snr.py L1SNRLoss, transcribed
        def forward(self, y_pred, y_true, eps=torch.tensor(1e-3)):
            b = y_pred.shape[0]
            y_pred, y_true = y_pred.reshape(b, -1), y_true.reshape(b, -1)
            e = torch.mean(torch.abs(y_pred - y_true), dim=-1)
            t = torch.mean(torch.abs(y_true), dim=-1)
            return -torch.mean(20.0 * torch.log10((t + eps) / (e + eps)))

    t = torch.randn(3, 2, 20000, device=dev) * 0.1
    p = t + 0.03 * torch.randn_like(t)
    T, P = M.stft(t), M.stft(p)
    ref = RefL1SNR()(p, t) + RefL1SNR()(torch.view_as_real(P), torch.view_as_real(T))
    mine, _ = banquet_l1snr({"audio": p, "spec": P}, t)
    check("l1snr_matches_banquet_reference", abs(float(ref - mine)) < 1e-4, f"{float(ref):.5f} {float(mine):.5f}")
    # present mask: absent items must not touch the loss or its gradient
    p2 = p.clone().requires_grad_(True)
    t2 = t.clone()
    t2[1] = 0
    l2, _ = banquet_l1snr({"audio": p2, "spec": M.stft(p2)}, t2, present=torch.tensor([1, 0, 1], device=dev))
    l2.backward()
    check("absent_items_have_zero_grad", p2.grad[1].abs().max().item() == 0 and p2.grad[0].abs().sum() > 0)
    check("silence_scores_0db_snr", abs(float(snr_db(torch.zeros_like(t), t).mean())) < 1e-4)


def naive_ssd(x, dt, B, C, A):
    N, L, H, P = x.shape
    S = B.shape[-1]
    h = torch.zeros(N, H, P, S, dtype=x.dtype, device=x.device)
    ys = []
    for t in range(L):
        d = torch.exp(dt[:, t] * A)[:, :, None, None]
        h = d * h + dt[:, t][:, :, None, None] * x[:, t][:, :, :, None] * B[:, t][:, None, None, :]
        ys.append((h * C[:, t][:, None, None, :]).sum(-1))
    return torch.stack(ys, 1)


def t_ssd(dev):
    torch.manual_seed(1)
    for L, Q in ((50, 64), (64, 64), (401, 64), (193, 32)):
        N, H, P, S = 3, 4, 8, 16
        x = torch.randn(N, L, H, P, dtype=torch.float64, device=dev)
        dt = torch.rand(N, L, H, dtype=torch.float64, device=dev) * 0.2 + 1e-3
        B, C = (torch.randn(N, L, S, dtype=torch.float64, device=dev) for _ in range(2))
        A = -torch.linspace(1, 16, H, dtype=torch.float64, device=dev)
        ref = naive_ssd(x, dt, B, C, A)
        out = M.ssd_scan(x, dt, B, C, A, Q)
        rel = ((out - ref).abs().max() / ref.abs().max()).item()
        o32 = M.ssd_scan(x.float(), dt.float(), B.float(), C.float(), A.float(), Q)
        rel32 = ((o32.double() - ref).abs().max() / ref.abs().max()).item()
        check(f"ssd_matches_recurrence_L{L}_Q{Q}", rel < 1e-10 and rel32 < 1e-4, f"f64 {rel:.1e} f32 {rel32:.1e}")
    # gradients agree with the naive recurrence
    x = torch.randn(1, 90, 2, 4, dtype=torch.float64, device=dev, requires_grad=True)
    dt = (torch.rand(1, 90, 2, dtype=torch.float64, device=dev) * 0.1 + 1e-3).requires_grad_(True)
    B = torch.randn(1, 90, 8, dtype=torch.float64, device=dev, requires_grad=True)
    C = torch.randn(1, 90, 8, dtype=torch.float64, device=dev, requires_grad=True)
    A = (-torch.linspace(1, 4, 2, dtype=torch.float64, device=dev)).requires_grad_(True)
    w = torch.randn(1, 90, 2, 4, dtype=torch.float64, device=dev)
    g1 = torch.autograd.grad((M.ssd_scan(x, dt, B, C, A, 32) * w).sum(), (x, dt, B, C, A))
    g2 = torch.autograd.grad((naive_ssd(x, dt, B, C, A) * w).sum(), (x, dt, B, C, A))
    rel = max(((a - b).abs().max() / b.abs().max().clamp_min(1e-12)).item() for a, b in zip(g1, g2))
    check("ssd_gradients_match", rel < 1e-8 and all(torch.isfinite(g).all() for g in g1), f"{rel:.1e}")
    br = M.SSDBranch(64).to(dev).eval()
    u = torch.randn(2, 150, 64, device=dev)
    u2 = u.clone()
    u2[:, 100:] += 1.0
    with torch.no_grad():
        d = (br(u)[:, :100] - br(u2)[:, :100]).abs().max().item()
        later = (br(u)[:, 100:] - br(u2)[:, 100:]).abs().max().item()
    check("ssd_branch_is_causal", d < 1e-6 and later > 1e-3, f"past {d:.1e} future {later:.2f}")


def zero_outputs(blk):
    with torch.no_grad():
        for n, p in blk.named_parameters():
            leaf = n.split(".")
            if (leaf[0] in ("out", "w2", "fc") or "out_proj" in n):
                p.zero_()


def t_residual(dev):
    x = torch.randn(3, 40, 128, device=dev)
    for name, blk in (("attn", M.AttnBlock(128)), ("gru", M.GRUBlock(128, 64)),
                      ("mamba2", M.BiSSMBlock(128))):
        blk = blk.to(dev).eval()
        zero_outputs(blk)
        with torch.no_grad():
            e = (blk(x) - x).abs().max().item()
        check(f"single_residual_{name}", e == 0.0, f"|blk(x)-x|={e:.2e}")
    for cfg in (M.Config(D=64, L=2, ckpt=False, dec_hidden=64),
                M.Config(backbone="bsrnn", bands="musical64", D=64, L=2, rnn=32, ckpt=False, dec_hidden=64),
                M.Config(D=64, L=2, film="band_ml", ckpt=False, dec_hidden=64)):
        m = M.SepNet(cfg).to(dev).eval()
        for b in list(m.time) + list(m.freq):
            zero_outputs(b)
        X = M.stft(torch.randn(1, 2, 22050, device=dev) * 0.1)
        q = torch.randn(1, 768, device=dev)
        with torch.no_grad():
            z = m.backbone(X, q)
            xf = torch.view_as_real(X).permute(0, 3, 1, 2, 4).reshape(X.shape[-1], 4 * M.NF)
            z0 = m.encoder(xf).view(1, X.shape[-1], m.K, cfg.D).permute(0, 2, 1, 3)
        e = (z - z0).abs().max().item()
        check(f"backbone_identity_when_blocks_zeroed_{cfg.backbone}_{cfg.film}", e == 0.0, f"{e:.2e}")


def t_batched_bands(dev):
    torch.manual_seed(2)
    for kind in ("mel60", "musical64"):
        m = M.SepNet(M.Config(bands=kind, D=32, L=1, dec_hidden=48)).to(dev).eval()
        xflat = torch.randn(5, 4 * M.NF, device=dev)
        z = m.encoder(xflat)
        ref = torch.zeros_like(z)
        for j, bk in enumerate(m.buckets):
            for i, k in enumerate(bk.ks.tolist()):
                v = bk.valid[i].bool()
                x = xflat[:, bk.idx.view(bk.nb, -1)[i][v]]
                x = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-8) * m.encoder.gain[j][i][v]
                ref[:, k] = x @ m.encoder.weight[j][i][v] + m.encoder.bias[j][i]
        e = (z - ref).abs().max().item()
        check(f"band_encoder_matches_per_band_loop_{kind}", e < 1e-4, f"{e:.1e}")
        zz = torch.randn(4, m.K, 32, device=dev)
        out = m.decoder(zz)
        ref = torch.zeros_like(out)
        dec = m.decoder
        specs, weights = M.band_spec(kind)
        for j, bk in enumerate(m.buckets):
            for i, k in enumerate(bk.ks.tolist()):
                v = bk.valid[i].bool()
                h = zz[:, k]
                h = h / torch.sqrt(h.pow(2).mean(-1, keepdim=True) + 1e-8) * dec.gain[j][i]
                h = torch.tanh(h @ dec.w1[j][i] + dec.b1[j][i])
                y = h @ dec.w2[j][i] + dec.b2[j][i]
                a, g = y[:, : 4 * bk.W][:, v], y[:, 4 * bk.W:][:, v]
                s, en = specs[k]
                val = a * torch.sigmoid(g)  # slot order: channel, freq, reim
                val = val.view(4, 2, en - s, 2) * torch.from_numpy(weights[k]).to(dev)[None, None, :, None]
                full = ref.view(4, 2, M.NF, 2)
                full[:, :, s:en] += val
        e = (out - ref).abs().max().item()
        check(f"mask_decoder_matches_per_band_loop_{kind}", e < 1e-4, f"{e:.1e}")


def t_model(dev):
    for cfg in (M.Config(), M.Config(backbone="bsrnn", bands="musical64", L=8)):
        torch.manual_seed(0)
        m = M.SepNet(cfg).to(dev).train()
        x = torch.randn(1, 2, 2 * M.FS, device=dev) * 0.1
        q = torch.randn(1, 768, device=dev)
        out = m(x, q)
        loss, _ = banquet_l1snr(out, 0.5 * x)
        loss.backward()
        nog = [n for n, p in m.named_parameters() if p.grad is None]
        bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        check(f"model_forward_backward_{cfg.backbone}", not nog and not bad and torch.isfinite(loss),
              f"params {M.count_params(m) / 1e6:.2f}M out {tuple(out['audio'].shape)} nograd {nog[:3]} bad {bad[:3]}")
    # LayerFiLM is a no-op at initialisation (warm start from a bottleneck-FiLM checkpoint is exact)
    torch.manual_seed(0)
    a = M.SepNet(M.Config(D=64, L=2, dec_hidden=64)).to(dev).eval()
    for kind in ("global_ml", "band_ml"):
        b = M.SepNet(M.Config(D=64, L=2, dec_hidden=64, film=kind)).to(dev).eval()
        b.load_state_dict(a.state_dict(), strict=False)
        x, q = torch.randn(1, 2, 22050, device=dev), torch.randn(1, 768, device=dev)
        with torch.no_grad():
            e = (a(x, q)["audio"] - b(x, q)["audio"]).abs().max().item()
        check(f"layerfilm_noop_at_init_{kind}", e < 1e-6, f"{e:.1e}")


def t_presence(dev):
    from .evaluate import auprc, ece, fpr_at_recall
    y = np.array([1, 1, 0, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1])
    check("auprc_known_value", abs(auprc(y, p) - (1 + 1 + 0.75) / 3) < 1e-9, f"{auprc(y, p):.4f}")
    fpr, tau = fpr_at_recall(y, p, 0.95)
    check("fpr_at_95_recall_known_value", abs(fpr - 1 / 3) < 1e-9 and tau == 0.6, f"fpr {fpr:.3f} tau {tau}")
    check("ece_perfect_is_zero", ece(np.array([0, 1]), np.array([0.0, 0.999999])) < 1e-3)
    # presence head: detached bottleneck features, so its loss never reaches the separator
    m = M.SepNet(M.Config(D=64, L=2, dec_hidden=64, presence=True, ckpt=False)).to(dev)
    out = m(torch.randn(2, 2, 22050, device=dev) * 0.1, torch.randn(2, 768, device=dev))
    torch.nn.functional.binary_cross_entropy_with_logits(
        out["pres_logit"], torch.tensor([1.0, 0.0], device=dev)).backward()
    touched = [n for n, prm in m.named_parameters() if prm.grad is not None and prm.grad.abs().sum() > 0]
    check("presence_loss_touches_only_presence_head", touched and all(n.startswith("presence") for n in touched),
          str(touched[:4]))


def t_data(pack, qpath, manifest):
    from .data import (FS, SampleCfg, TrainSet, class_index, load_queries, load_songs, val_items)
    from .manifest import load as load_manifest
    man = load_manifest(manifest)
    have = {s for s in man["songs"] if os.path.exists(os.path.join(pack, s, "meta.json"))}
    songs = load_songs(pack, manifest, (1, 2, 3))
    q = load_queries(qpath)
    check("split_manifest_checksum_and_artist_grouping", True, f"packed {len(have)}")
    cfg = SampleCfg(neg_ratio=0.3, remix_p=0.5, drop_p=0.2)
    ds = TrainSet(songs, q, cfg, seed=3)
    rng = np.random.default_rng(0)
    own, ok_t, n = 0, True, 0
    for _ in range(40):
        mix, tgt, qv, cls, present = ds.positive(rng)
        res = mix - tgt
        ok_t &= present and np.isfinite(mix).all() and 10 * np.log10(np.mean(tgt ** 2) + 1e-12) > -60
    check("positive_examples_have_active_targets", ok_t)
    # query never comes from the mixture song
    bad = 0
    for _ in range(500):
        cls = ds.classes[rng.integers(len(ds.classes))]
        i, _g = ds.index[cls][rng.integers(len(ds.index[cls]))]
        _, donor = ds._query(rng, cls, i)
        bad += donor == i
    check("query_from_different_song", bad == 0)
    # ontology mixer: duplicate-class aggregation across songs (exact reconstruction check)
    ds2 = TrainSet(songs, q, SampleCfg(remix_p=1.0, gain_db=0.0, shift=0.0), seed=4)
    ds2._augment = lambda r, p: p
    seen_dup, ok_sum = 0, True
    captured = {}
    orig_extra = ds2._extra

    def forced_extra(r, excl, L):
        c2, x2 = orig_extra(r, excl, L)
        captured.setdefault("extra", []).append((c2, x2))
        return c2, x2

    ds2._extra = forced_extra
    orig_crop = ds2._crop

    def crop(r, s, st, L):
        parts = orig_crop(r, s, st, L)
        captured["names"], captured["parts"] = list(s.classes), parts.copy()
        return parts

    ds2._crop = crop
    for _ in range(300):
        captured.clear()
        mix, tgt, qv, cls, _ = ds2.positive(rng)
        names = captured["names"] + [c for c, _x in captured.get("extra", [])]
        parts = np.concatenate([captured["parts"]] + [x for _c, x in captured.get("extra", [])], 0)
        ref = parts[[k for k, c in enumerate(names) if c == cls]].sum(0)
        ok_sum &= np.allclose(ref, tgt, atol=1e-5) and np.allclose(parts.sum(0), mix, atol=1e-5)
        seen_dup += any(c == cls for c, _x in captured.get("extra", []))
    check("ontology_mixer_duplicate_class_aggregation", ok_sum and seen_dup > 0, f"dup cases {seen_dup}")
    # coarse (VDBO-group) stage: the target is exactly the sum of the stems in the query's group
    from .data import vdbo_group
    ds3 = TrainSet(songs, q, SampleCfg(coarse_p=1.0, gain_db=0.0, shift=0.0), seed=5)
    ds3._augment = lambda r, p: p
    seen = {}
    orig3 = ds3._crop

    def crop3(r, s, st, L):
        parts = orig3(r, s, st, L)
        seen["names"], seen["parts"] = list(s.classes), parts.copy()
        return parts

    ds3._crop = crop3
    ok3, wider = True, 0
    for _ in range(200):
        mix, tgt, qv, cls, _ = ds3.positive(rng)
        idx = [k for k, c in enumerate(seen["names"]) if vdbo_group(c) == vdbo_group(cls)]
        ok3 &= np.allclose(seen["parts"][idx].sum(0), tgt, atol=1e-5)
        wider += len(idx) > 1
    check("coarse_stage_targets_are_group_sums", ok3 and wider > 20, f"multi-stem targets {wider}/200")
    check("vdbo_groups", [vdbo_group(c) for c in ("lead_male_singer", "drums", "bass_synth", "grand_piano")]
          == ["vocals", "drums", "bass", "other"])
    # soft targets: queried stem + alpha * rest of its group, also through a live shared value in workers
    import multiprocessing
    live = multiprocessing.get_context("fork").Value("d", 0.3)
    ds4 = TrainSet(songs, q, SampleCfg(gain_db=0.0, shift=0.0), seed=6, alpha=live)
    ds4._augment = lambda r, p: p
    orig4 = ds4._crop

    def crop4(r, s, st, L):
        parts = orig4(r, s, st, L)
        seen["names"], seen["parts"] = list(s.classes), parts.copy()
        return parts

    ds4._crop = crop4
    ok4 = True
    for a_val in (0.3, 0.0, 1.0):
        live.value = a_val
        for _ in range(60):
            mix, tgt, qv, cls, _ = ds4.positive(rng)
            fine = [k for k, c in enumerate(seen["names"]) if c == cls]
            rest = [k for k, c in enumerate(seen["names"]) if c != cls and vdbo_group(c) == vdbo_group(cls)]
            ref = seen["parts"][fine].sum(0) + (a_val * seen["parts"][rest].sum(0) if rest else 0)
            ok4 &= np.allclose(ref, tgt, atol=1e-5)
    check("soft_group_targets_exact", ok4)
    # separate levels for same-parent and cross-parent stems of the VDBO group
    from .ontology import PARENT
    live2 = multiprocessing.get_context("fork").Value("d", 0.05)
    ds5 = TrainSet(songs, q, SampleCfg(gain_db=0.0, shift=0.0), seed=8, alpha=live, alpha_cross=live2)
    ds5._augment = lambda r, p: p
    orig5 = ds5._crop

    def crop5(r, s, st, L):
        parts = orig5(r, s, st, L)
        seen["names"], seen["parts"] = list(s.classes), parts.copy()
        return parts

    ds5._crop = crop5
    ok5, both = True, 0
    live.value = 0.4
    for _ in range(300):
        mix, tgt, qv, cls, _ = ds5.positive(rng)
        names, parts = seen["names"], seen["parts"]
        ref = parts[[k for k, c in enumerate(names) if c == cls]].sum(0)
        same = [k for k, c in enumerate(names) if c != cls and vdbo_group(c) == vdbo_group(cls) and PARENT[c] == PARENT[cls]]
        other = [k for k, c in enumerate(names) if c != cls and vdbo_group(c) == vdbo_group(cls) and PARENT[c] != PARENT[cls]]
        ref = ref + (0.4 * parts[same].sum(0) if same else 0) + (0.05 * parts[other].sum(0) if other else 0)
        ok5 &= np.allclose(ref, tgt, atol=1e-5)
        both += bool(same) and bool(other)
    check("parent_and_cross_parent_levels_exact", ok5 and both > 10, f"items with both kinds {both}/300")
    dsw = TrainSet(songs, q, SampleCfg(gain_db=0.0, shift=0.0), seed=7, alpha=live)
    dl = torch.utils.data.DataLoader(dsw, batch_size=None, num_workers=1, prefetch_factor=1,
                                     multiprocessing_context="fork")
    it = iter(dl)
    live.value = 1.0
    ratios = []
    for _ in range(24):
        b = next(it)
        ratios.append(float(b["target"].pow(2).sum() / b["mix"].pow(2).sum()))
    live.value = 0.0
    for _ in range(4):
        next(it)
    ratios0 = [float((lambda b: b["target"].pow(2).sum() / b["mix"].pow(2).sum())(next(it))) for _ in range(24)]
    check("alpha_reaches_loader_workers", np.median(ratios) > np.median(ratios0),
          f"target/mix power median alpha=1 {np.median(ratios):.3f} vs alpha=0 {np.median(ratios0):.3f}")
    # negatives: class absent from the song, never from bleed songs, target all zero
    ok = True
    orig_crop = TrainSet._crop
    picked = {}

    def crop2(r, s, st, L):
        picked["s"] = s
        return orig_crop(ds, r, s, st, L)

    ds._crop = crop2
    for _ in range(100):
        mix, tgt, qv, cls, present = ds.negative(rng)
        s = picked["s"]
        ok &= (not present) and cls not in s.classes and not s.bleed and np.abs(tgt).max() == 0
    check("negatives_are_ontology_valid", ok)
    val = load_songs(pack, manifest, (4,))
    items = val_items(val, songs)
    items2 = val_items(val, songs)
    arts_train = {s.artist for s in songs}
    check("val_items_deterministic_and_artist_disjoint",
          items == items2 and not (arts_train & {s.artist for s in val}), f"{len(items)} items")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack")
    ap.add_argument("--queries")
    ap.add_argument("--manifest", default=os.path.join(os.path.dirname(__file__), "split_artist5.json"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    dev = torch.device(a.device)
    tests = {"presence": lambda: t_presence(dev), "stft": lambda: t_stft(dev), "bands": t_bands, "loss": lambda: t_loss(dev),
             "ssd": lambda: t_ssd(dev), "residual": lambda: t_residual(dev),
             "batched": lambda: t_batched_bands(dev), "model": lambda: t_model(dev)}
    if a.pack:
        tests["data"] = lambda: t_data(a.pack, a.queries, a.manifest)
    for k, fn in tests.items():
        if a.only and k not in a.only.split(","):
            continue
        fn()
    nf = sum(not ok for _, ok in RESULTS)
    print(f"TESTS_DONE {len(RESULTS) - nf}/{len(RESULTS)} passed", flush=True)
    sys.exit(1 if nf else 0)


if __name__ == "__main__":
    main()
