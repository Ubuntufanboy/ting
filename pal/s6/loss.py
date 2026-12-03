"""Losses and metrics. `banquet_l1snr` is query-bandit's L1SNRLoss on audio + view_as_real(spec)
(core/losses/l1snr.py, config both_l1snr.yml): -20 log10((mean|t| + eps) / (mean|p - t| + eps)),
flattened per batch item, averaged over the batch, eps = 1e-3.

It is only defined here for *present* targets. For a silent target the ratio becomes
-20 log10(eps / (mean|p| + eps)), whose gradient near silence is about eps^-1 and swamps the
present-target gradient; Banquet's main recipe never trains it on silent targets.
"""
from __future__ import annotations

import torch

from .model import stft


def l1snr_per_item(pred, true, eps=1e-3):
    b = pred.shape[0]
    p, t = pred.reshape(b, -1), true.reshape(b, -1)
    err = (p - t).abs().mean(-1)
    ref = t.abs().mean(-1)
    return -20.0 * torch.log10((ref + eps) / (err + eps))


def banquet_l1snr(out, target_audio, target_spec=None, present=None):
    """-> (scalar, parts). `present` bool [B]: only those items enter the reconstruction loss."""
    if target_spec is None:
        target_spec = stft(target_audio)
    a = l1snr_per_item(out["audio"], target_audio)
    s = l1snr_per_item(torch.view_as_real(out["spec"]), torch.view_as_real(target_spec))
    per = a + s
    if present is None:
        loss = per.mean()
    else:
        w = present.float()
        loss = (per * w).sum() / w.sum().clamp_min(1.0)
    return loss, {"l1snr_audio": a.detach(), "l1snr_spec": s.detach()}


def neg_snr_per_item(pred, true, eps=1e-6):
    """L2 counterpart of L1SNR: -10 log10((mean t^2 + eps) / (mean (p - t)^2 + eps)), eps = (1e-3)^2.
    Under query ambiguity its optimum is the conditional mean (not silence, unlike L1's median)."""
    b = pred.shape[0]
    p, t = pred.reshape(b, -1), true.reshape(b, -1)
    return -10.0 * torch.log10((t.pow(2).mean(-1) + eps) / ((p - t).pow(2).mean(-1) + eps))


def decibel_match_per_item(pred, true, eps=1e-3):
    """query-bandit DecibelMatchLoss, per item."""
    b = pred.shape[0]
    p, t = pred.reshape(b, -1), true.reshape(b, -1)
    db_t = 10.0 * torch.log10(eps + t.abs().pow(2).mean(-1))
    db_p = 10.0 * torch.log10(eps + p.abs().pow(2).mean(-1))
    return (db_p - db_t).abs()


def banquet_dbm(out, target_audio, target_spec, eps=1e-3):
    """query-bandit's L1SNRDecibelMatchLoss adds the decibel term with weight 1 (its `db_weight`
    argument is never used in forward), on audio and on view_as_real(spec)."""
    return (decibel_match_per_item(out["audio"], target_audio, eps)
            + decibel_match_per_item(torch.view_as_real(out["spec"]), torch.view_as_real(target_spec), eps))


# ----------------------------------------------------------------- Phase 3: multi-resolution STFT
MR_FFTS = (512, 1024, 2048, 4096)


def mr_stft(pred, true, alpha_cplx=1.0, alpha_mag=1.0, delta=1e-2):
    """Spec 7.1: mean over resolutions of mean(|Re d| + |Im d|) + log-magnitude L1."""
    b = pred.shape[0]
    p, t = pred.reshape(-1, pred.shape[-1]), true.reshape(-1, true.shape[-1])
    total = 0.0
    for n in MR_FFTS:
        w = torch.hann_window(n, device=p.device)
        norm = w.pow(2).sum().sqrt()
        P = torch.stft(p, n, n // 4, window=w, return_complex=True) / norm
        T = torch.stft(t, n, n // 4, window=w, return_complex=True) / norm
        d = P - T
        cplx = (d.real.abs() + d.imag.abs()).reshape(b, -1).mean(-1)
        mag = (torch.log(P.abs() + delta) - torch.log(T.abs() + delta)).abs().reshape(b, -1).mean(-1)
        total = total + alpha_cplx * cplx + alpha_mag * mag
    return total / len(MR_FFTS)


# ----------------------------------------------------------------- metrics (not losses)
def snr_db(pred, true, eps=1e-8):
    """Multichannel SNR per item over [B, C, n]. A silent estimate scores 0 dB."""
    b = pred.shape[0]
    p, t = pred.reshape(b, -1).double(), true.reshape(b, -1).double()
    return 10.0 * torch.log10((t.pow(2).sum(-1) + eps) / ((p - t).pow(2).sum(-1) + eps))


def sisdr_db(pred, true, eps=1e-8):
    b = pred.shape[0]
    p, t = pred.reshape(b, -1).double(), true.reshape(b, -1).double()
    a = (p * t).sum(-1, keepdim=True) / (t.pow(2).sum(-1, keepdim=True) + eps)
    s = a * t
    return 10.0 * torch.log10((s.pow(2).sum(-1) + eps) / ((p - s).pow(2).sum(-1) + eps))
