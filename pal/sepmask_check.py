"""Synthetic checks of the v3.5 loss terms on known masks, plus direct optimisation of logits from a merged start: does
the loss actually pull a lost target out of the object it was merged into? python -m pal.sepmask_check (CPU, minutes)."""
import numpy as np
import torch

from .sepmask import FS, Sampler, _losses, is_tonal, stft


class Slots:
    k = 6


def crop():
    t = torch.arange(3 * FS) / FS
    rng = np.random.default_rng(0)
    env = lambda f: (0.5 + 0.5 * torch.sin(2 * np.pi * f * t))
    a = 0.3 * torch.sin(2 * np.pi * 110 * t) * env(2)
    b = 0.1 * torch.sin(2 * np.pi * 880 * t) * env(3)  # about -10 dB
    c = 0.05 * torch.sin(2 * np.pi * 5000 * t) * env(5)  # about -16 dB
    y = torch.zeros(1, Slots.k, len(t))
    y[0, 0], y[0, 1], y[0, 2] = a, b, c
    return y.sum(1), y, stft(y.sum(1)).abs(), rng


def run(lg, mag, y, loss, count_w):
    return _losses(Slots, lg, mag, y, ["x"], [3], loss, 0.5, count_w)


def check_sampler():
    """lower_tonal sets a tonal stem inside QUIET_DB and never a drum or bass; v3's defaults leave the mix alone."""
    assert is_tonal("guitar:clean") and is_tonal("Chromatic Percussion") and is_tonal("vocals")
    assert not is_tonal("drums") and not is_tonal("Bass") and not is_tonal("percussion:claps")
    r = np.random.default_rng(0)
    x = (r.standard_normal((3, 2, FS * 7)) * 8000).clip(-32000, 32000).astype(np.int16)
    data = [("moises", ["drums", "bass:bass_guitar", "guitar:clean"], x)]
    s = Sampler(data, 6, 6.0, augment=False, seed=1, quiet_p=1.0)
    for _ in range(50):
        _, y, _, n = s.one()
        e = (y[:n].astype(np.float64) ** 2).sum(1)
        db = 10 * np.log10(e / e.sum())
        assert n == 3 and -22.5 < db[2] < -9.5 and db[0] > -6 and db[1] > -6, db
    off = Sampler(data, 6, 6.0, augment=False, seed=1)
    _, y, _, n = off.one()
    e = (y[:n].astype(np.float64) ** 2).sum(1)
    assert np.ptp(10 * np.log10(e / e.sum())) < 0.5, e
    only = Sampler([("moises", ["drums", "bass:bass_guitar"], x[:2])], 6, 6.0, augment=False, seed=1, quiet_p=1.0)
    _, y, _, n = only.one()
    e = (y[:n].astype(np.float64) ** 2).sum(1)
    assert np.ptp(10 * np.log10(e / e.sum())) < 0.5, e  # nothing tonal: left alone
    print("sampler check passed", flush=True)


def main():
    check_sampler()
    mix, y, mag, _ = crop()
    P = stft(y.flatten(0, 1)).abs().pow(2) + 1e-10
    q = P[None] / P.sum(0, keepdim=True)[None]
    irm = torch.log(q + 1e-6)
    _, s = run(irm, mag, y, "own", 1.0)
    assert s["own"] == 1.0 and s["extra"] == 0 and s["n_err"] == 0, s
    print("ideal masks", s)

    merged = torch.full_like(irm, -12.0)
    merged[:, 3] = 12.0  # one slot takes everything
    _, s = run(merged, mag, y, "own", 1.0)
    assert s["own"] < 0.5 and s["n_err"] == 2, s
    print("merged", s)

    noise = irm.clone()
    scattered = torch.rand(mag[0].shape, generator=torch.Generator().manual_seed(0)) < 0.05
    noise[0, 4][scattered] = 8.0  # an unmatched slot takes scattered bins: about -13 dB of the crop
    _, s = run(noise, mag, y, "own", 1.0)
    assert s["extra"] >= 1, s
    print("noise object", s)

    for loss, cw in (("metric", 0.0), ("metric", 1.0), ("own", 0.0), ("own", 1.0)):
        lg = merged.clone().requires_grad_()
        opt = torch.optim.Adam([lg], lr=0.2)
        for i in range(301):
            l, s = run(lg, mag, y, loss, cw)
            opt.zero_grad(); l.backward()
            g = lg.grad.abs().amax((0, 2, 3))
            opt.step()
            if i == 0:
                g0 = [round(float(v), 6) for v in g]
        print(f"from merged: {loss} count_w {cw}: step-0 max |grad| per slot {g0} -> own {s['own']:.2f} rec {s['rec']:.2f} "
              f"pur {s['pur']:.2f} extra {s['extra']} n_err {s['n_err']}", flush=True)
        assert torch.isfinite(l)
        if loss == "own" and cw:
            assert s["own"] == 1.0 and s["n_err"] == 0, s
    print("check passed")


if __name__ == "__main__":
    main()
