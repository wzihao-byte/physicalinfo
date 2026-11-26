"""Hand-crafted observation-domain features (no learning) for every window -> RUNS/<mod>_simple/features.npz.

CSI (21): per rx antenna, temporal std of demeaned dB amplitude (mean over subcarriers) and the power of
          the demeaned series in 6 bands (0.5-1, 1-2, 2-4, 4-8, 8-16, 16-50 Hz; fs = 100 Hz), log10.
mmWave (11): mean point count, mean |Doppler|, Doppler std, max |Doppler|, fraction |Doppler| > 0.3 m/s,
          mean intensity, mean range, std of x / y / z, mean intensity-weighted |Doppler|.
"""
import numpy as np
import torch

from data import GPUData, window_table
from train import RUNS

BANDS = [(0.5, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 50.01)]


def csi_features(data, T):
    freqs = torch.fft.rfftfreq(200, d=0.01).to("cuda")
    out = []
    for b in range(0, len(T["seq"]), 1024):
        sl = slice(b, b + 1024)
        x = data._csi_raw(T["seq"][sl], T["start"][sl]).float()  # (B,200,342) demeaned dB
        x = x.view(x.shape[0], 200, 3, 114)
        std = x.std(1).mean(-1)  # (B,3)
        P = torch.fft.rfft(x, dim=1).abs() ** 2  # (B,101,3,114)
        bands = [P[:, (freqs >= lo) & (freqs < hi)].mean(1).mean(-1) for lo, hi in BANDS]  # each (B,3)
        f = torch.cat([std] + bands, 1)
        out.append(torch.log10(f + 1e-6).cpu())
    return torch.cat(out).numpy()


def mm_features(data, T):
    out = []
    for b in range(0, len(T["seq"]), 1024):
        sl = slice(b, b + 1024)
        x, m = data.batch(T["seq"][sl], T["start"][sl])  # normalised: doppler/2.4, (snr-16)/5, x-3
        mf = m.float()
        n = mf.sum((1, 2)).clamp(min=1)
        d = x[..., 4] * 2.4
        ad = d.abs()
        snr = x[..., 3] * 5 + 16

        def mmean(v):
            return (v * mf).sum((1, 2)) / n

        def mstd(v):
            mu = mmean(v)
            return torch.sqrt(((v - mu[:, None, None]) ** 2 * mf).sum((1, 2)) / n)

        f = torch.stack([mf.sum(2).mean(1), mmean(ad), mstd(d), (ad * mf).amax((1, 2)), mmean((ad > 0.3).float()),
                         mmean(snr), mmean(x[..., 0] + 3), mstd(x[..., 0]), mstd(x[..., 1]), mstd(x[..., 2]),
                         mmean(ad * snr) / mmean(snr).clamp(min=1e-3)], 1)
        out.append(f.cpu())
    return torch.cat(out).numpy()


if __name__ == "__main__":
    import sys
    T = window_table()
    for mod in sys.argv[1:] or ["csi", "mm"]:
        out = RUNS / f"{mod}_simple"
        out.mkdir(parents=True, exist_ok=True)
        data = GPUData(mod)
        F = csi_features(data, T) if mod == "csi" else mm_features(data, T)
        np.savez(out / "features.npz", h=F.astype(np.float32))
        print(mod, "simple features", F.shape, "nan", int(np.isnan(F).sum()))
        del data
        torch.cuda.empty_cache()
