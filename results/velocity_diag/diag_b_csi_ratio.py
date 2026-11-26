"""Diagnostic B: does MM-Fi CSI *phase* (via antenna ratio) carry signed motion direction?

Per recording: H = 10^(dB/20) e^{j phase}, (2970 packets ~100 Hz, 3 rx, 114 sc).
  ratio R_ab = H_a / H_b cancels the per-packet CFO/SFO common to one NIC (FarSense-style);
  remove the 0.5 s local mean, then pulse-pair rotation  W[t] = angle( sum_sc R'[t+1] conj(R'[t]) )  (signed);
  per 10 Hz frame: mean W (signed) and mean |W| (unsigned).  Amplitude baseline: per-frame std of demeaned dB.
Skeleton: SG5 joints, central-difference velocity, body mean vector v_b (3-D) and speed.
Outputs: lag-scanned within-recording correlations and a split-half fitted projection direction per env
(fit W ~ beta . v_b on odd subjects, evaluate corr(W, beta . v_b) on even subjects).
"""
import json
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import savgol_filter

CACHE = r"D:\datasets\mmfi\readout_cache"
ENVS = ["E01", "E02", "E03", "E04"]
PAIRS = [(0, 1), (0, 2), (1, 2)]
LAGS = list(range(-2, 9))


def zs(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-12 else np.zeros_like(x)


def shift(a, b, lag):
    """pair a[t] with b[t+lag] (lag>0: b later)."""
    if lag >= 0:
        return a[:len(a) - lag], b[lag:]
    return a[-lag:], b[:len(b) + lag]


def lagcorr(a, b, lag):
    a2, b2 = shift(a, b, lag)
    return float(np.mean(zs(a2) * zs(b2)))


def main():
    rec = []
    for e in ENVS:
        amp = np.load(f"{CACHE}\\{e}\\csi_amp.npy", mmap_mode="r")
        ph = np.load(f"{CACHE}\\{e}\\csi_phase.npy", mmap_mode="r")
        gt = np.load(f"{CACHE}\\{e}\\gt.npy", mmap_mode="r")
        for s in range(gt.shape[0]):
            a = np.transpose(np.asarray(amp[s], np.float32), (0, 3, 1, 2)).reshape(2970, 3, 114)
            p = np.transpose(np.asarray(ph[s], np.float32), (0, 3, 1, 2)).reshape(2970, 3, 114)
            H = (10 ** (a / 20)) * np.exp(1j * p)
            sig = {}
            for (i, j) in PAIRS:
                R = H[:, i] / (H[:, j] + 1e-9)
                R = R - (uniform_filter1d(R.real, 51, axis=0, mode="nearest") + 1j * uniform_filter1d(R.imag, 51, axis=0, mode="nearest"))
                R = R / (np.abs(R).mean(0, keepdims=True) + 1e-9)  # equalise subcarriers
                acf = (R[1:] * np.conj(R[:-1])).sum(1)
                w = np.angle(acf)
                w = np.concatenate([w, w[-1:]])
                sig[f"W{i}{j}"] = w.reshape(297, 10).mean(1)
                sig[f"absW{i}{j}"] = np.abs(w).reshape(297, 10).mean(1)
            ad = a - a.reshape(297, 10, 3, 114).mean(1).repeat(10, 0)
            sig["amp_std"] = ad.reshape(297, 10, -1).std(1).mean(1)
            g = savgol_filter(np.asarray(gt[s], np.float64), 5, 2, axis=0)
            v = np.gradient(g, axis=0) * 10.0
            vb = v.mean(1)
            spd = np.linalg.norm(v, axis=-1).mean(1)
            rec.append({"env": e, "subj": s // 27, "label": s % 27, "sig": sig, "vb": vb, "spd": spd})
    out = {}
    # unsigned: |W| and amp_std vs speed
    for k in ["absW01", "absW02", "absW12", "amp_std"]:
        M = np.array([[lagcorr(r["spd"], r["sig"][k], L) for L in LAGS] for r in rec]).mean(0)
        out[f"{k}~speed"] = {"by_lag": dict(zip(map(str, LAGS), np.round(M, 3).tolist())), "peak_lag": LAGS[int(np.argmax(M))], "peak": round(float(M.max()), 3)}
    # signed: per-axis correlations, and split-half fitted projection per env
    for k in ["W01", "W02", "W12"]:
        for ax, name in enumerate("xyz"):
            M = np.array([[lagcorr(r["vb"][:, ax], r["sig"][k], L) for L in LAGS] for r in rec]).mean(0)
            li = int(np.argmax(np.abs(M)))
            out[f"{k}~v{name}"] = {"peak_lag": LAGS[li], "peak": round(float(M[li]), 3)}
        best = {}
        for L in [2, 3, 4, 5]:
            per_env = {}
            for e in ENVS:
                R_ = [r for r in rec if r["env"] == e]
                fit = [r for r in R_ if r["subj"] % 2 == 1]
                ev = [r for r in R_ if r["subj"] % 2 == 0]
                X, Y = [], []
                for r in fit:
                    vb, w = shift(r["vb"], r["sig"][k], L)
                    X.append(vb - vb.mean(0)); Y.append(w - w.mean())
                beta, *_ = np.linalg.lstsq(np.concatenate(X), np.concatenate(Y), rcond=None)
                cs = []
                for r in ev:
                    vb, w = shift(r["vb"], r["sig"][k], L)
                    cs.append(np.mean(zs(vb @ beta) * zs(w)))
                cs = np.array(cs)
                per_env[e] = {"dir": np.round(beta / (np.linalg.norm(beta) + 1e-12), 2).tolist(),
                              "heldout_corr": round(float(cs.mean()), 3), "frac_pos": round(float((cs > 0).mean()), 3)}
            best[str(L)] = per_env
        out[f"{k}_projection_fit"] = best
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
