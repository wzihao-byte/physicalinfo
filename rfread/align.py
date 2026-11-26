"""Time-alignment audit + one paired-event figure.

1. Lag scan: across all 1080 recordings, correlate the per-frame active-wrist speed (skeleton) with
   per-frame RF activity proxies at lags -8..+8 frames (positive lag = RF later than skeleton):
     CSI   : std over the 10 packets of each frame, mean over 342 channels (dB)
     mmWave: mean |Doppler| of the frame's points
   Correlations are computed on within-recording z-scores, so class and subject levels do not enter.
2. Figure for one recording: CSI (antenna 1, all subcarriers), mmWave Doppler scatter, wrist speed,
   annotated repetition boundaries.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CACHE, ENVS
from targets import ACTIONS, SUBJECTS, load_segments, wrist_speed

RES = Path(__file__).resolve().parent.parent / "results"
LAGS = np.arange(-8, 9)


def z(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def lagcorr(a, b):
    """corr(a[t], b[t+lag]) pooled."""
    out = []
    for L in LAGS:
        if L >= 0:
            aa, bb = a[:, :a.shape[1] - L], b[:, L:]
        else:
            aa, bb = a[:, -L:], b[:, :b.shape[1] + L]
        out.append(float(np.mean(aa * bb)))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    gt = np.concatenate([np.load(CACHE / e / "gt.npy") for e in ENVS])
    amp = np.concatenate([np.load(CACHE / e / "csi_amp.npy", mmap_mode="r") for e in ENVS])
    pts = np.concatenate([np.load(CACHE / e / "mm_pts.npy", mmap_mode="r") for e in ENVS])
    cnt = np.concatenate([np.load(CACHE / e / "mm_cnt.npy") for e in ENVS])
    rep = json.loads((RES / "targets_report.json").read_text())
    active = rep["active_wrists"]
    n = len(gt)
    spd = np.zeros((n, 296))
    csi = np.zeros((n, 296))
    dop = np.zeros((n, 296))
    for i in range(n):
        a = ACTIONS[i % 27]
        v = wrist_speed(gt[i], "sg5")
        spd[i] = v[:, np.array(active[a])].mean(1)
        c = amp[i].astype(np.float32).std(-1).mean((1, 2))  # (297,)
        csi[i] = 0.5 * (c[:-1] + c[1:])
        k = np.minimum(cnt[i], pts.shape[2])
        m = np.arange(pts.shape[2])[None] < k[:, None]
        d = np.abs(pts[i][..., 4]) * m
        dd = d.sum(1) / np.maximum(m.sum(1), 1)
        dop[i] = 0.5 * (dd[:-1] + dd[1:])
    Zs = np.stack([z(r) for r in spd])
    out = {"lags_frames": LAGS.tolist(),
           "corr_speed_vs_csi_std": lagcorr(Zs, np.stack([z(r) for r in csi])),
           "corr_speed_vs_mm_absdoppler": lagcorr(Zs, np.stack([z(r) for r in dop]))}
    for k in ["corr_speed_vs_csi_std", "corr_speed_vs_mm_absdoppler"]:
        out[k.replace("corr", "peak_lag")] = int(LAGS[int(np.argmax(out[k]))])
    # per environment, and on fold-4 training subjects only (what a lag correction may be estimated from)
    subj = np.arange(n) // 27 + 1
    Zc = np.stack([z(r) for r in csi])
    Zd = np.stack([z(r) for r in dop])
    groups = {f"E0{e}": (subj - 1) // 10 + 1 == e for e in range(1, 5)}
    groups["fold4_train"] = (subj - 1) % 5 != 4
    out["by_group"] = {}
    for g, msk in groups.items():
        cc, cd = lagcorr(Zs[msk], Zc[msk]), lagcorr(Zs[msk], Zd[msk])
        out["by_group"][g] = {"csi_peak_lag": int(LAGS[int(np.argmax(cc))]), "csi_peak_corr": float(max(cc)),
                              "mm_peak_lag": int(LAGS[int(np.argmax(cd))]), "mm_peak_corr": float(max(cd))}
    print(json.dumps(out["by_group"]))
    (RES / "alignment.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if "peak" in k}))
    for k in ["corr_speed_vs_csi_std", "corr_speed_vs_mm_absdoppler"]:
        print(k, " ".join(f"{L:+d}:{c:.3f}" for L, c in zip(LAGS, out[k])))

    # figure: S01 A14 (raise right hand)
    s, a = "S01", "A14"
    i = SUBJECTS.index(s) * 27 + ACTIONS.index(a)
    seg = load_segments().get((s, a), [])
    tt = np.arange(297) / 10.0
    fig, ax = plt.subplots(4, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
    A = amp[i][:, 0].astype(np.float32)  # (297,114,10) antenna 1
    A = np.transpose(A, (1, 0, 2)).reshape(114, -1)
    A = A - A.mean(1, keepdims=True)
    ax[0].imshow(A, aspect="auto", origin="lower", extent=[0, 29.7, 0, 114], cmap="RdBu_r", vmin=-4, vmax=4)
    ax[0].set_ylabel("subcarrier\n(rx 1, dB, demeaned)")
    ax[1].plot(tt[:-1] + 0.05, csi[i], lw=0.8)
    ax[1].set_ylabel("CSI within-frame\nstd (dB)")
    for t in range(297):
        k = min(cnt[i][t], pts.shape[2])
        if k:
            ax[2].scatter(np.full(k, tt[t]), pts[i][t, :k, 4], s=2, c="k", alpha=0.3)
    ax[2].set_ylabel("mmWave Doppler\n(m/s, col 4)")
    ax[3].plot(tt[:-1] + 0.05, spd[i], lw=1.0, color="C3")
    ax[3].set_ylabel("right-wrist speed\n(m/s, skeleton)")
    ax[3].set_xlabel("time (s), 10 Hz aligned frames")
    for a0, b0 in seg:
        for axx in ax[1:]:
            axx.axvline(a0 / 10.0, color="0.7", lw=0.6, ls="--")
    fig.suptitle(f"MM-Fi {s} {a}: one recording across CSI, mmWave and skeleton (dashed = annotated repetitions)")
    fig.savefig(RES / "paired_event_S01_A14.png", dpi=130)
    print("figure saved")


if __name__ == "__main__":
    main()
