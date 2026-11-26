"""Build a lossless-enough per-environment cache of MM-Fi for layer-1 experiments.

Unlike the official loader, this keeps:
  * all 10 CSI packets per 100 ms frame (~100 Hz), amplitude in the file's own dB scale
    (no per-frame min-max), and raw wrapped phase;
  * mmWave points with their real column order (audit: col3 = SNR-like intensity, col4 = Doppler);
  * the 3D skeleton (H36M order, metres, pelvis pinned).
-inf amplitudes (log of zero) are replaced by the median of the same antenna/subcarrier in that frame.

Output per environment in CACHE/<env>.npz-like set of .npy files:
  gt        (n_seq, 297, 17, 3) float32
  csi_amp   (n_seq, 297, 3, 114, 10) float16
  csi_phase (n_seq, 297, 3, 114, 10) float16
  mm_pts    (n_seq, 297, K, 5) float32  (zero padded; K = 96)
  mm_cnt    (n_seq, 297) int16          (true point count before truncation)
  meta.csv  env,subject,action,label
"""
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.io as scio

ROOT = Path(r"D:\MMFi_Dataset")
CACHE = Path(r"D:\datasets\mmfi\readout_cache")
K = 96
NF = 297


def env_subjects(env):
    k = int(env[-1])
    return [f"S{i:02d}" for i in range((k - 1) * 10 + 1, k * 10 + 1)]


def load_seq(args):
    env, s, a = args
    d = ROOT / env / s / a
    gt = np.load(d / "ground_truth.npy").astype(np.float32)
    amp = np.zeros((NF, 3, 114, 10), np.float16)
    ph = np.zeros((NF, 3, 114, 10), np.float16)
    n_inf = 0
    for t in range(NF):
        m = scio.loadmat(d / "wifi-csi" / f"frame{t + 1:03d}.mat")
        x = m["CSIamp"].astype(np.float64)
        bad = ~np.isfinite(x)
        if bad.any():
            n_inf += int(bad.sum())
            med = np.nanmedian(np.where(bad, np.nan, x), axis=-1, keepdims=True)
            med = np.where(np.isfinite(med), med, np.nanmedian(np.where(bad, np.nan, x)))
            x = np.where(bad, np.broadcast_to(med, x.shape), x)
        amp[t] = x
        ph[t] = m["CSIphase"]
    pts = np.zeros((NF, K, 5), np.float32)
    cnt = np.zeros(NF, np.int16)
    for t in range(NF):
        raw = open(d / "mmwave" / f"frame{t + 1:03d}.bin", "rb").read()
        p = np.frombuffer(raw, dtype=np.float64).reshape(-1, 5)
        cnt[t] = len(p)
        if len(p) > K:  # keep highest-intensity points (col 3)
            p = p[np.argsort(-p[:, 3])[:K]]
        pts[t, :len(p)] = p
    return gt, amp, ph, pts, cnt, n_inf


def build(env):
    out = CACHE / env
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.flag").exists():
        print(env, "already built")
        return
    jobs = [(env, s, f"A{a:02d}") for s in env_subjects(env) for a in range(1, 28)]
    with Pool(16) as pool:
        res = pool.map(load_seq, jobs, chunksize=2)
    np.save(out / "gt.npy", np.stack([r[0] for r in res]))
    np.save(out / "csi_amp.npy", np.stack([r[1] for r in res]))
    np.save(out / "csi_phase.npy", np.stack([r[2] for r in res]))
    np.save(out / "mm_pts.npy", np.stack([r[3] for r in res]))
    np.save(out / "mm_cnt.npy", np.stack([r[4] for r in res]))
    with open(out / "meta.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["env", "subject", "action", "label", "n_inf_replaced"])
        for (e, s, a), r in zip(jobs, res):
            w.writerow([e, s, a, int(a[1:]) - 1, r[5]])
    (out / "done.flag").write_text("ok")
    print(env, "done", len(jobs), "sequences; truncated-frame frac",
          float(np.mean(np.stack([r[4] for r in res]) > K)))


if __name__ == "__main__":
    for env in sys.argv[1:] or ["E01", "E02", "E03", "E04"]:
        build(env)
