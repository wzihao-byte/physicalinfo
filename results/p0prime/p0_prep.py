"""P0' step 1 (numpy/scipy/sklearn only; torch is imported in p0_run.py, never together with sklearn).

Builds, for all 60480 windows (seq-major, 56 windows per recording, same order as features.npz):
  targets  speed (paper target, results/targets_sg5.npz), vr_mean, vr_change (= vr_order of diag C:
           mean over frames 10-19 minus frames 0-9), vr_traj0..3 (4 block means). vr = body-mean of
           joint velocity projected on camera-origin -> joint (skeleton-based approximate radial velocity).
  phase    repetition phase at the window centre (frame start+10) from data/MMFi_action_segments.csv,
           8 equal bins; bin 8 = centre frame outside any segment.
  inner    inner GroupKFold(4) assignment of training subjects for each outer fold (as in diag C).
  hand     per-frame mean signed Doppler D and mean |Doppler| A (diag C's hand_seq_doppler40 parts).
Output: results/p0prime/prep.npz
"""
import csv
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
CACHE = r"D:\datasets\mmfi\readout_cache"
ENVS = ["E01", "E02", "E03", "E04"]
W, STRIDE, NF = 20, 5, 297
STARTS = np.arange(0, NF - W + 1, STRIDE)
NWIN = len(STARTS)
NPH = 8


def windows(x):  # (1080, 297) -> (60480, 20)
    return np.stack([x[:, st:st + W] for st in STARTS], 1).reshape(-1, W)


def main():
    vr_all, dop_all, absd_all = [], [], []
    for e in ENVS:
        gt = np.load(f"{CACHE}\\{e}\\gt.npy", mmap_mode="r")
        pts = np.load(f"{CACHE}\\{e}\\mm_pts.npy", mmap_mode="r")
        cnt = np.load(f"{CACHE}\\{e}\\mm_cnt.npy").astype(int)
        for s in range(gt.shape[0]):
            p = savgol_filter(np.asarray(gt[s], np.float64), 5, 2, axis=0)
            v = np.gradient(p, axis=0) * 10.0
            u = p / np.linalg.norm(p, axis=-1, keepdims=True)
            vr_all.append((v * u).sum(-1).mean(1))
            P = np.asarray(pts[s])
            c = np.minimum(cnt[s], 96)
            m = np.arange(96)[None] < c[:, None]
            n = np.maximum(m.sum(1), 1)
            dop_all.append((P[..., 4] * m).sum(1) / n)
            absd_all.append((np.abs(P[..., 4]) * m).sum(1) / n)
    VR = windows(np.array(vr_all))
    D, A = windows(np.array(dop_all)), windows(np.array(absd_all))

    t = np.load(ROOT / "results" / "targets_sg5.npz")
    subj, lab = t["subject"].astype(int), t["label"].astype(int)
    seq = np.repeat(np.arange(1080), NWIN)
    start = np.tile(STARTS, 1080)
    assert (subj == seq // 27 + 1).all() and (lab == seq % 27).all() and (t["start"] == start).all()
    Y = np.column_stack([t["y"], VR.mean(1), VR[:, 10:].mean(1) - VR[:, :10].mean(1), VR.reshape(-1, 4, 5).mean(2)])
    names = ["speed", "vr_mean", "vr_change", "vr_traj0", "vr_traj1", "vr_traj2", "vr_traj3"]

    # repetition phase per frame (frames in the CSV are 1-based)
    phase = np.full((1080, NF), -1.0)
    for r in csv.DictReader(open(ROOT / "data" / "MMFi_action_segments.csv")):
        sq = (int(r["Student"][1:]) - 1) * 27 + int(r["Action"][1:]) - 1
        for sgm in r["Segments"].split(";"):
            if sgm.strip():
                a, b = map(int, sgm.strip().split("-"))
                f = np.arange(a, b + 1)
                phase[sq, f - 1] = (f - a) / (b - a + 1)
    ph_c = phase[seq, start + 10]
    ph_bin = np.where(ph_c < 0, NPH, np.minimum((ph_c * NPH).astype(int), NPH - 1))

    inner = np.full((5, 41), -1, int)
    for fold in range(5):
        tr = np.where((subj - 1) % 5 != fold)[0]
        for k, (_, iva) in enumerate(GroupKFold(4).split(tr, tr, subj[tr])):
            inner[fold, np.unique(subj[tr][iva])] = k

    out = Path(__file__).with_name("prep.npz")
    np.savez(out, Y=Y, names=np.array(names), subject=subj, label=lab, seq=seq, start=start,
             phase_bin=ph_bin, inner=inner, D=D.astype(np.float32), A=A.astype(np.float32))
    print("saved", out, Y.shape, "phase coverage", float((ph_bin < NPH).mean()),
          "bins", np.bincount(ph_bin).tolist())


if __name__ == "__main__":
    main()
