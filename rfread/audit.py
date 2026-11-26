"""Week-1 data audit for MM-Fi (layer 1).

Checks, on a sample of sequences:
  1. ground_truth.npy: shape, units, joint topology (H36M vs COCO) via bone-length stability,
     root centring, left/right assignment via A13/A14 (raise left/right hand).
  2. wifi-csi .mat: keys, shapes, -inf/NaN rate, amplitude scale, phase range.
  3. mmwave .bin: points per frame; duplicated points across frame lags (aggregation window).
Writes results/audit.json and prints a summary.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.io as scio

ROOT = Path(r"D:\MMFi_Dataset")
OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)

H36M_EDGES = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9), (9, 10),
              (8, 11), (11, 12), (12, 13), (8, 14), (14, 15), (15, 16)]
COCO_EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16),
              (5, 6), (11, 12), (5, 11), (6, 12), (0, 1), (0, 2), (1, 3), (2, 4)]


def env_of(subject):
    k = int(subject[1:])
    return f"E0{(k - 1) // 10 + 1}"


def seq_dir(subject, action):
    return ROOT / env_of(subject) / subject / action


def bone_cv(gt, edges):
    """Mean coefficient of variation of bone lengths across frames."""
    cvs = []
    for a, b in edges:
        L = np.linalg.norm(gt[:, a] - gt[:, b], axis=-1)
        cvs.append(L.std() / (L.mean() + 1e-9))
    return float(np.mean(cvs)), float(np.median([np.linalg.norm(gt[:, a] - gt[:, b], axis=-1).mean() for a, b in edges]))


def audit_gt(subjects, actions):
    rep = {"h36m_cv": [], "coco_cv": [], "root_std_m": [], "joint0_mean_abs_m": [], "extent_m": []}
    for s in subjects:
        for a in actions:
            gt = np.load(seq_dir(s, a) / "ground_truth.npy")
            rep.setdefault("shape", list(gt.shape))
            rep.setdefault("dtype", str(gt.dtype))
            rep["h36m_cv"].append(bone_cv(gt, H36M_EDGES)[0])
            rep["coco_cv"].append(bone_cv(gt, COCO_EDGES)[0])
            rep["root_std_m"].append(float(gt[:, 0].std(0).mean()))
            rep["joint0_mean_abs_m"].append(float(np.abs(gt[:, 0]).mean()))
            rep["extent_m"].append(float((gt.max((0, 1)) - gt.min((0, 1))).max()))
    out = {k: (float(np.median(v)) if isinstance(v, list) and v and isinstance(v[0], float) else v)
           for k, v in rep.items()}
    # left/right: raise-left-hand (A13) vs raise-right-hand (A14); which wrist index moves most?
    lr = {}
    for a in ["A13", "A14", "A17", "A18"]:
        mov = np.zeros(17)
        for s in subjects:
            gt = np.load(seq_dir(s, a) / "ground_truth.npy")
            mov += np.linalg.norm(np.diff(gt, axis=0), axis=-1).sum(0)
        lr[a] = {"top3_joints_by_path_length": [int(i) for i in np.argsort(-mov)[:3]],
                 "path_len_j13": float(mov[13] / len(subjects)), "path_len_j16": float(mov[16] / len(subjects)),
                 "path_len_j9": float(mov[9] / len(subjects)), "path_len_j10": float(mov[10] / len(subjects))}
    out["left_right_check"] = lr
    # axis convention: which axis is vertical? head(10)-ankles(3,6) difference
    gt = np.load(seq_dir(subjects[0], "A02") / "ground_truth.npy")
    up = gt[:, 10] - 0.5 * (gt[:, 3] + gt[:, 6])
    out["head_minus_ankle_mean_xyz_m"] = [float(x) for x in up.mean(0)]
    return out


def audit_csi(subjects, actions):
    rep = {"keys": None, "amp_shape": None, "phase_shape": None, "neg_inf_frac": [], "nan_frac": [],
           "amp_min": [], "amp_max": [], "amp_median": [], "phase_min": [], "phase_max": [], "missing_files": 0,
           "empty_files": 0}
    for s in subjects:
        for a in actions:
            d = seq_dir(s, a) / "wifi-csi"
            files = sorted(d.glob("frame*.mat"))
            if len(files) != 297:
                rep["missing_files"] += 297 - len(files)
            for f in files[::37]:
                if os.path.getsize(f) == 0:
                    rep["empty_files"] += 1
                    continue
                m = scio.loadmat(f)
                if rep["keys"] is None:
                    rep["keys"] = sorted(k for k in m if not k.startswith("__"))
                amp, ph = m["CSIamp"], m.get("CSIphase")
                rep["amp_shape"], rep["phase_shape"] = list(amp.shape), (list(ph.shape) if ph is not None else None)
                rep["neg_inf_frac"].append(float(np.isneginf(amp).mean()))
                rep["nan_frac"].append(float(np.isnan(amp).mean()))
                fin = amp[np.isfinite(amp)]
                rep["amp_min"].append(float(fin.min()))
                rep["amp_max"].append(float(fin.max()))
                rep["amp_median"].append(float(np.median(fin)))
                if ph is not None:
                    pf = ph[np.isfinite(ph)]
                    rep["phase_min"].append(float(pf.min()))
                    rep["phase_max"].append(float(pf.max()))
    for k in ["neg_inf_frac", "nan_frac", "amp_median"]:
        rep[k] = float(np.mean(rep[k]))
    for k in ["amp_min", "phase_min"]:
        rep[k] = float(np.min(rep[k])) if rep[k] else None
    for k in ["amp_max", "phase_max"]:
        rep[k] = float(np.max(rep[k])) if rep[k] else None
    return rep


def load_mm(f):
    raw = open(f, "rb").read()
    return np.frombuffer(raw, dtype=np.float64).reshape(-1, 5)


def audit_mmwave(subjects, actions):
    counts, shared = [], {lag: [] for lag in range(1, 9)}
    dop = []
    for s in subjects:
        for a in actions:
            d = seq_dir(s, a) / "mmwave"
            frames = [load_mm(f) for f in sorted(d.glob("frame*.bin"))]
            counts += [len(x) for x in frames]
            dop.append(np.concatenate([x[:, 3] for x in frames if len(x)]))
            sets = [set(map(tuple, np.round(x, 6))) for x in frames]
            for lag in shared:
                for t in range(0, len(sets) - lag, 7):
                    if len(sets[t]) and len(sets[t + lag]):
                        shared[lag].append(len(sets[t] & sets[t + lag]) / len(sets[t]))
    dop = np.concatenate(dop)
    return {"points_per_frame": {"median": float(np.median(counts)), "p5": float(np.percentile(counts, 5)),
                                 "p95": float(np.percentile(counts, 95)), "max": int(np.max(counts)),
                                 "empty_frac": float(np.mean(np.array(counts) == 0))},
            "frac_points_shared_with_frame_t_plus_lag": {lag: float(np.mean(v)) for lag, v in shared.items()},
            "doppler_mps": {"p1": float(np.percentile(dop, 1)), "p50": float(np.percentile(dop, 50)),
                            "p99": float(np.percentile(dop, 99)), "frac_zero": float(np.mean(dop == 0)),
                            "n_unique_values_sample": int(len(np.unique(dop[:20000])))}}


if __name__ == "__main__":
    subjects = ["S01", "S12", "S23", "S34"]
    actions = ["A02", "A13", "A14", "A17", "A18", "A27"]
    report = {"gt": audit_gt(subjects, actions), "csi": audit_csi(subjects, actions),
              "mmwave": audit_mmwave(subjects, ["A02", "A14", "A27"])}
    (OUT / "audit.json").write_text(json.dumps(report, indent=2))
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(report, indent=2))
