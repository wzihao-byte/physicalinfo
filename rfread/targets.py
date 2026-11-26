"""Motion targets for layer 1 and the 'is there measurable intra-class variation' report.

Pre-registered choices (frozen before looking at any RF result):
  * frame rate 10 Hz (MM-Fi aligned frames), H36M joints, LWrist = 13, RWrist = 16 (audit).
  * window W = 20 frames (2.0 s), stride 5 frames (0.5 s); a window starting at s covers frames s..s+19.
  * per-frame wrist speed = ||p[t+1] - p[t]|| * 10 m/s on Savitzky-Golay smoothed positions
    (window 5 frames, order 2); sensitivity variants: raw differences, SG window 9.
  * target = mean speed of the *active* wrists of that action. A wrist is inactive for an action when
    it never moves in >= 50% of subjects (the annotation's action regulariser freezes it; audit2).
  * secondary target: cadence = 1 / duration (s) of the annotated repetition that contains the
    window centre (MMFi_action_segments.csv, human-annotated breakpoints, independent of differentiation).
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

ROOT = Path(r"D:\MMFi_Dataset")
SEG_CSV = Path(r"D:\datasets\mmfi\raw_drive\MMFi_action_segments.csv")
OUT = Path(__file__).resolve().parent.parent / "results"
FPS, W, STRIDE, NF = 10.0, 20, 5, 297
LW, RW = 13, 16
SUBJECTS = [f"S{i:02d}" for i in range(1, 41)]
ACTIONS = [f"A{i:02d}" for i in range(1, 28)]


def env_of(s):
    return f"E0{(int(s[1:]) - 1) // 10 + 1}"


def window_starts():
    return np.arange(0, NF - W + 1, STRIDE)


def wrist_speed(gt, mode="sg5"):
    p = gt[:, [LW, RW]].astype(np.float64)  # (297, 2, 3)
    if mode.startswith("sg"):
        p = savgol_filter(p, int(mode[2:]), 2, axis=0)
    return np.linalg.norm(np.diff(p, axis=0), axis=-1) * FPS  # (296, 2)


def load_segments():
    seg = {}
    with open(SEG_CSV, newline="") as f:
        for row in csv.DictReader(f):
            spans = []
            for part in row["Segments"].split(";"):
                part = part.strip()
                if part:
                    a, b = part.split("-")
                    spans.append((int(a) - 1, int(b) - 1))  # 0-based inclusive
            seg[(row["Student"], row["Action"])] = spans
    return seg


def compute_all(mode="sg5"):
    """Returns dict of arrays over all windows of all 1080 sequences (subject-major, action-minor)."""
    starts = window_starts()
    gts = {(s, a): np.load(ROOT / env_of(s) / s / a / "ground_truth.npy") for s in SUBJECTS for a in ACTIONS}
    # active wrists per action
    active = {}
    for a in ACTIONS:
        frozen = np.zeros(2)
        for s in SUBJECTS:
            step = np.linalg.norm(np.diff(gts[(s, a)][:, [LW, RW]], axis=0), axis=-1)
            frozen += step.max(0) < 1e-6
        active[a] = frozen / len(SUBJECTS) < 0.5
    seg = load_segments()
    rows = {k: [] for k in ["subject", "action", "label", "env", "start", "y", "yL", "yR", "cadence"]}
    for s in SUBJECTS:
        for a in ACTIONS:
            v = wrist_speed(gts[(s, a)], mode)
            spans = seg.get((s, a), [])
            for st in starts:
                vw = v[st:st + W - 1].mean(0)
                c = st + W // 2
                dur = next(((b - a0 + 1) / FPS for a0, b in spans if a0 <= c <= b), np.nan)
                rows["subject"].append(int(s[1:]))
                rows["action"].append(a)
                rows["label"].append(int(a[1:]) - 1)
                rows["env"].append(int(env_of(s)[-1]))
                rows["start"].append(int(st))
                rows["y"].append(float(vw[active[a]].mean()))
                rows["yL"].append(float(vw[0]))
                rows["yR"].append(float(vw[1]))
                rows["cadence"].append(1.0 / dur if dur and np.isfinite(dur) else np.nan)
    out = {k: np.array(v) for k, v in rows.items()}
    out["active"] = {a: [bool(x) for x in active[a]] for a in ACTIONS}
    return out


def variance_report(T):
    y, lab, sub = T["y"], T["label"], T["subject"]
    tot = y.var()
    cls_mean = np.array([y[lab == c].mean() for c in range(27)])
    rec_key = sub * 100 + lab
    rec_mean = {k: y[rec_key == k].mean() for k in np.unique(rec_key)}
    rec_m = np.array([rec_mean[k] for k in rec_key])
    between_class = np.mean((cls_mean[lab] - y.mean()) ** 2)
    between_rec_within_class = np.mean((rec_m - cls_mean[lab]) ** 2)
    within_rec = np.mean((y - rec_m) ** 2)
    per_action = []
    for c in range(27):
        m = lab == c
        rm = np.array([rec_mean[k] for k in np.unique(rec_key[m])])
        per_action.append({"action": ACTIONS[c], "mean_mps": float(y[m].mean()),
                           "between_subject_sd": float(rm.std()), "within_recording_sd": float(np.sqrt(np.mean((y[m] - rec_m[m]) ** 2))),
                           "between_subject_cv": float(rm.std() / rm.mean())})
    return {"n_windows": int(len(y)), "total_var": float(tot),
            "share_between_class": float(between_class / tot),
            "share_between_recording_within_class": float(between_rec_within_class / tot),
            "share_within_recording": float(within_rec / tot),
            "per_action": per_action}


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(exist_ok=True)
    T = {m: compute_all(m) for m in ["sg5", "raw", "sg9"]}
    np.savez(OUT / "targets_sg5.npz", **{k: v for k, v in T["sg5"].items() if k != "active"})
    rep = {"active_wrists": T["sg5"]["active"], "primary": variance_report(T["sg5"])}
    # smoothing sensitivity on within-class residuals
    def resid(t):
        y, lab = t["y"], t["label"]
        return y - np.array([y[lab == c].mean() for c in range(27)])[lab]
    r0 = resid(T["sg5"])
    rep["smoothing_sensitivity"] = {
        m: {"corr_within_class_residual_vs_sg5": float(np.corrcoef(r0, resid(T[m]))[0, 1]),
            "mean_ratio_to_sg5": float(T[m]["y"].mean() / T["sg5"]["y"].mean())} for m in ["raw", "sg9"]}
    # cadence vs speed (independent annotation)
    t = T["sg5"]
    ok = np.isfinite(t["cadence"])
    rc = t["cadence"][ok] - np.array([np.nanmean(t["cadence"][ok][t["label"][ok] == c]) for c in range(27)])[t["label"][ok]]
    rep["cadence"] = {"frac_windows_with_segment": float(ok.mean()),
                      "corr_within_class_residual_speed_vs_cadence": float(np.corrcoef(r0[ok], rc)[0, 1])}
    # recording-level within-class residual correlation speed vs cadence
    key = t["subject"] * 100 + t["label"]
    ks = np.unique(key[ok])
    rs = np.array([r0[ok][key[ok] == k].mean() for k in ks])
    rcad = np.array([rc[key[ok] == k].mean() for k in ks])
    rep["cadence"]["corr_recording_level"] = float(np.corrcoef(rs, rcad)[0, 1])
    (OUT / "targets_report.json").write_text(json.dumps(rep, indent=2))
    p = rep["primary"]
    print(f"windows={p['n_windows']}  var shares: class={p['share_between_class']:.3f} "
          f"recording|class={p['share_between_recording_within_class']:.3f} within-rec={p['share_within_recording']:.3f}")
    print("smoothing:", json.dumps(rep["smoothing_sensitivity"]))
    print("cadence:", json.dumps(rep["cadence"]))
    for r in p["per_action"]:
        print(f"{r['action']} mean={r['mean_mps']:.2f} sd_subj={r['between_subject_sd']:.3f} "
              f"sd_within_rec={r['within_recording_sd']:.3f} cv_subj={r['between_subject_cv']:.2f}")
