"""Diagnostic A: does the mmWave *signed* Doppler carry the *direction* of skeleton motion?

Per frame (10 Hz), per recording:
  radar  D[t] = mean signed Doppler of points (col 4), A[t] = mean |Doppler|
  skel   SG5-smoothed joints, central-difference velocity v_j[t] (m/s), 5-frame boxcar (radar frames are 0.5 s unions)
         radial projection vr_j = v_j . p_j/|p_j| (radar assumed near the skeleton/camera origin; z ~ depth)
Reports within-recording correlations (z-scored per recording) at lags -4..4 and a pooled linear fit
D ~ beta . v_body to recover the effective line-of-sight direction in skeleton coordinates.
"""
import json
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import savgol_filter

CACHE = r"D:\datasets\mmfi\readout_cache"
ENVS = ["E01", "E02", "E03", "E04"]
LAGS = range(-4, 5)
LW, RW = 13, 16


def zs(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def lagcorr(a, b, lag):
    # corr(a[t], b[t+lag])
    if lag >= 0:
        a2, b2 = a[:len(a) - lag], b[lag:]
    else:
        a2, b2 = a[-lag:], b[:len(b) + lag]
    return float(np.mean(zs(a2) * zs(b2)))


def main():
    rows = []
    pooled_D, pooled_V, pooled_A, pooled_S, pooled_VR = [], [], [], [], []
    for e in ENVS:
        gt = np.load(f"{CACHE}\\{e}\\gt.npy", mmap_mode="r")
        pts = np.load(f"{CACHE}\\{e}\\mm_pts.npy", mmap_mode="r")
        cnt = np.load(f"{CACHE}\\{e}\\mm_cnt.npy").astype(int)
        for s in range(gt.shape[0]):
            p = savgol_filter(np.asarray(gt[s], np.float64), 5, 2, axis=0)  # (297,17,3)
            v = np.gradient(p, axis=0) * 10.0
            v = uniform_filter1d(v, 5, axis=0, mode="nearest")
            u = p / np.linalg.norm(p, axis=-1, keepdims=True)
            vr = (v * u).sum(-1)  # (297,17) radial velocity per joint (positive = away from origin)
            P = np.asarray(pts[s])
            c = np.minimum(cnt[s], 96)
            m = np.arange(96)[None] < c[:, None]
            dop = P[..., 4]
            n = np.maximum(m.sum(1), 1)
            D = (dop * m).sum(1) / n
            A = (np.abs(dop) * m).sum(1) / n
            vb = v.mean(1)  # body-mean velocity vector (pelvis pinned -> relative motion)
            vrb = vr.mean(1)
            spd = np.linalg.norm(v, axis=-1).mean(1)
            vrw = vr[:, [LW, RW]].mean(1)
            r = {"env": e, "seq": s, "label": s % 27}
            for name, a, b in [("D~vr_body", D, vrb), ("D~vx", D, vb[:, 0]), ("D~vy", D, vb[:, 1]), ("D~vz", D, vb[:, 2]),
                               ("D~vr_wrists", D, vrw), ("A~speed", A, spd), ("A~|vr_body|", A, np.abs(vr).mean(1))]:
                r[name] = [lagcorr(a, b, L) for L in LAGS]
            rows.append(r)
            pooled_D.append(D - D.mean())
            pooled_V.append(vb - vb.mean(0))
            pooled_A.append(A - A.mean())
            pooled_S.append(spd - spd.mean())
            pooled_VR.append(vrb - vrb.mean())
    out = {}
    keys = [k for k in rows[0] if "~" in k]
    for k in keys:
        M = np.array([r[k] for r in rows])  # (1080, 9)
        mean = M.mean(0)
        li = int(np.argmax(np.abs(mean)))
        out[k] = {"mean_corr_by_lag": dict(zip(map(str, LAGS), np.round(mean, 3).tolist())),
                  "peak_lag": list(LAGS)[li], "peak_corr": round(float(mean[li]), 3),
                  "frac_recordings_same_sign_at_peak": round(float((np.sign(M[:, li]) == np.sign(mean[li])).mean()), 3)}
    # per-action peak correlation for the radial projection (lag 0)
    M = np.array([r["D~vr_body"][4] for r in rows])
    lab = np.array([r["label"] for r in rows])
    out["D~vr_body_lag0_by_action"] = {f"A{c + 1:02d}": round(float(M[lab == c].mean()), 3) for c in range(27)}
    envs = np.array([r["env"] for r in rows])
    out["D~vr_body_lag0_by_env"] = {e: round(float(M[envs == e].mean()), 3) for e in ENVS}
    # pooled linear fit of signed Doppler on the 3-D body velocity (recording-demeaned)
    Dp = np.concatenate(pooled_D)
    Vp = np.concatenate(pooled_V)
    beta, *_ = np.linalg.lstsq(Vp, Dp, rcond=None)
    pred = Vp @ beta
    out["pooled_fit_D_on_vbody"] = {"beta": np.round(beta, 3).tolist(),
                                    "los_dir_unit": np.round(beta / np.linalg.norm(beta), 3).tolist(),
                                    "R2": round(float(1 - ((Dp - pred) ** 2).sum() / (Dp ** 2).sum()), 4)}
    VR = np.concatenate(pooled_VR)
    k = (VR @ Dp) / (VR @ VR)
    out["pooled_fit_D_on_vr_body"] = {"gain": round(float(k), 3), "R2": round(float(1 - ((Dp - k * VR) ** 2).sum() / (Dp ** 2).sum()), 4)}
    Ap, Sp = np.concatenate(pooled_A), np.concatenate(pooled_S)
    k2 = (Sp @ Ap) / (Sp @ Sp)
    out["pooled_fit_A_on_speed"] = {"R2": round(float(1 - ((Ap - k2 * Sp) ** 2).sum() / (Ap ** 2).sum()), 4)}
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
