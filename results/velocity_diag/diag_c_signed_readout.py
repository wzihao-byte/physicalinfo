"""Diagnostic C: can the *existing* frozen mmWave features read signed / directional motion targets?

Window = 20 frames (2 s), stride 5, 56 per recording (same as the paper). Targets (skeleton, SG5, central diff):
  speed      : active-wrist mean speed (the paper's primary target, from results/targets_sg5.npz)
  vr_abs     : window mean |radial velocity| of body joints (unsigned, radar-native magnitude)
  vr_mean    : window mean signed radial velocity of body joints (= net radial displacement / 2 s)
  vr_order   : mean vr over frames 10-19 minus frames 0-9 (order-sensitive: toward-then-away vs away-then-toward)
  vr_traj    : the 4 block means of vr (frames 0-4, 5-9, 10-14, 15-19), scored jointly (R2 over all 4)
Features: trained/random encoder h (seed 0), SupCon z, the paper's 11 pooled hand stats, and a new
order-preserving hand feature: per-frame mean signed Doppler + mean |Doppler| (40 dims).
Readout: class template b(C) + ridge (alpha by 4-fold GroupKFold over training subjects), 5 subject folds pooled.
Also: per-action share of velocity energy along the line of sight vs per-action Doppler coupling (diag A).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

CACHE = r"D:\datasets\mmfi\readout_cache"
RUNS = Path(r"D:\datasets\mmfi\readout_runs")
RES = Path(r"C:\Users\howie\Desktop\physicalinfo\results")
ENVS = ["E01", "E02", "E03", "E04"]
W, STRIDE, NF = 20, 5, 297
STARTS = np.arange(0, NF - W + 1, STRIDE)
NWIN = len(STARTS)
ALPHAS = np.logspace(-1, 4, 11)


def build():
    vr_all, dop_all, absd_all, los_share = [], [], [], []
    for e in ENVS:
        gt = np.load(f"{CACHE}\\{e}\\gt.npy", mmap_mode="r")
        pts = np.load(f"{CACHE}\\{e}\\mm_pts.npy", mmap_mode="r")
        cnt = np.load(f"{CACHE}\\{e}\\mm_cnt.npy").astype(int)
        for s in range(gt.shape[0]):
            p = savgol_filter(np.asarray(gt[s], np.float64), 5, 2, axis=0)
            v = np.gradient(p, axis=0) * 10.0
            u = p / np.linalg.norm(p, axis=-1, keepdims=True)
            vr = (v * u).sum(-1)
            vr_all.append(vr.mean(1))
            los_share.append(float((vr ** 2).sum() / max((v ** 2).sum(), 1e-12)))
            P = np.asarray(pts[s])
            c = np.minimum(cnt[s], 96)
            m = np.arange(96)[None] < c[:, None]
            n = np.maximum(m.sum(1), 1)
            dop_all.append((P[..., 4] * m).sum(1) / n)
            absd_all.append((np.abs(P[..., 4]) * m).sum(1) / n)
    return np.array(vr_all), np.array(dop_all), np.array(absd_all), np.array(los_share)


def windows(x):  # (1080, 297) -> (60480, 20)
    return np.stack([x[:, st:st + W] for st in STARTS], 1).reshape(-1, W)


def ridge_cv(X, r, groups):
    best, best_a = np.inf, ALPHAS[0]
    for a in ALPHAS:
        err = 0.0
        for itr, iva in GroupKFold(4).split(X, r, groups):
            m = Ridge(alpha=a).fit(X[itr], r[itr])
            err += ((m.predict(X[iva]) - r[iva]) ** 2).sum()
        if err < best:
            best, best_a = err, a
    return Ridge(alpha=best_a).fit(X, r)


def r2wc(F_by_fold, Y, subj, lab):
    """Y (N, k). Pools errors over 5 folds; returns R2_wc (multi-output: summed over outputs)."""
    eb = ep = 0.0
    per_subj = {}
    for fold in range(5):
        F = F_by_fold(fold)
        test = (subj - 1) % 5 == fold
        tr, te = np.where(~test)[0], np.where(test)[0]
        X = StandardScaler().fit(F[tr]).transform(F)
        b = np.stack([Y[tr][lab[tr] == c].mean(0) for c in range(27)])
        res = Y - b[lab]
        P = np.zeros((len(te), Y.shape[1]))
        for k in range(Y.shape[1]):
            P[:, k] = ridge_cv(X[tr], res[tr, k], subj[tr]).predict(X[te])
        e_b = ((Y[te] - b[lab[te]]) ** 2).sum(1)
        e_p = ((res[te] - P) ** 2).sum(1)
        for s_ in np.unique(subj[te]):
            mm = subj[te] == s_
            per_subj[int(s_)] = (float(e_b[mm].sum()), float(e_p[mm].sum()))
        eb += e_b.sum()
        ep += e_p.sum()
    S = np.array(list(per_subj.values()))
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(S), len(S))
        bs.append(1 - S[i, 1].sum() / S[i, 0].sum())
    return round(float(1 - ep / eb), 3), [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def main():
    vr, dop, absd, los_share = build()
    t = np.load(RES / "targets_sg5.npz")
    subj, lab = t["subject"].astype(int), t["label"].astype(int)
    VR = windows(vr)
    D, AD = windows(dop), windows(absd)
    targets = {
        "speed": t["y"][:, None],
        "vr_abs": np.abs(VR).mean(1, keepdims=True),
        "vr_mean": VR.mean(1, keepdims=True),
        "vr_order": (VR[:, 10:].mean(1) - VR[:, :10].mean(1))[:, None],
        "vr_traj": VR.reshape(-1, 4, 5).mean(2),
    }
    hand_seq = np.concatenate([D, AD], 1).astype(np.float32)
    simple = np.load(RUNS / "mm_simple" / "features.npz")["h"]
    cache = {}

    def run(name, layer="h"):
        def f(fold):
            key = (name, layer, fold)
            if key not in cache:
                cache[key] = np.load(RUNS / f"mm_{name}_f{fold}_s0" / "features.npz")[layer]
            return cache[key]
        return f

    feats = {"hand_pooled11": lambda fold: simple, "hand_seq_doppler40": lambda fold: hand_seq,
             "random_h": run("random"), "ce_h": run("ce"), "supcon_h": run("supcon"), "supcon_z": run("supcon", "z")}
    out = {"note": "R2_wc pooled over 5 subject folds (40 held-out subjects), seed 0; CI = subject bootstrap"}
    for tn, Y in targets.items():
        out[tn] = {}
        for fn, F in feats.items():
            out[tn][fn] = r2wc(F, Y.astype(np.float64), subj, lab)
            print(tn, fn, out[tn][fn], flush=True)
    # per-action: LOS energy share vs Doppler coupling (from diag A)
    la = np.arange(1080) % 27
    share = {f"A{c + 1:02d}": round(float(los_share[la == c].mean()), 3) for c in range(27)}
    out["los_energy_share_by_action"] = share
    try:
        A = json.load(open(Path(sys.argv[1]).with_name("diag_a.json")))["D~vr_body_lag0_by_action"]
        xs = np.array([share[k] for k in A]); ys = np.array([A[k] for k in A])
        out["corr_action_los_share_vs_doppler_coupling"] = round(float(np.corrcoef(xs, ys)[0, 1]), 3)
        from scipy.stats import spearmanr
        out["spearman_action_los_share_vs_doppler_coupling"] = round(float(spearmanr(xs, ys).correlation), 3)
    except FileNotFoundError:
        pass
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "los_energy_share_by_action"}, indent=1))


if __name__ == "__main__":
    main()
