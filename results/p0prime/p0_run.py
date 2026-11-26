"""P0' step 2: same frozen mmWave encoders, read out before and after temporal pooling.

For every trained/random encoder run (mm_{random,ce,supcon}_f{fold}_s{seed}, model.pt) recompute, for all
60480 windows, the intermediate tensors of MMEncoder.forward:
  g  per-frame PointNet output after the frame MLP      (B, 20, 128)   [before any temporal processing]
  t  temporal-conv output (2 x conv k=3, RF 5 frames)   (B, 20, 128)   [before temporal mean]
  h  = mean_t(t)                                        (B, 128)       [= features.npz h; checked]
Feature sets: h, t_blk4 (4 block means, 512), t_full (2560), g_mean (128), g_blk4 (512), g_full (2560).
Hand Doppler controls (run-independent): DA40 (diag C), D20 signed, A20 |D| (no sign), Dshuf20 (frames
permuted per window: no order), Dsort20 (values sorted: no order, keeps distribution), Dblk4, Dmean1.

Readout = template + ridge as in diag C (alpha per target by inner GroupKFold(4) over training subjects),
alpha grid widened to 10^-1..10^6 because of the 2560-d sets. Scaling (--scale): default std_drop = drop
near-inactive units (outer-train sd < 1% of the set's median sd; ReLU units that almost never fire on the
training subjects but do on held-out ones otherwise blow up to |z| ~ 1e4 after standardisation), then
standardise. "std" (plain StandardScaler) is kept in raw_first_pass_std/, "global" (one common scale) in
raw_check_global/ (seed 0) as robustness checks.
Two templates, each giving its own residual target: C = class mean; CP = class x repetition-phase-bin mean
(prep.npz). Ridge is solved in closed form in float64 on the GPU (eigendecomposition per inner split).
Per (feature set, fold): per-subject sums of baseline and prediction squared errors for 14 columns
(7 targets x 2 templates) -> results/p0prime/raw/<name>.json.  g/t and test predictions are saved under
D:\\datasets\\mmfi\\readout_prepool\\<run>\\ for later (MLP) readouts.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "rfread"))
from data import GPUData  # noqa: E402
from models import Model  # noqa: E402

RUNS = Path(r"D:\datasets\mmfi\readout_runs")
PRE = Path(r"D:\datasets\mmfi\readout_prepool")
RAW = HERE / "raw"
DEV = "cuda"
ALPHAS = torch.logspace(-1, 6, 15, dtype=torch.float64, device=DEV)
NPH = 8

P = np.load(HERE / "prep.npz")
SUBJ, LAB, PH = P["subject"], P["label"], P["phase_bin"]
Y = P["Y"].astype(np.float64)
INNER = P["inner"]
N = len(SUBJ)


def residuals(fold):
    """(N, 14): [Y - b_C, Y - b_CP] with templates fit on the outer-training windows."""
    tr = (SUBJ - 1) % 5 != fold
    bC = np.stack([Y[tr & (LAB == c)].mean(0) for c in range(27)])
    bCP = np.repeat(bC[:, None], NPH + 1, 1).copy()
    for c in range(27):
        for p in range(NPH + 1):
            m = tr & (LAB == c) & (PH == p)
            if m.sum() >= 20:
                bCP[c, p] = Y[m].mean(0)
    return np.concatenate([Y - bC[LAB], Y - bCP[LAB, PH]], 1)


RES = {f: torch.as_tensor(residuals(f), device=DEV) for f in range(5)}


SCALE = "std_drop"   # set by --scale
DROP_FRAC = 1e-2


def ridge_eval(F, fold):
    test = (SUBJ - 1) % 5 == fold
    tr_idx = np.where(~test)[0]
    te_idx = np.where(test)[0]
    X = torch.as_tensor(np.asarray(F), device=DEV).double()
    mu = X[tr_idx].mean(0)
    sd = X[tr_idx].std(0, unbiased=False)
    n_drop = 0
    if SCALE == "std":  # sklearn StandardScaler behaviour (only exact zeros get scale 1)
        sd[sd < 1e-12] = 1.0
        X = (X - mu) / sd
    elif SCALE == "std_drop":  # drop near-inactive units (train sd < 1% of the set's median sd), then standardise
        keep = sd >= DROP_FRAC * sd.median()
        n_drop = int((~keep).sum())
        X = (X[:, keep] - mu[keep]) / sd[keep]
    elif SCALE == "global":  # centre, one common scale for the whole set
        X = (X - mu) / torch.sqrt((sd ** 2).mean())
    else:
        raise ValueError(SCALE)
    R = RES[fold]
    kk = INNER[fold, SUBJ[tr_idx]]
    parts = []
    for k in range(4):
        idx = torch.as_tensor(tr_idx[kk == k], device=DEV)
        Xk, Rk = X[idx], R[idx]
        parts.append((idx, Xk.T @ Xk, Xk.sum(0), len(idx), Xk.T @ Rk, Rk.sum(0)))
    S_all = sum(p[1] for p in parts)
    s_all = sum(p[2] for p in parts)
    n_all = sum(p[3] for p in parts)
    XY_all = sum(p[4] for p in parts)
    ys_all = sum(p[5] for p in parts)

    def solve(S, s, n, XY, ys):
        m, yb = s / n, ys / n
        C = S - n * torch.outer(m, m)
        B = XY - n * torch.outer(m, yb)
        lam, V = torch.linalg.eigh(C)
        return m, yb, lam, V, V.T @ B

    err = torch.zeros(len(ALPHAS), R.shape[1], dtype=torch.float64, device=DEV)
    for k in range(4):
        idx, S_k, s_k, n_k, XY_k, ys_k = parts[k]
        m, yb, lam, V, Q = solve(S_all - S_k, s_all - s_k, n_all - n_k, XY_all - XY_k, ys_all - ys_k)
        Z = (X[idx] - m) @ V
        for ai, a in enumerate(ALPHAS):
            pred = Z @ (Q / (lam + a)[:, None]) + yb
            err[ai] += ((R[idx] - pred) ** 2).sum(0)
    best = err.argmin(0)
    m, yb, lam, V, Q = solve(S_all, s_all, n_all, XY_all, ys_all)
    te = torch.as_tensor(te_idx, device=DEV)
    Z = (X[te] - m) @ V
    Wc = Q / (lam[:, None] + ALPHAS[best][None, :])
    pred = Z @ Wc + yb
    Rte = R[te]
    eb = (Rte ** 2).cpu().numpy()
    ep = ((Rte - pred) ** 2).cpu().numpy()
    subs = np.unique(SUBJ[te_idx])
    out = {"subjects": subs.tolist(),
           "eb": [eb[SUBJ[te_idx] == s].sum(0).tolist() for s in subs],
           "ep": [ep[SUBJ[te_idx] == s].sum(0).tolist() for s in subs],
           "alpha_idx": best.cpu().tolist(), "n_drop": n_drop}
    return out, pred.float().cpu().numpy(), te_idx


def hand_sets():
    D, A = P["D"], P["A"]
    rng = np.random.default_rng(0)
    perm = np.argsort(rng.random(D.shape), axis=1)
    return {"hand_DA40": np.concatenate([D, A], 1), "hand_D20": D, "hand_A20": A,
            "hand_Dshuf20": np.take_along_axis(D, perm, 1), "hand_Dsort20": np.sort(D, 1),
            "hand_Dblk4": D.reshape(-1, 4, 5).mean(2), "hand_Dmean1": D.mean(1, keepdims=True)}


@torch.no_grad()
def encode(run, data):
    model = Model("mm").to(DEV)
    model.load_state_dict(torch.load(RUNS / run / "model.pt", map_location=DEV))
    model.eval()
    enc = model.enc
    seq, start = P["seq"], P["start"]
    G = np.zeros((N, 20, 128), np.float16)
    T = np.zeros((N, 20, 128), np.float16)
    H = np.zeros((N, 128), np.float32)
    with torch.autocast("cuda", dtype=torch.float16):
        for b in range(0, N, 1024):
            sl = slice(b, b + 1024)
            x, m = data.batch(seq[sl], start[sl])
            f = enc.pt(x)
            mf = m.unsqueeze(-1).float()
            n = mf.sum(2).clamp(min=1.0)
            mean = (f * mf).sum(2) / n
            mx = f.masked_fill(~m.unsqueeze(-1), -1e4).max(2).values
            mx = torch.where(m.any(2, keepdim=True), mx, torch.zeros_like(mx))
            g = enc.frame(torch.cat([mx, mean], -1))  # (B,20,128)
            t = enc.temporal(g.transpose(1, 2))  # (B,128,20)
            G[sl] = g.float().cpu().numpy()
            T[sl] = t.transpose(1, 2).float().cpu().numpy()
            H[sl] = t.mean(-1).float().cpu().numpy()
    return G, T, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--objs", default="random,ce,supcon")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--no-save-feats", action="store_true")
    ap.add_argument("--scale", default="std_drop", choices=["std", "std_drop", "global"])
    ap.add_argument("--raw", default=str(RAW))
    a = ap.parse_args()
    global SCALE
    SCALE = a.scale
    raw = Path(a.raw)
    raw.mkdir(exist_ok=True)
    t0 = time.time()
    hp = raw / "hand.json"
    if not hp.exists():
        res = {}
        for name, F in hand_sets().items():
            res[name] = {str(f): ridge_eval(F, f)[0] for f in range(5)}
        hp.write_text(json.dumps(res))
        print(f"hand done {time.time() - t0:.0f}s", flush=True)
    data = GPUData("mm", DEV)
    for seed in map(int, a.seeds.split(",")):
        for obj in a.objs.split(","):
            for fold in map(int, a.folds.split(",")):
                run = f"mm_{obj}_f{fold}_s{seed}"
                rp = raw / f"{run}.json"
                if rp.exists():
                    continue
                t1 = time.time()
                od = PRE / run
                h_saved = np.load(RUNS / run / "features.npz")["h"]
                fresh = not (od / "enc_ok").exists()
                if not fresh:  # g/t already exported by an earlier pass: reuse
                    G, T = np.load(od / "g.npy"), np.load(od / "t.npy")
                    H = h_saved
                    chk = {"reused_saved_features": True}
                else:
                    G, T, H = encode(run, data)
                    chk = {"max_abs_diff": float(np.abs(H - h_saved).max()),
                           "rel_rms_diff": float(np.sqrt(((H - h_saved) ** 2).mean() / (h_saved ** 2).mean()))}
                sets = {"h": H, "t_blk4": T.reshape(N, 4, 5, 128).mean(2, dtype=np.float32).reshape(N, -1),
                        "t_full": T.reshape(N, -1), "g_mean": G.mean(1, dtype=np.float32),
                        "g_blk4": G.reshape(N, 4, 5, 128).mean(2, dtype=np.float32).reshape(N, -1),
                        "g_full": G.reshape(N, -1)}
                res = {"h_check": chk}
                preds = {}
                for name, F in sets.items():
                    res[name], preds[name], te_idx = ridge_eval(F, fold)
                if fresh and not a.no_save_feats:
                    od.mkdir(parents=True, exist_ok=True)
                    np.save(od / "g.npy", G)
                    np.save(od / "t.npy", T)
                    (od / "enc_ok").write_text("ok")
                if od.exists():
                    np.savez(od / f"preds_{SCALE}.npz", te_idx=te_idx, **{k: v.astype(np.float32) for k, v in preds.items()})
                rp.write_text(json.dumps(res))
                print(f"{run} h_check={chk} {time.time() - t1:.0f}s (total {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
