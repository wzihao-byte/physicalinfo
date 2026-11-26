"""P0' step 2b: non-linear readout of the same layers (h, t_blk4, t_full) and the signed Doppler sequence.

1-hidden-layer MLP (64 ReLU units), as in rfread/probe_mlp.py, but multi-output: one net predicts all 14
residual columns (7 targets x templates C / CP), each column standardised on the fitting windows so the
loss weights them equally. Early stopping on 2 held-out training subjects per environment (mean val MSE
over columns), AdamW 1e-3, wd 1e-3, batch 512, <= 200 epochs, patience 15. Features standardised on the
fitting windows. Reads g/t saved by p0_run.py.  Output: results/p0prime/raw_mlp/<run>.json (same format).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
PRE = Path(r"D:\datasets\mmfi\readout_prepool")
OUT = HERE / "raw_mlp"
DEV = "cuda"
NPH = 8
P = np.load(HERE / "prep.npz")
SUBJ, LAB, PH = P["subject"], P["label"], P["phase_bin"]
Y = P["Y"].astype(np.float64)
N = len(SUBJ)


def residuals(fold):
    tr = (SUBJ - 1) % 5 != fold
    bC = np.stack([Y[tr & (LAB == c)].mean(0) for c in range(27)])
    bCP = np.repeat(bC[:, None], NPH + 1, 1).copy()
    for c in range(27):
        for p in range(NPH + 1):
            m = tr & (LAB == c) & (PH == p)
            if m.sum() >= 20:
                bCP[c, p] = Y[m].mean(0)
    return np.concatenate([Y - bC[LAB], Y - bCP[LAB, PH]], 1)


RES = {f: residuals(f) for f in range(5)}


def mlp_eval(F, fold, seed):
    torch.manual_seed(seed)
    test = (SUBJ - 1) % 5 == fold
    subs_tr = np.unique(SUBJ[~test])
    rng = np.random.default_rng(seed)
    val_subs = np.concatenate([rng.choice(subs_tr[(subs_tr - 1) // 10 == e], 2, replace=False) for e in range(4)])
    val = np.isin(SUBJ, val_subs) & ~test
    fit = ~test & ~val
    R = RES[fold]
    X = torch.as_tensor(np.asarray(F), device=DEV).float()
    fi = torch.as_tensor(np.where(fit)[0], device=DEV)
    mu, sd = X[fi].mean(0), X[fi].std(0) + 1e-6
    X = (X - mu) / sd
    rm, rs = R[fit].mean(0), R[fit].std(0) + 1e-9
    Rt = torch.as_tensor((R - rm) / rs, device=DEV).float()
    net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Linear(64, R.shape[1])).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    vi, ti = (torch.as_tensor(np.where(m)[0], device=DEV) for m in (val, test))
    best, best_state, bad = np.inf, None, 0
    for ep in range(200):
        net.train()
        perm = fi[torch.randperm(len(fi), device=DEV)]
        for k in range(0, len(perm), 512):
            i = perm[k:k + 512]
            loss = ((net(X[i]) - Rt[i]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = ((net(X[vi]) - Rt[vi]) ** 2).mean().item()
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 15:
                break
    net.load_state_dict(best_state)
    with torch.no_grad():
        p = net(X[ti]).cpu().numpy().astype(np.float64) * rs + rm
    te_idx = np.where(test)[0]
    eb = R[te_idx] ** 2
    epr = (R[te_idx] - p) ** 2
    subs = np.unique(SUBJ[te_idx])
    return {"subjects": subs.tolist(), "eb": [eb[SUBJ[te_idx] == s].sum(0).tolist() for s in subs],
            "ep": [epr[SUBJ[te_idx] == s].sum(0).tolist() for s in subs], "epochs": ep + 1}


def main():
    OUT.mkdir(exist_ok=True)
    seeds = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "0,1,2").split(",")]
    t0 = time.time()
    hp = OUT / "hand.json"
    if not hp.exists():
        D = P["D"]
        hp.write_text(json.dumps({"hand_D20": {str(f): mlp_eval(D, f, 0) for f in range(5)}}))
        print(f"hand done {time.time() - t0:.0f}s", flush=True)
    for seed in seeds:
        for obj in ["random", "ce", "supcon"]:
            for fold in range(5):
                run = f"mm_{obj}_f{fold}_s{seed}"
                op = OUT / f"{run}.json"
                if op.exists() or not (PRE / run / "enc_ok").exists():
                    continue
                t1 = time.time()
                T = np.load(PRE / run / "t.npy")
                sets = {"h": T.mean(1, dtype=np.float32),
                        "t_blk4": T.reshape(N, 4, 5, 128).mean(2, dtype=np.float32).reshape(N, -1),
                        "t_full": T.reshape(N, -1)}
                res = {k: mlp_eval(F, fold, seed) for k, F in sets.items()}
                op.write_text(json.dumps(res))
                print(f"{run} epochs={[v['epochs'] for v in res.values()]} {time.time() - t1:.0f}s "
                      f"(total {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
