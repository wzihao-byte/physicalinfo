"""Limited non-linear readout check: 1-hidden-layer MLP (64 units) on the class-residual target.

Same template b(C) and metric R2_wc as probe.py. Early stopping on 2 held-out training subjects per
environment; fixed budget (200 epochs max, patience 15). Results -> results/probe_mlp.json.
"""
import json
import sys

import numpy as np
import torch
import torch.nn as nn

from pathlib import Path

from common import RUNS, fold_test_subjects, window_table

RES = Path(__file__).resolve().parent.parent / "results"


def targets():
    t = np.load(RES / "targets_sg5.npz")
    T = window_table()
    assert (t["subject"] == T["subject"]).all() and (t["start"] == T["start"]).all()
    return T, t["y"].astype(np.float64)


def mlp_r2wc(F, T, y, fold, seed=0):
    torch.manual_seed(seed)
    test = np.isin(T["subject"], fold_test_subjects(fold))
    subs_tr = np.unique(T["subject"][~test])
    rng = np.random.default_rng(seed)
    val_subs = np.concatenate([rng.choice(subs_tr[(subs_tr - 1) // 10 == e], 2, replace=False) for e in range(4)])
    val = np.isin(T["subject"], val_subs) & ~test
    fit = ~test & ~val
    lab = T["label"]
    b = np.array([y[~test][lab[~test] == c].mean() for c in range(27)])
    r = (y - b[lab]).astype(np.float32)
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    X = torch.tensor((F - mu) / sd, dtype=torch.float32, device="cuda")
    R = torch.tensor(r, device="cuda")
    net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Linear(64, 1)).cuda()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    fi, vi, ti = (torch.tensor(np.where(m)[0], device="cuda") for m in (fit, val, test))
    best, best_state, bad = np.inf, None, 0
    for ep in range(200):
        net.train()
        perm = fi[torch.randperm(len(fi), device="cuda")]
        for k in range(0, len(perm), 512):
            i = perm[k:k + 512]
            loss = ((net(X[i]).squeeze(1) - R[i]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = ((net(X[vi]).squeeze(1) - R[vi]) ** 2).mean().item()
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 15:
                break
    net.load_state_dict(best_state)
    with torch.no_grad():
        p = net(X[ti]).squeeze(1).cpu().numpy()
    te = test
    eb = (y[te] - b[lab[te]]) ** 2
    ep_ = (r[te] - p) ** 2
    return float(1 - ep_.sum() / eb.sum())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    T, y = targets()
    out = RES / "probe_mlp.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    names = sys.argv[1:] or sorted(p.name for p in RUNS.iterdir() if (p / "features.npz").exists() and "_f4_" in p.name or p.name.endswith("_simple"))
    for n in names:
        if n in res:
            continue
        f = np.load(RUNS / n / "features.npz")
        fold = int(n.split("_")[2][1:]) if n.count("_") >= 3 else 4
        res[n] = {layer: mlp_r2wc(f[layer], T, y, fold) for layer in ["h", "z"] if layer in f}
        print(n, json.dumps(res[n]), flush=True)
        out.write_text(json.dumps(res, indent=1))
