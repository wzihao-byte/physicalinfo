"""Frozen-feature readout of the class-conditional motion target.

For every run directory (features.npz) and every exported layer (h, z):
  template b(C)       : training-set class mean of y (MSE-optimal constant per class)
  conditional p(C,Z)  : b(C) + ridge(Z -> y - b(C)); alpha by GroupKFold over training subjects
  R2_wc               : 1 - MSE[p] / MSE[b] on held-out subjects  (class-conditional prediction gain)
  R2_wc_rec           : same after averaging y, p, b per recording (subject x action)
  R2_wc_swap          : p computed from the features of another held-out subject's recording of the same action
                        (window index aligned); breaks event correspondence, keeps class
  R2_rf               : ridge(Z -> y) without class information (ordinary R2 on held-out subjects)
  acc_head / acc_lin  : HAR accuracy of the trained head / of a logistic probe on the layer
Per-subject error sums are stored so that conditions can be compared with a subject bootstrap.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from common import NWIN, RUNS, fold_test_subjects, window_table

RES = Path(__file__).resolve().parent.parent / "results"
ALPHAS = np.logspace(-1, 4, 11)


def targets():
    t = np.load(RES / "targets_sg5.npz")
    T = window_table()
    assert (t["subject"] == T["subject"]).all() and (t["label"] == T["label"]).all() and (t["start"] == T["start"]).all()
    return T, t["y"].astype(np.float64)


def ridge_cv(X, r, groups):
    best, best_a = np.inf, ALPHAS[0]
    for a in ALPHAS:
        err = 0.0
        for itr, iva in GroupKFold(4).split(X, r, groups):
            m = Ridge(alpha=a).fit(X[itr], r[itr])
            err += ((m.predict(X[iva]) - r[iva]) ** 2).sum()
        if err < best:
            best, best_a = err, a
    return Ridge(alpha=best_a).fit(X, r), best_a


def swap_index(T, test_idx, rng):
    """For each held-out window, the window with the same action and index in a different held-out subject."""
    subj = T["subject"][test_idx]
    lab = T["label"][test_idx]
    seq = T["seq"][test_idx]
    k = test_idx % NWIN
    subs = np.unique(subj)
    perm = {}
    for s in subs:
        others = subs[subs != s]
        perm[s] = rng.choice(others)
    out = np.empty_like(test_idx)
    lookup = {(T["subject"][i], T["label"][i], i % NWIN): i for i in test_idx}
    for j, i in enumerate(test_idx):
        out[j] = lookup[(perm[subj[j]], lab[j], k[j])]
    return out


def probe(F, T, y, fold, logits=None, seed=0, do_acc=True):
    test = np.isin(T["subject"], fold_test_subjects(fold))
    tr, te = np.where(~test)[0], np.where(test)[0]
    lab = T["label"]
    sc = StandardScaler().fit(F[tr])
    X = sc.transform(F).astype(np.float64)
    b = np.array([y[tr][lab[tr] == c].mean() for c in range(27)])
    res = y - b[lab]
    m_res, a_res = ridge_cv(X[tr], res[tr], T["subject"][tr])
    p = b[lab[te]] + m_res.predict(X[te])
    eb, ep = (y[te] - b[lab[te]]) ** 2, (y[te] - p) ** 2
    out = {"alpha_res": float(a_res), "R2_wc": float(1 - ep.sum() / eb.sum())}
    # recording level
    key = T["seq"][te]
    ks, inv = np.unique(key, return_inverse=True)
    ybar = np.bincount(inv, y[te]) / np.bincount(inv)
    pbar = np.bincount(inv, p) / np.bincount(inv)
    bbar = np.bincount(inv, b[lab[te]]) / np.bincount(inv)
    out["R2_wc_rec"] = float(1 - ((ybar - pbar) ** 2).sum() / ((ybar - bbar) ** 2).sum())
    # swap control (mean over 5 random pairings)
    rng = np.random.default_rng(seed)
    sw = []
    for _ in range(5):
        j = swap_index(T, te, rng)
        ps = b[lab[te]] + m_res.predict(X[j])
        sw.append(1 - ((y[te] - ps) ** 2).sum() / eb.sum())
    out["R2_wc_swap"] = float(np.mean(sw))
    # unconditional
    m_rf, _ = ridge_cv(X[tr], y[tr], T["subject"][tr])
    prf = m_rf.predict(X[te])
    out["R2_rf"] = float(1 - ((y[te] - prf) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum())
    out["R2_template"] = float(1 - eb.sum() / ((y[te] - y[te].mean()) ** 2).sum())
    if logits is not None:
        out["acc_head"] = float((logits[te].argmax(1) == lab[te]).mean())
    if do_acc:
        rs = np.random.default_rng(seed).choice(tr, 15000, replace=False)
        clf = LogisticRegression(max_iter=300, C=1.0).fit(X[rs], lab[rs])
        out["acc_lin"] = float((clf.predict(X[te]) == lab[te]).mean())
    subs = np.unique(T["subject"][te])
    out["subj"] = subs.tolist()
    out["sum_eb"] = [float(eb[T["subject"][te] == s].sum()) for s in subs]
    out["sum_ep"] = [float(ep[T["subject"][te] == s].sum()) for s in subs]
    return out


def run_dir(d, T, y):
    name = d.name
    parts = name.split("_")
    fold = int(parts[2][1:]) if len(parts) > 2 else 4
    f = np.load(d / "features.npz")
    res = {}
    for layer in ["h", "z"]:
        if layer in f:
            res[layer] = probe(f[layer], T, y, fold, f["logits"] if "logits" in f and layer == "h" else None)
    return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    T, y = targets()
    store = RES / "probe_results.json"
    allres = json.loads(store.read_text()) if store.exists() else {}
    names = sys.argv[1:]
    dirs = [RUNS / n for n in names] if names else sorted(p for p in RUNS.iterdir() if (p / "features.npz").exists())
    for d in dirs:
        key = d.name
        if key in allres and not names:
            continue
        allres[key] = run_dir(d, T, y)
        for layer, r in allres[key].items():
            print(f"{key:24s} {layer}: R2_wc={r['R2_wc']:.3f} rec={r['R2_wc_rec']:.3f} swap={r['R2_wc_swap']:.3f} "
                  f"R2_rf={r['R2_rf']:.3f} tmpl={r['R2_template']:.3f} acc_lin={r.get('acc_lin', float('nan')):.3f} "
                  f"acc_head={r.get('acc_head', float('nan')):.3f}", flush=True)
        # merge-on-write: another probe process may have added keys meanwhile
        cur = json.loads(store.read_text()) if store.exists() else {}
        cur[key] = allres[key]
        allres.update(cur)
        tmp = store.with_suffix(".tmp")
        tmp.write_text(json.dumps(allres, indent=1))
        tmp.replace(store)
