"""Split the class-conditional readout into between-recording and within-recording parts (linear ridge).

For held-out windows grouped by recording r (subject x action), with template b(C) constant within r:
  total error  sum (y - p)^2 = sum_r n_r (ybar_r - pbar_r)^2 + sum ((y - ybar_r) - (p - pbar_r))^2
  baseline     sum (y - b)^2 = sum_r n_r (ybar_r - b)^2     + sum (y - ybar_r)^2
  R2_between = 1 - between(p) / between(b)   : does the readout tell which recording was faster on average?
  R2_within  = 1 - within(p)  / within(b)    : does it follow speed changes inside one recording?
               (the within baseline predicts no fluctuation, i.e. the recording mean)
The ridge is refit with the alpha that probe.py selected, so predictions match probe.py exactly.
Per-subject sums are stored -> pooled over folds with a subject bootstrap. Writes results/decompose.md/.json.
"""
import json
import re
import sys
from collections import defaultdict

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from common import RUNS, fold_test_subjects
from probe import RES, targets

B = 4000
FOLDS = [0, 1, 2, 3, 4]


def parts(y, p, b, seq, subj):
    """Per-subject sums of the four error components."""
    ks, inv = np.unique(seq, return_inverse=True)
    n = np.bincount(inv)
    ybar = (np.bincount(inv, y) / n)[inv]
    pbar = (np.bincount(inv, p) / n)[inv]
    comp = {"btw_p": (ybar - pbar) ** 2, "btw_b": (ybar - b) ** 2,
            "win_p": ((y - ybar) - (p - pbar)) ** 2, "win_b": (y - ybar) ** 2}
    subs = np.unique(subj)
    return {"subj": subs.tolist(), **{k: [float(v[subj == s].sum()) for s in subs] for k, v in comp.items()}}


def run(F, T, y, fold, alpha):
    test = np.isin(T["subject"], fold_test_subjects(fold))
    tr, te = np.where(~test)[0], np.where(test)[0]
    lab = T["label"]
    X = StandardScaler().fit(F[tr]).transform(F)
    b = np.array([y[tr][lab[tr] == c].mean() for c in range(27)])
    m = Ridge(alpha=alpha).fit(X[tr], (y - b[lab])[tr])
    p = b[lab[te]] + m.predict(X[te])
    return parts(y[te], p, b[lab[te]], T["seq"][te], T["subject"][te])


def within_probe(F, T, y, fold):
    """Dedicated within-recording readout: target y - ybar_rec, features X - Xbar_rec (each recording centred
    with its own RF windows only; no labels of test recordings used). Alpha by GroupKFold over training subjects.
    Returns per-subject sums of error and of the no-fluctuation baseline."""
    from probe import ridge_cv
    test = np.isin(T["subject"], fold_test_subjects(fold))
    seq = T["seq"]
    ks, inv = np.unique(seq, return_inverse=True)
    n = np.bincount(inv)
    Xc = F - (np.stack([np.bincount(inv, F[:, j]) for j in range(F.shape[1])], 1) / n[:, None])[inv]
    yc = y - (np.bincount(inv, y) / n)[inv]
    tr, te = np.where(~test)[0], np.where(test)[0]
    X = StandardScaler().fit(Xc[tr]).transform(Xc)
    m, a = ridge_cv(X[tr], yc[tr], T["subject"][tr])
    e = (yc[te] - m.predict(X[te])) ** 2
    e0 = yc[te] ** 2
    subj = T["subject"][te]
    subs = np.unique(subj)
    return {"subj": subs.tolist(), "alpha": float(a), "e": [float(e[subj == s].sum()) for s in subs],
            "e0": [float(e0[subj == s].sum()) for s in subs]}


def r2(d, k, idx=None):
    p, bb = np.asarray(d[f"{k}_p"]), np.asarray(d[f"{k}_b"])
    if idx is None:
        return 1 - p.sum() / bb.sum()
    return 1 - p[idx].sum(1) / bb[idx].sum(1)


def pool(entries):
    """entries: fold -> [per-run dicts]; seed-average within fold, concatenate folds."""
    out = defaultdict(list)
    for f in FOLDS:
        rs = entries[f]
        out["subj"] += rs[0]["subj"]
        for k in ["btw_p", "btw_b", "win_p", "win_b"]:
            out[k] += list(np.mean([r[k] for r in rs], 0))
    return {k: np.asarray(v) for k, v in out.items()}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    T, y = targets()
    P = json.loads((RES / "probe_results.json").read_text())
    store = RES / "decompose.json"
    D = json.loads(store.read_text()) if store.exists() else {}
    for key, v in P.items():
        m = re.match(r"(csi|mm)_(ce|supcon|random)_f(\d)_s(\d+)$", key) or re.match(r"(csi|mm)_(simple)_f(\d)$", key)
        if not m or key in D:
            continue
        fold = int(m.group(3))
        src = RUNS / (key if m.group(2) != "simple" else f"{m.group(1)}_simple") / "features.npz"
        f = np.load(src)
        D[key] = {layer: run(f[layer], T, y, fold, v[layer]["alpha_res"]) for layer in v}
    store.write_text(json.dumps(D))
    G = defaultdict(lambda: defaultdict(list))
    for key, v in D.items():
        m = re.match(r"(csi|mm)_(ce|supcon|random)_f(\d)_s(\d+)$", key) or re.match(r"(csi|mm)_(simple)_f(\d)$", key)
        for layer, d in v.items():
            G[(m.group(1), m.group(2), layer)][int(m.group(3))].append(d)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 40, (B, 40))
    L = ["# Between- vs within-recording readout (linear ridge, 40 held-out subjects)", "",
         "R2_between: which recording of an action was faster on average. R2_within: speed changes inside one "
         "recording (baseline = no fluctuation). share_between: fraction of the template's within-class error that "
         "is between recordings.", ""]
    for mod in ["mm", "csi"]:
        conds = [(o, l) for o in ["simple", "random", "ce", "supcon"] for l in ["h", "z"] if (mod, o, l) in G]
        pooled = {c: pool(G[(mod,) + c]) for c in conds}
        d0 = pooled[conds[0]]
        share = d0["btw_b"].sum() / (d0["btw_b"].sum() + d0["win_b"].sum())
        L += [f"## {mod.upper()} (share_between = {share:.3f})", "",
              "| condition | layer | R2_wc | R2_between [95% CI] | R2_within [95% CI] |", "|---|---|---|---|---|"]
        for c in conds:
            d = pooled[c]
            tot = 1 - (d["btw_p"].sum() + d["win_p"].sum()) / (d["btw_b"].sum() + d["win_b"].sum())
            cells = []
            for k in ["btw", "win"]:
                bs = r2(d, k, idx)
                cells.append(f"{r2(d, k):.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
            L.append(f"| {c[0]} | {c[1]} | {tot:.3f} | {cells[0]} | {cells[1]} |")
        L += ["", "| contrast | ΔR2_wc | of which between-recording | of which within-recording | ΔR2_within [95% CI] |",
              "|---|---|---|---|---|"]
        for a, b in [(("supcon", "h"), ("ce", "h")), (("supcon", "z"), ("supcon", "h")), (("ce", "h"), ("random", "h"))]:
            if a not in pooled or b not in pooled:
                continue
            da, db = pooled[a], pooled[b]
            assert (da["subj"] == db["subj"]).all()
            E = da["btw_b"].sum() + da["win_b"].sum()
            dbtw = (db["btw_p"].sum() - da["btw_p"].sum()) / E
            dwin = (db["win_p"].sum() - da["win_p"].sum()) / E
            bw = r2(da, "win", idx) - r2(db, "win", idx)
            L.append(f"| {a[0]}·{a[1]} − {b[0]}·{b[1]} | {dbtw + dwin:+.3f} | {dbtw:+.3f} | {dwin:+.3f} | "
                     f"{r2(da, 'win') - r2(db, 'win'):+.3f} [{np.percentile(bw, 2.5):+.3f}, {np.percentile(bw, 97.5):+.3f}] |")
        L.append("")
    # dedicated within-recording probe
    wstore = RES / "within_probe.json"
    Wd = json.loads(wstore.read_text()) if wstore.exists() else {}
    for key in D:
        m = re.match(r"(csi|mm)_(ce|supcon|random)_f(\d)_s(\d+)$", key) or re.match(r"(csi|mm)_(simple)_f(\d)$", key)
        if key in Wd:
            continue
        src = RUNS / (key if m.group(2) != "simple" else f"{m.group(1)}_simple") / "features.npz"
        f = np.load(src)
        Wd[key] = {layer: within_probe(f[layer], T, y, int(m.group(3))) for layer in D[key]}
        wstore.write_text(json.dumps(Wd))
    GW = defaultdict(lambda: defaultdict(list))
    for key, v in Wd.items():
        m = re.match(r"(csi|mm)_(ce|supcon|random)_f(\d)_s(\d+)$", key) or re.match(r"(csi|mm)_(simple)_f(\d)$", key)
        for layer, d in v.items():
            GW[(m.group(1), m.group(2), layer)][int(m.group(3))].append(d)
    L += ["# Dedicated within-recording probe (target and features centred per recording; linear ridge)", ""]
    for mod in ["mm", "csi"]:
        conds = [(o, l) for o in ["simple", "random", "ce", "supcon"] for l in ["h", "z"] if (mod, o, l) in GW]
        pw = {}
        for c in conds:
            e, e0 = [], []
            for f in FOLDS:
                e += list(np.mean([r["e"] for r in GW[(mod,) + c][f]], 0))
                e0 += list(np.mean([r["e0"] for r in GW[(mod,) + c][f]], 0))
            pw[c] = (np.asarray(e), np.asarray(e0))
        L += [f"## {mod.upper()}", "", "| condition | layer | R2_within_probe [95% CI] |", "|---|---|---|"]
        for c in conds:
            e, e0 = pw[c]
            bs = 1 - e[idx].sum(1) / e0[idx].sum(1)
            L.append(f"| {c[0]} | {c[1]} | {1 - e.sum() / e0.sum():.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}] |")
        L += ["", "| contrast | ΔR2_within_probe [95% CI] |", "|---|---|"]
        for a, b in [(("supcon", "h"), ("ce", "h")), (("supcon", "z"), ("supcon", "h")), (("ce", "h"), ("random", "h")),
                     (("random", "h"), ("simple", "h"))]:
            if a in pw and b in pw:
                (ea, e0a), (eb_, e0b) = pw[a], pw[b]
                d = (1 - ea[idx].sum(1) / e0a[idx].sum(1)) - (1 - eb_[idx].sum(1) / e0b[idx].sum(1))
                est = (1 - ea.sum() / e0a.sum()) - (1 - eb_.sum() / e0b.sum())
                L.append(f"| {a[0]}·{a[1]} − {b[0]}·{b[1]} | {est:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}] |")
        L.append("")
    (RES / "decompose.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
