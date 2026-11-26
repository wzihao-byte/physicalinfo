"""Pooled layer-1 analysis over all folds: every subject is held out exactly once (5 folds x 8 subjects).

Per condition, errors are averaged over seeds within a fold, then per-subject sums are concatenated
across folds. R2_wc = 1 - sum(ep) / sum(eb) over all held-out subjects; CI = subject bootstrap (B = 4000).
Paired contrasts resample the same subjects for both conditions. Also: per-fold estimates and a per-
environment breakdown (10 subjects per environment). Hand-crafted features are probed per fold here.
Writes results/pooled.md.
"""
import json
import re
import sys
from collections import defaultdict

import numpy as np

from common import RUNS
from probe import RES, probe, targets

B = 4000
FOLDS = [0, 1, 2, 3, 4]


def ensure_simple(R, T, y):
    changed = False
    for mod in ["csi", "mm"]:
        F = None
        for fold in FOLDS:
            key = f"{mod}_simple_f{fold}"
            if key in R:
                continue
            if fold == 4 and f"{mod}_simple" in R:
                R[key] = R[f"{mod}_simple"]
                continue
            if F is None:
                F = np.load(RUNS / f"{mod}_simple" / "features.npz")["h"]
            R[key] = {"h": probe(F, T, y, fold)}
            print("probed", key, round(R[key]["h"]["R2_wc"], 3), flush=True)
            changed = True
    return changed


def collect(R):
    G = defaultdict(lambda: defaultdict(list))  # (mod,obj,layer) -> fold -> [run results]
    for k, v in R.items():
        m = re.match(r"(csiL\d+|csi|mm)_(ce|supcon|random)_f(\d)_s(\d+)$", k)
        if m:
            mod, obj, fold, _ = m.groups()
        else:
            m = re.match(r"(csi|mm)_simple_f(\d)$", k)
            if not m:
                continue
            mod, fold = m.groups()
            obj = "simple"
        for layer, r in v.items():
            G[(mod, obj, layer)][int(fold)].append(r)
    return G


def per_subject(cond, folds):
    """Seed-averaged per-subject error sums concatenated over folds -> subj, eb, ep."""
    subj, eb, ep = [], [], []
    for f in folds:
        rs = cond[f]
        subj += rs[0]["subj"]
        eb += list(np.mean([r["sum_eb"] for r in rs], 0))
        ep += list(np.mean([r["sum_ep"] for r in rs], 0))
    return np.array(subj), np.array(eb), np.array(ep)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    store = RES / "probe_results.json"
    R = json.loads(store.read_text())
    T, y = targets()
    if ensure_simple(R, T, y):
        cur = json.loads(store.read_text())
        cur.update({k: v for k, v in R.items() if k not in cur})
        store.write_text(json.dumps(cur, indent=1))
        R = cur
    G = collect(R)
    rng = np.random.default_rng(0)
    L = ["# Layer-1 pooled results (all folds)", "",
         "R2_wc = class-conditional prediction gain over the training class-mean template on held-out subjects; "
         "each subject is held out once. CI = 95% subject bootstrap. Folds column lists the per-fold estimate.", ""]
    for mod in ["csi", "mm", "csiL4"]:
        conds = {(o, l): G[(mod, o, l)] for o in ["simple", "random", "ce", "supcon"] for l in ["h", "z"] if G.get((mod, o, l))}
        if not conds:
            continue
        common = sorted(set.intersection(*[set(c.keys()) for c in conds.values()]))
        if mod != "csiL4":
            common = [f for f in common if f in FOLDS]
        n_subj = 8 * len(common)
        L += [f"## {mod.upper()} · folds {common} · {n_subj} held-out subjects", "",
              "| condition | layer | R2_wc [95% CI] | per fold | rec | swap | R2_rf | acc_head | acc_lin |",
              "|---|---|---|---|---|---|---|---|---|"]
        idx = rng.integers(0, n_subj, (B, n_subj))
        cache = {}
        for (o, l), c in conds.items():
            s, eb, ep = per_subject(c, common)
            cache[(o, l)] = (s, eb, ep)
            est = 1 - ep.sum() / eb.sum()
            bs = 1 - ep[idx].sum(1) / eb[idx].sum(1)
            pf = " ".join(f"{1 - np.mean([r['sum_ep'] for r in c[f]], 0).sum() / np.mean([r['sum_eb'] for r in c[f]], 0).sum():.3f}" for f in common)

            def m(k):
                v = [r[k] for f in common for r in c[f] if k in r]
                return f"{np.mean(v):.3f}" if v else "–"
            L.append(f"| {o} | {l} | {est:.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}] | {pf} | "
                     f"{m('R2_wc_rec')} | {m('R2_wc_swap')} | {m('R2_rf')} | {m('acc_head')} | {m('acc_lin')} |")
        L += ["", "| contrast | ΔR2_wc [95% CI] | per fold |", "|---|---|---|"]
        for a, b in [(("supcon", "h"), ("ce", "h")), (("supcon", "z"), ("supcon", "h")), (("supcon", "z"), ("ce", "h")),
                     (("ce", "h"), ("random", "h")), (("supcon", "h"), ("random", "h")), (("ce", "h"), ("simple", "h")),
                     (("random", "h"), ("simple", "h"))]:
            if a not in cache or b not in cache:
                continue
            (sa, eba, epa), (sb, ebb, epb) = cache[a], cache[b]
            assert (sa == sb).all()
            d = (1 - epa[idx].sum(1) / eba[idx].sum(1)) - (1 - epb[idx].sum(1) / ebb[idx].sum(1))
            est = (1 - epa.sum() / eba.sum()) - (1 - epb.sum() / ebb.sum())
            pf = []
            for f in common:
                ra = 1 - np.mean([r['sum_ep'] for r in conds[a][f]], 0).sum() / np.mean([r['sum_eb'] for r in conds[a][f]], 0).sum()
                rb = 1 - np.mean([r['sum_ep'] for r in conds[b][f]], 0).sum() / np.mean([r['sum_eb'] for r in conds[b][f]], 0).sum()
                pf.append(f"{ra - rb:+.3f}")
            L.append(f"| {a[0]}·{a[1]} − {b[0]}·{b[1]} | {est:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}] | {' '.join(pf)} |")
        # per-environment breakdown
        if mod in ["mm", "csi"] and len(common) == 5:
            L += ["", "| environment | " + " | ".join(f"{o}·{l}" for (o, l) in cache) + " | supcon·h − ce·h | supcon·z − supcon·h |",
                  "|---|" + "---|" * (len(cache) + 2)]
            for e in range(1, 5):
                row = []
                vals = {}
                for key, (s, eb, ep) in cache.items():
                    msk = (s - 1) // 10 + 1 == e
                    vals[key] = 1 - ep[msk].sum() / eb[msk].sum()
                    row.append(f"{vals[key]:.3f}")
                d1 = vals.get(("supcon", "h"), np.nan) - vals.get(("ce", "h"), np.nan)
                d2 = vals.get(("supcon", "z"), np.nan) - vals.get(("supcon", "h"), np.nan)
                L.append(f"| E0{e} | " + " | ".join(row) + f" | {d1:+.3f} | {d2:+.3f} |")
        L.append("")
    (RES / "pooled.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
