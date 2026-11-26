"""Aggregate probe_results.json into results/summary.md with subject-bootstrap CIs and paired contrasts."""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent.parent / "results"
B = 4000


def boot_r2(sum_eb, sum_ep, rng):
    """sum_eb/sum_ep: (n_runs, n_subj). R2_wc of the seed-average, with subject bootstrap."""
    eb, ep = np.mean(sum_eb, 0), np.mean(sum_ep, 0)
    n = len(eb)
    idx = rng.integers(0, n, (B, n))
    r = 1 - ep[idx].sum(1) / eb[idx].sum(1)
    return 1 - ep.sum() / eb.sum(), np.percentile(r, [2.5, 97.5]), r


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    R = json.loads((RES / "probe_results.json").read_text())
    groups = defaultdict(list)
    for k, v in R.items():
        m = re.match(r"(csiL\d+|csi|mm)_(ce|supcon|random)_f(\d)_s(\d+)", k)
        if m:
            mod, obj, fold, seed = m.groups()
            for layer, r in v.items():
                groups[(mod, int(fold), obj, layer)].append(r)
        m = re.match(r"(csi|mm)_simple", k)
        if m:
            for layer, r in v.items():
                groups[(m.group(1), 4, "simple", layer)].append(r)
    rng = np.random.default_rng(0)
    lines = ["# Layer-1 readout summary", "",
             "R2_wc = class-conditional prediction gain over the training class-mean template, held-out subjects. "
             "CI = 95% subject bootstrap of the seed-averaged errors. swap = features from another held-out subject's "
             "recording of the same action. rec = recording-level R2_wc.", ""]
    boots = {}
    for mod in ["csi", "csiL4", "mm"]:
        folds = sorted({k[1] for k in groups if k[0] == mod})
        for fold in folds:
            lines += [f"## {mod.upper()} · fold {fold}", "",
                      "| condition | layer | seeds | R2_wc [95% CI] | rec | swap | R2_rf | acc_head | acc_lin |",
                      "|---|---|---|---|---|---|---|---|---|"]
            for obj in ["simple", "random", "ce", "supcon"]:
                for layer in ["h", "z"]:
                    rs = groups.get((mod, fold, obj, layer))
                    if not rs:
                        continue
                    est, ci, bs = boot_r2([r["sum_eb"] for r in rs], [r["sum_ep"] for r in rs], rng)
                    boots[(mod, fold, obj, layer)] = (rs, est)

                    def mean(k):
                        vals = [r[k] for r in rs if k in r]
                        return f"{np.mean(vals):.3f}" + (f"±{np.std(vals):.3f}" if len(vals) > 1 else "") if vals else "–"
                    lines.append(f"| {obj} | {layer} | {len(rs)} | {est:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {mean('R2_wc_rec')} | "
                                 f"{mean('R2_wc_swap')} | {mean('R2_rf')} | {mean('acc_head')} | {mean('acc_lin')} |")
            # paired contrasts (same subjects; bootstrap the difference)
            lines += ["", "| contrast | ΔR2_wc [95% CI] |", "|---|---|"]
            for (o1, l1), (o2, l2) in [(("supcon", "h"), ("ce", "h")), (("supcon", "z"), ("supcon", "h")),
                                       (("ce", "h"), ("random", "h")), (("ce", "h"), ("simple", "h"))]:
                a, b = groups.get((mod, fold, o1, l1)), groups.get((mod, fold, o2, l2))
                if not a or not b:
                    continue
                n = len(a[0]["sum_eb"])
                idx = rng.integers(0, n, (B, n))
                def r2(rs):
                    eb, ep = np.mean([r["sum_eb"] for r in rs], 0), np.mean([r["sum_ep"] for r in rs], 0)
                    return 1 - ep[idx].sum(1) / eb[idx].sum(1), 1 - ep.sum() / eb.sum()
                da, ea = r2(a)
                db, eb_ = r2(b)
                d = da - db
                lines.append(f"| {o1}·{l1} − {o2}·{l2} | {ea - eb_:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}] |")
            lines.append("")
    (RES / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
