"""Main figure: class-conditional speed readout (R2_wc) per layer, pooled over 40 held-out subjects,
and the two key contrasts per fold + pooled, for mmWave and CSI. -> results/fig_main.png"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pooled import FOLDS, collect, per_subject
from probe import RES

B = 4000


def r2(eb, ep, idx=None):
    if idx is None:
        return 1 - ep.sum() / eb.sum()
    return 1 - ep[idx].sum(1) / eb[idx].sum(1)


def main():
    R = json.loads((RES / "probe_results.json").read_text())
    G = collect(R)
    rng = np.random.default_rng(1)
    idx = rng.integers(0, 40, (B, 40))
    conds = [("simple", "h", "hand-crafted"), ("random", "h", "random enc · h"), ("ce", "h", "CE · h"),
             ("supcon", "h", "CE+SupCon · h"), ("supcon", "z", "CE+SupCon · z")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.1, 1]})
    for row, (mod, title) in enumerate([("mm", "mmWave point cloud"), ("csi", "WiFi CSI amplitude")]):
        ax = axes[row, 0]
        data = {}
        for i, (o, l, name) in enumerate(conds):
            s, eb, ep = per_subject(G[(mod, o, l)], FOLDS)
            data[(o, l)] = (eb, ep)
            bs = r2(eb, ep, idx)
            est = r2(eb, ep)
            col = "C3" if (o, l) == ("supcon", "z") else ("C0" if o in ("ce", "supcon") else "0.5")
            ax.errorbar(est, i, xerr=[[est - np.percentile(bs, 2.5)], [np.percentile(bs, 97.5) - est]],
                        fmt="o", color=col, capsize=3)
        ax.set_yticks(range(len(conds)), [c[2] for c in conds])
        ax.axvline(0, color="0.7", lw=0.8)
        ax.invert_yaxis()
        ax.set_xlim(-0.05, 0.22)
        ax.set_xlabel("class-conditional speed gain R²_wc (40 held-out subjects)")
        ax.set_title(f"{title}: readout by layer")
        ax = axes[row, 1]
        for j, ((a, b), lab) in enumerate([((("supcon", "h"), ("ce", "h")), "SupCon·h − CE·h"),
                                           ((("supcon", "z"), ("supcon", "h")), "SupCon·z − SupCon·h")]):
            y0 = j * 7
            for k, f in enumerate(FOLDS):
                ca, cb = G[(mod,) + a][f], G[(mod,) + b][f]
                da = 1 - np.mean([r["sum_ep"] for r in ca], 0).sum() / np.mean([r["sum_eb"] for r in ca], 0).sum()
                db = 1 - np.mean([r["sum_ep"] for r in cb], 0).sum() / np.mean([r["sum_eb"] for r in cb], 0).sum()
                ax.plot(da - db, y0 + k, "o", color="0.6", ms=4)
            d = r2(*data[a], idx) - r2(*data[b], idx)
            est = r2(*data[a]) - r2(*data[b])
            ax.errorbar(est, y0 + 5.2, xerr=[[est - np.percentile(d, 2.5)], [np.percentile(d, 97.5) - est]],
                        fmt="D", color="C0" if j == 0 else "C3", capsize=3)
            ax.text(-0.205, y0 + 2.5, lab, fontsize=9, va="center")
        ax.set_yticks([0, 1, 2, 3, 4, 5.2, 7, 8, 9, 10, 11, 12.2],
                      ["f0", "f1", "f2", "f3", "f4", "pooled"] * 2, fontsize=8)
        ax.axvline(0, color="0.7", lw=0.8)
        ax.invert_yaxis()
        ax.set_xlim(-0.21, 0.1)
        ax.set_xlabel("ΔR²_wc (grey: per fold; diamond: pooled, 95% subject bootstrap)")
        ax.set_title(f"{title}: key contrasts")
    fig.suptitle("MM-Fi layer 1: SupCon does not reduce within-class speed readout in the encoder output; "
                 "the projection output does", fontsize=11)
    fig.savefig(RES / "fig_main.png", dpi=140)
    print("saved", RES / "fig_main.png")


if __name__ == "__main__":
    main()
