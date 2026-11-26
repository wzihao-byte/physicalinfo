"""Plot Round 16 joint receiver prediction and the compression criterion."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROUND = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "16"
INK = "#162E37"
MUTED = "#4E626A"
GESTURES = (("clap", "Clap · reused", "#496B88", "s"),
            ("slide", "Slide · first scored", "#137568", "o"))
METHODS = (
    ("zero", "Zero trajectory"), ("template", "Training template"), ("mean", "Mean of open links"),
    ("ridge", "Ridge"), ("covariance", "Full covariance"), ("rank1", "PPCA · rank 1"),
    ("rank2", "PPCA · rank 2"), ("rank3", "PPCA · rank 3"), ("five_view_rank3", "5→1 PPCA · rank 3"),
)
RETENTION = (
    ("rank2_retention_zero", "Rank 2 / zero"), ("rank2_retention_template", "Rank 2 / template"),
    ("rank3_retention_zero", "Rank 3 / zero"), ("rank3_retention_template", "Rank 3 / template"),
)


def read_data(path):
    band = json.loads(path.read_text(encoding="utf-8"))["bands"]["60"]
    results = {}
    for gesture, *_ in GESTURES:
        group = band[gesture]
        error = np.asarray([[group[key][method] for method, _ in METHODS]
                            for key in ("rmse_hz", "worst_rmse_hz")], dtype=float)
        retention = np.asarray([
            [group["contrasts"][key]["estimate"], *group["contrasts"][key]["ci95"]]
            for key, _ in RETENTION
        ], dtype=float)
        gains = np.asarray([[item[f"rank{rank}_gain_vs_zero_by_held_hz2"] for item in group["by_layout"]]
                            for rank in (2, 3)], dtype=float)
        if gains.shape != (2, 20, 3) or not all(np.isfinite(v).all() for v in (error, retention, gains)):
            raise ValueError(f"Incomplete layout or error summaries for {gesture}.")
        if np.any(error < 0) or retention.shape != (4, 3) or np.any(retention[:, 1] > retention[:, 2]):
            raise ValueError(f"Invalid plot estimates or intervals for {gesture}.")
        results[gesture] = (error, retention, (gains > 0).all(axis=2).sum(axis=1), group["events"])
    return results


def axis(ax, labels, title, xlabel, *, hidden_labels=False):
    y = np.arange(len(labels))
    ax.set(yticks=y, yticklabels=labels, ylim=(len(labels) - 0.4, -0.6), xlabel=xlabel)
    ax.set_title(title, loc="left", pad=14)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.grid(axis="x", color="#E2E9EA", linewidth=0.8)
    ax.tick_params(axis="both", length=0, pad=6)
    if hidden_labels:
        ax.tick_params(axis="y", labelleft=False)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    return y


def padded(values, fraction=0.10):
    low, high = np.min(values), np.max(values)
    extra = max((high - low) * fraction, 0.02)
    return low - extra, high + extra


def plot(results_path, output):
    results = read_data(results_path)
    settings = {"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
                "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                "axes.titleweight": "bold", "axes.titlesize": 12}
    with plt.rc_context(settings):
        fig, (mean_ax, worst_ax, retain_ax) = plt.subplots(1, 3, figsize=(13.4, 5.75))
        fig.subplots_adjust(left=0.147, right=0.974, top=0.715, bottom=0.252, wspace=0.66)
        fig.text(0.041, 0.924, "Three open receivers, three held out", fontsize=22, weight="bold")
        fig.text(0.042, 0.873, "Widar3.0, Round 16  |  Room 1  |  Four-window trajectories  |  5–60 Hz",
                 fontsize=10.4, color=MUTED)
        handles = [
            Line2D([], [], color=color, marker=marker, linestyle="none", markersize=7.5,
                   label=f"{label} ({results[gesture][3]} events)")
            for gesture, label, color, marker in GESTURES
        ]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.036, 0.843),
                   ncol=2, frameon=False, fontsize=9.9, handletextpad=0.5, columnspacing=1.45)

        methods = [label for _, label in METHODS]
        rmse_rows = axis(mean_ax, methods, "A  All three hidden receivers", "Trajectory RMSE (Hz)")
        axis(worst_ax, methods, "B  Worst hidden receiver", "Mean worst-receiver RMSE (Hz)", hidden_labels=True)
        retention_rows = axis(retain_ax, [label for _, label in RETENTION], "C  Retained predictive gain",
                              "90% retention margin (Hz²)")
        retain_ax.axvline(0, color=MUTED, linewidth=0.95, linestyle=(0, (4, 3)), zorder=2)
        for idx, (gesture, _, color, marker) in enumerate(GESTURES):
            error, retention, _, _ = results[gesture]
            delta = (-0.14, 0.14)[idx]
            mean_ax.scatter(error[0], rmse_rows + delta, c=color, marker=marker, s=39, zorder=4)
            worst_ax.scatter(error[1], rmse_rows + delta, c=color, marker=marker, s=39, zorder=4)
            retain_ax.hlines(retention_rows + delta, retention[:, 1], retention[:, 2], color=color,
                             linewidth=1.55, zorder=3)
            retain_ax.scatter(retention[:, 0], retention_rows + delta, c=color, marker=marker, s=37, zorder=4)

        for metric, ax in enumerate((mean_ax, worst_ax)):
            ax.set_xlim(padded(np.concatenate([row[0][metric] for row in results.values()])))
        retain_ax.set_xlim(padded(np.concatenate([np.zeros(1)] + [row[1].ravel() for row in results.values()])))
        clap2, clap3 = results["clap"][2]
        slide2, slide3 = results["slide"][2]
        coverage = f"rank 2, Clap {clap2}/20 and Slide {slide2}/20   ·   rank 3, Clap {clap3}/20 and Slide {slide3}/20"
        fig.text(0.042, 0.113, f"Layouts with all three hidden receivers better than zero in point estimates   ·   {coverage}",
                 fontsize=9.8, weight="bold")
        fig.text(0.042, 0.073,
                 "Panel B averages each event/layout’s largest receiver RMSE. The 5→1 comparison uses extra receivers for each prediction.",
                 fontsize=9.1, color=MUTED)
        fig.text(0.042, 0.035,
                 "Panel C shows 95% participant-bootstrap intervals. Retention requires both intervals above zero and ridge better than both baselines.",
                 fontsize=9.1, color=MUTED)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=240, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROUND / "results.json")
    parser.add_argument("--out", type=Path, default=ROUND / "joint.png")
    args = parser.parse_args()
    plot(args.results, args.out)


if __name__ == "__main__":
    main()
