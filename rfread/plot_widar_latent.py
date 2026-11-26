"""Plot Round 15 held-out Doppler trajectories and paired controls."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROUND = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "15"
INK = "#162D36"
MUTED = "#51656D"
SCENARIOS = (("bands", 5, 6, "#486885", "s"), ("four_window", 4, 8, "#14776B", "o"))
METHODS = (("template", "Training template"), ("zero", "Zero trajectory"), ("mean", "Mean of open links"),
           ("ppca", "Selected PPCA"), ("ridge", "Ridge regression"),
           ("covariance", "Full covariance"))
CONTRASTS = (("vs_template", "vs. template"), ("vs_swap", "vs. repeat swap"),
             ("vs_shift", "vs. time shift"), ("retention_margin", "90% retention margin"))


def style_axis(ax, labels, xlabel):
    y = np.arange(len(labels))
    ax.set(yticks=y, yticklabels=labels, ylim=(len(labels) - 0.4, -0.6), xlabel=xlabel)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="x", color="#E0E7E8", linewidth=0.8)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    return y


def padded_range(values, fraction):
    low, high = np.min(values), np.max(values)
    pad = max((high - low) * fraction, 0.02)
    return low - pad, high + pad


def load_data(results):
    data = json.loads(results.read_text(encoding="utf-8"))
    details = {}
    for name, _, expected_people, *_ in SCENARIOS:
        band = data[name]["60"]
        rank = int(band["selected_rank"])
        if rank not in (1, 2, 3) or rank != band["selected_rank"]:
            raise ValueError(f"Unexpected selected rank: {band['selected_rank']}")
        summary = band["clap"]
        if len(summary["contrasts"]["vs_template"]["by_person"]) != expected_people:
            raise ValueError(f"Unexpected number of Clap test participants in {name}.")
        keys = [f"rank{rank}" if key == "ppca" else key for key, _ in METHODS]
        errors = np.asarray([summary["rmse_hz"][key] for key in keys], dtype=float)
        intervals = np.asarray([[summary["contrasts"][key]["gain_hz2"],
                                 *summary["contrasts"][key]["ci95_hz2"]]
                                for key, _ in CONTRASTS], dtype=float)
        if (intervals.shape != (len(CONTRASTS), 3) or not np.isfinite(intervals).all()
                or np.any(intervals[:, 1] > intervals[:, 2])
                or not np.isfinite(errors).all() or np.any(errors < 0)):
            raise ValueError(f"Invalid Round 15 summary for {name}")
        details[name] = (errors, intervals, rank, summary["events"])
    return details


def plot(results, output):
    details = load_data(results)
    settings = {"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
                "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                "axes.titleweight": "bold", "axes.titlesize": 12}
    with plt.rc_context(settings):
        fig, (left, right) = plt.subplots(1, 2, figsize=(12.1, 4.95))
        fig.subplots_adjust(left=0.165, right=0.966, top=0.665, bottom=0.22, wspace=0.69)
        fig.text(0.044, 0.921, "Held-out Doppler RMS trajectories for Clap", fontsize=21, weight="bold")
        fig.text(0.045, 0.864, "Widar3.0, Round 15  |  New gesture in Room 1  |  5–60 Hz primary band",
                 color=MUTED, fontsize=10.4)
        ranks = {row[2] for row in details.values()}
        markers = [
            Line2D([], [], color=color, marker=mark, linestyle="none", markersize=7.7,
                   label=f"{windows} windows · {people} people · {details[name][3]} events"
                         + (f" · rank {details[name][2]}" if len(ranks) > 1 else ""))
            for name, windows, people, color, mark in SCENARIOS
        ]
        fig.legend(handles=markers, loc="upper left", bbox_to_anchor=(0.039, 0.832), ncol=2,
                   frameon=False, fontsize=9.8, handletextpad=0.5, columnspacing=1.45)

        labels = [f"PPCA · rank {next(iter(ranks))}" if key == "ppca" and len(ranks) == 1 else label
                  for key, label in METHODS]
        rows_left = style_axis(left, labels, "Held-out trajectory RMSE (Hz)")
        rows_right = style_axis(right, [label for _, label in CONTRASTS], "Paired MSE gain (Hz²)")
        left.set_title("A  Prediction error", loc="left", pad=16)
        right.set_title("B  Aligned PPCA vs. controls", loc="left", pad=16)
        right.axvline(0, color=MUTED, linewidth=0.95, linestyle=(0, (4, 3)), zorder=2)
        for index, (name, _, _, color, mark) in enumerate(SCENARIOS):
            errors, intervals, _, _ = details[name]
            offset = (-0.14, 0.14)[index]
            left.scatter(errors, rows_left + offset, color=color, marker=mark, s=45, zorder=4)
            right.hlines(rows_right + offset, intervals[:, 1], intervals[:, 2], color=color,
                         linewidth=1.6, zorder=3)
            right.scatter(intervals[:, 0], rows_right + offset, color=color, marker=mark, s=39, zorder=4)
        left.set_xlim(padded_range(np.concatenate([row[0] for row in details.values()]), 0.10))
        limits = np.concatenate([np.zeros(1)] + [row[1].ravel() for row in details.values()])
        right.set_xlim(padded_range(limits, 0.075))
        fig.text(0.045, 0.075, "Each scenario scores deviations from its own event mean. Time support and eligible cohorts differ.",
                 fontsize=9.0, color=MUTED)
        fig.text(0.045, 0.033, "Positive paired gains favor aligned PPCA. Bars show 95% participant-bootstrap intervals.",
                 fontsize=9.0, color=MUTED)

        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=240, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROUND / "results.json")
    parser.add_argument("--out", type=Path, default=ROUND / "latent.png")
    args = parser.parse_args()
    plot(args.results, args.out)


if __name__ == "__main__":
    main()
