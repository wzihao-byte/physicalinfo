"""Plot archived CSRR ethanol-fraction results for round 55."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


ROUND_DIR = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "55"
INK = "#243444"
MUTED = "#566b7c"
CORRECTED = "#176b84"
POINT = "#a85a27"
RAW = "#677988"
CONTROL = "#728396"
ERROR_GATE = 0.10
VALUE_BACKGROUND = {"facecolor": "white", "edgecolor": "none", "pad": 1}


def score_rows(ax, scores, rows, *, xmax, step, digits):
    for y, (key, label, color, marker) in enumerate(rows):
        value = scores[key]
        ax.hlines(y, 0, value, color=color, alpha=0.26, lw=2)
        ax.scatter(value, y, color=color, marker=marker, s=43, zorder=3)
        ax.annotate(f"{value:.{digits}f}", (value, y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=color, bbox=VALUE_BACKGROUND)

    ax.set_yticks(range(len(rows)), [label for _, label, _, _ in rows])
    ax.set(xlim=(0, xmax), ylim=(len(rows) - 0.55, -0.55))
    ax.xaxis.set_major_locator(MultipleLocator(step))


def overall_panel(ax, joint):
    rows = (
        ("baseline_subtracted", "Empty-corrected spectrum", CORRECTED, "o"),
        ("point_amplitude", "Single-point amplitude", POINT, "D"),
        ("wrong_baseline", "Wrong empty reference", CONTROL, "s"),
        ("no_rf", "No RF", CONTROL, "s"),
        ("raw_full", "Raw spectrum", RAW, "o"),
        ("within_day_mispaired", "Same-day wrong mixture", CONTROL, "s"),
    )
    score_rows(ax, joint["joint_macro_mae"], rows, xmax=0.248, step=0.05, digits=3)
    ax.axvline(ERROR_GATE, color=CORRECTED, linestyle=":", lw=1.25, alpha=0.75)


def days_panel(ax, joint, strict):
    days = sorted(joint["by_day"])
    scores = [joint["by_day"][day] for day in days]
    day_positions = list(range(len(days)))
    raw = [row["raw_full"] for row in scores]
    corrected = [row["baseline_subtracted"] for row in scores]
    point = [row["point_amplitude"] for row in scores]
    labels = [datetime.strptime(day, "%Y%m%d").strftime("%b %d") +
              ("*" if day not in strict["by_day"] else "") for day in days]

    ax.hlines(day_positions, raw, corrected, color="#a8b5bf", lw=2)
    ax.scatter(raw, day_positions, s=45, marker="o", facecolors="white", edgecolors=RAW,
               linewidths=1.25, label="Raw", zorder=3)
    ax.scatter(corrected, day_positions, s=43, marker="o", color=CORRECTED,
               label="Empty-corrected", zorder=4)
    ax.scatter(point, [pos + 0.19 for pos in day_positions], s=36, marker="D", color=POINT,
               label="Single point", zorder=4)

    for y, value in enumerate(raw):
        ax.annotate(f"{value:.3f}", (value, y), xytext=(-6, 11), textcoords="offset points",
                    ha="right", va="center", fontsize=8, color=RAW, bbox=VALUE_BACKGROUND)
    for y, value in enumerate(corrected):
        ax.annotate(f"{value:.3f}", (value, y), xytext=(5, 11), textcoords="offset points",
                    va="center", fontsize=8, color=CORRECTED, bbox=VALUE_BACKGROUND)
    ax.axvline(joint["joint_macro_mae"]["no_rf"], color=CONTROL, linestyle=":", lw=1.15)
    ax.text(joint["joint_macro_mae"]["no_rf"] + 0.008, len(days) - 0.56, "No RF",
            ha="left", va="bottom", color=CONTROL, fontsize=8)
    ax.set_yticks(day_positions, labels)
    ax.set(xlim=(0, 0.386), ylim=(len(days) - 0.45, -0.48))
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.legend(loc="lower left", bbox_to_anchor=(-0.018, 1.020), frameon=False,
              ncols=3, handletextpad=0.28, columnspacing=0.82, fontsize=8)


def strict_panel(ax, strict):
    rows = (
        ("baseline_subtracted", "Empty-corrected", CORRECTED, "o"),
        ("no_rf", "No RF", CONTROL, "s"),
        ("within_day_mispaired", "Wrong mixture", CONTROL, "s"),
        ("raw_full", "Raw", RAW, "o"),
    )
    score_rows(ax, strict["joint_macro_mae"], rows, xmax=0.571, step=0.1, digits=4)
    ax.axvline(ERROR_GATE, color=CORRECTED, linestyle=":", lw=1.25, alpha=0.75)


def plot(round_dir: Path, output: Path) -> None:
    results = json.loads((round_dir / "results.json").read_text(encoding="utf-8"))
    trials = json.loads((round_dir / "trials.json").read_text(encoding="utf-8"))
    joint, strict = results["joint"], results["strict_dates"]
    joint_days = Counter(row["day"] for row in trials["rows"])
    strict_days = Counter(row["day"] for row in trials["strict_date_rows"])
    if set(joint_days) != set(joint["by_day"]) or joint_days.total() != results["scored_trials"]:
        raise ValueError("Main trial coverage differs from the results archive")
    if set(strict_days) != set(strict["by_day"]) or strict_days.total() != results["strict_date_trials"]:
        raise ValueError("Strict date coverage differs from the results archive")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#a1afba",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.axisbelow": True,
        "grid.color": "#e7ebee",
        "grid.linewidth": 0.6,
    })

    fig = plt.figure(figsize=(13.9, 4.9), facecolor="white")
    grid = fig.add_gridspec(1, 3, width_ratios=(1, 1.35, 1),
                           left=0.152, right=0.98, bottom=0.238, top=0.723, wspace=0.41)
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    fig.text(0.057, 0.928, "Empty-fixture correction lowers ethanol error on one of three dates",
             fontsize=17, fontweight="bold")
    fig.text(0.057, 0.873,
             f"CSRR  |  {joint_days.total()} vial trials  |  December 2024  |  Whole date and whole mixture ratio held out together",
             fontsize=9.8, color=MUTED)

    overall_panel(axes[0], joint)
    days_panel(axes[1], joint, strict)
    strict_panel(axes[2], strict)
    subtitles = ("Joint date and mixture holdouts", "Error by held-out date", "Only date-matched files")
    for ax, title in zip(axes, subtitles):
        ax.text(0, 1.14, title, transform=ax.transAxes, fontsize=11.6, fontweight="bold")
        ax.set_xlabel("MAE in ethanol volume fraction")
        ax.xaxis.grid(True)
        ax.tick_params(axis="x", length=3)
        ax.tick_params(axis="y", length=0, pad=8, labelsize=8.5)
    fig.text(0.057, 0.102,
             "* Dec 19 uses the released directory date. Its filenames say Dec 18. "
             "The two-date analysis refits using only Dec 17 and 18.", fontsize=8.6, color=MUTED)
    fig.text(0.057, 0.061,
             "Axes have different ranges. Outer dotted lines mark the preset 0.10 error threshold. "
             "Each ethanol ratio came from one preparation.",
             fontsize=8.6, color=MUTED)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-dir", type=Path, default=ROUND_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plot(args.round_dir, args.output or args.round_dir / "result.png")


if __name__ == "__main__":
    main()
