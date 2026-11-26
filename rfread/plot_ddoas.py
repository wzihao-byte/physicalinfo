"""Plot held-out DDOAS water readouts from the archived round 53 scores."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_ROUND = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "53"
WARM = "#c56936"
COLD = "#246b8b"
NEAR_DRY = "#646c77"
WET = "#28647f"
INK = "#253344"
UNIT = r"$\mathrm{cm^3/cm^3}$"
WET_GATE = -0.05
COLD_MAE_GATE = 0.08
MULTIFREQUENCY_GAIN_GATE = 0.01


def show_paired_readouts(ax, rows):
    reference = [row["water"] for row in rows]
    warm, cold = zip(*(row["predictions"]["warm_single"] for row in rows))
    extent = max(*reference, *warm, *cold) * 1.04
    low = min(0, *reference, *warm, *cold) - 0.012
    ax.plot([low, extent], [low, extent], color="#9aa8b1", linestyle="--", lw=1, zorder=1)
    ax.vlines(reference, warm, cold, color="#c7d1d9", lw=1, zorder=2)
    ax.scatter(reference, warm, marker="o", facecolor="white", edgecolor=WARM,
               label="Warm measurement", s=26, zorder=4)
    ax.scatter(reference, cold, marker="v", color=COLD, linewidths=0,
               label="Cold measurement", s=29, zorder=3)
    ax.set(xlim=(low, extent), ylim=(low, extent), aspect="equal", adjustable="box",
           xlabel=f"End-weighed total water ({UNIT})", ylabel=f"RF water estimate ({UNIT})")
    ax.legend(loc="upper left", frameon=False, fontsize=8, handletextpad=0.3)


def show_group_shifts(ax, results):
    sites = results["retained_sources"]
    by_site = results["paired_shift_by_site"]
    summaries = [by_site[site] for site in sites] + [results["paired_shift"]]
    labels = [f"{site}  ({by_site[site]['dry']}, {by_site[site]['wet']})" for site in sites]
    labels.append("Equal-source mean")
    dry = [row["dry_delta_median"] for row in summaries]
    wet = [row["wet_delta_median"] for row in summaries]
    positions = list(range(len(summaries)))

    ax.axvline(0, color="#a1acb7", lw=1)
    ax.axvline(WET_GATE, color=COLD, lw=0.9, alpha=0.7, linestyle=":")
    ax.hlines(positions, wet, dry, color="#c2cdd3", lw=1.4, zorder=2)
    ax.scatter(dry, positions, color=NEAR_DRY, s=32, label="Near-dry ≤0.075", zorder=3)
    ax.scatter(wet, positions, color=WET, s=41, marker="D", label="Wetter ≥0.20", zorder=3)
    ax.annotate(f"{wet[-1]:.3f}", (wet[-1], positions[-1]), xytext=(-8, 0),
                textcoords="offset points", ha="right", va="center", color=WET, fontsize=8)
    ax.annotate(f"{dry[-1]:.3f}", (dry[-1], positions[-1]), xytext=(6, 0),
                textcoords="offset points", va="center", color=NEAR_DRY, fontsize=8)
    ax.set_yticks(positions, labels)
    ax.set(xlim=(min(wet) - 0.03, 0.052), ylim=(len(positions) - 0.55, -0.45),
           xlabel=f"Cold − warm estimate ({UNIT})")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.005), frameon=False,
              fontsize=8, ncols=2, handletextpad=0.3, columnspacing=0.9)


def show_errors(ax, results):
    macro = results["macro"]
    methods = (
        ("Warm fit\n1.4 GHz", "warm_single", "mae"),
        ("Pooled fit\n1.4 GHz", "pooled_single", "mae"),
        ("State-aware\n1.4 GHz", "state_single", "mae"),
        ("State-aware\n4 frequencies", "state_multifreq", "mae"),
        ("No RF", "no_rf", "mae"),
        ("Pair mismatch\nstate-aware 1.4 GHz", "state_single", "mispaired_mae"),
    )
    for idx, (_, key, error_key) in enumerate(methods):
        warm, cold = macro[key][error_key]
        ax.hlines(idx, warm, cold, color="#c2cdd3", lw=1.4, zorder=2)
        ax.scatter(warm, idx + 0.095, marker="o", s=25, facecolor="white", edgecolor=WARM,
                   label="Warm test" if idx == 0 else None, zorder=4)
        ax.scatter(cold, idx - 0.095, marker="v", s=29, color=COLD, linewidths=0,
                   label="Cold test" if idx == 0 else None, zorder=3)
        if idx < 4:
            ax.annotate(f"{warm:.3f}", (warm, idx + 0.095), xytext=(6, -5),
                        textcoords="offset points", color=WARM, fontsize=8, va="center")
            ax.annotate(f"{cold:.3f}", (cold, idx - 0.095), xytext=(6, 0),
                        textcoords="offset points", color=COLD, fontsize=8, va="center")

    ax.axvline(COLD_MAE_GATE, color=COLD, lw=0.9, alpha=0.7, linestyle=":")
    ax.set_yticks(range(len(methods)), [label for label, _, _ in methods])
    last_error = max(macro[key][error_key][state] for _, key, error_key in methods for state in (0, 1))
    ax.set(xlim=(0, last_error + 0.015), ylim=(len(methods) - 0.5, -0.5),
           xlabel=f"Equal-source mean absolute error ({UNIT})")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.005), frameon=False,
              fontsize=8, ncols=2, handletextpad=0.3, columnspacing=0.9)


def plot(round_dir: Path, output: Path) -> None:
    results = json.loads((round_dir / "results.json").read_text(encoding="utf-8"))
    rows = json.loads((round_dir / "trials.json").read_text(encoding="utf-8"))["rows"]
    sample_counts = Counter(row["site"] for row in rows)
    expected_counts = {
        site: results["paired_shift_by_site"][site]["pairs"] for site in results["retained_sources"]
    }
    if not results["scored"] or sample_counts != expected_counts or len(rows) != results["retained_preparations"]:
        raise ValueError("Archived trial coverage does not match the scored results")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#a1acb7",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.axisbelow": True,
        "grid.color": "#e7ebed",
        "grid.linewidth": 0.6,
    })
    fig = plt.figure(figsize=(13.4, 4.75), facecolor="white")
    grid = fig.add_gridspec(1, 3, width_ratios=(1.06, 1, 1.07),
                           left=0.067, right=0.979, bottom=0.224, top=0.746, wspace=0.51)
    axes = [fig.add_subplot(grid[0, col]) for col in range(3)]
    fig.text(0.067, 0.942, "Warm RF calibration underreads wetter soil at −10 °C",
             fontsize=19, fontweight="bold")
    fig.text(0.067, 0.88,
             f"DDOAS  |  {len(rows)} packed specimens from {len(sample_counts)} soil sources"
             "  |  One whole source held out per fit  |  Warm +20 to +25 °C, cold −10 °C",
             color="#506174", fontsize=9.4)

    show_paired_readouts(axes[0], rows)
    show_group_shifts(axes[1], results)
    show_errors(axes[2], results)

    titles = ("Warm fit applied to both states", "Paired shift by soil source", "Error on held-out sources")
    for idx, (ax, title) in enumerate(zip(axes, titles)):
        ax.set_title(title, loc="left", y=1.15, fontsize=11, fontweight="bold", pad=0)
        ax.xaxis.grid(True)
        ax.tick_params(length=3)
        if idx:
            ax.tick_params(axis="y", length=0, labelsize=8.5)

    gain = results["extra_multifrequency_cold_mae_gain"]
    fig.text(0.067, 0.083,
             "Left panel segments pair the same specimen. Middle panel counts are near-dry and wetter specimens.",
             color="#506174", fontsize=8.3)
    fig.text(0.067, 0.039,
             f"Dotted lines mark the wet-shift and cold-MAE thresholds. Adding three frequencies reduced cold MAE by "
             f"{gain:.5f} (threshold {MULTIFREQUENCY_GAIN_GATE:.2f} {UNIT}).",
             color="#506174", fontsize=8.3)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-dir", type=Path, default=DEFAULT_ROUND)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plot(args.round_dir, args.output or args.round_dir / "result.png")


if __name__ == "__main__":
    main()
