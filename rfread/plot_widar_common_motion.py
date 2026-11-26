"""Plot the held-out repeat comparisons and User 7 decomposition from Round 19."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROUND = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "19"
INK = "#17303A"
MUTED = "#50656D"
GRID = "#DFE7E9"
TEAL = "#00796D"
OCHRE = "#AD591F"
PEOPLE = (("7", "o", "#A65F2B"), ("8", "s", "#00796D"), ("9", "^", "#4D6392"))
CONTRASTS = (
    ("full_vs_fitted_mean", "D vs B"),
    ("full_vs_zero", "D vs zero"),
    ("full_vs_swap", "D vs swapped D"),
    ("fitted_mean_vs_zero", "B vs zero"),
    ("fitted_mean_vs_swap", "B vs swapped B"),
    ("worst_fitted_mean_vs_zero", "B vs zero · worst link"),
)


def read_data(path):
    band = json.loads(path.read_text(encoding="utf-8"))["bands"]["60"]
    new = band["new"]
    metrics = new["metrics"]
    contrasts = []
    for name, _ in CONTRASTS:
        item = metrics[name]
        group = [item["estimate"], *item["conditional_ci95"]]
        people = [item["by_person"][person] for person, *_ in PEOPLE]
        np.testing.assert_allclose(np.mean(people), group[0], atol=1e-10)
        contrasts.append([*group, *people])

    components = []
    for method, suffix in (("full", "D"), ("fitted_mean", "B")):
        for batch, prefix in (("old", "Repeats 1–2"), ("new", "Repeats 3–4")):
            batch_metrics = band[batch]["metrics"]
            energy = batch_metrics[f"{method}_energy"]["by_person"]["7"]
            alignment = batch_metrics[f"{method}_twice_alignment"]["by_person"]["7"]
            gain = batch_metrics[f"{method}_vs_zero"]["by_person"]["7"]
            np.testing.assert_allclose(alignment - energy, gain, atol=1e-10)
            components.append((f"{prefix} · {suffix}", energy, alignment, gain))
    return np.asarray(contrasts), components, new["events"]


def style_axis(ax, labels, xlabel):
    rows = np.arange(len(labels))
    ax.set(yticks=rows, yticklabels=labels, ylim=(len(labels) - 0.48, -0.55), xlabel=xlabel)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(axis="x", linewidth=0.8, color=GRID)
    ax.axvline(0, color=MUTED, linewidth=0.95, linestyle=(0, (4, 3)), zorder=2)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    return rows


def plot_contrasts(ax, contrasts, labels, xlabel):
    rows = style_axis(ax, labels, xlabel)
    ax.hlines(rows - 0.12, contrasts[:, 1], contrasts[:, 2], color=INK, linewidth=1.4, zorder=3)
    ax.scatter(contrasts[:, 0], rows - 0.12, marker="D", s=37, color=INK, zorder=4)
    for index, (_, marker, color) in enumerate(PEOPLE):
        ax.scatter(contrasts[:, index + 3], rows + (0.10, 0.20, 0.30)[index], marker=marker, s=25, facecolor="white",
                   edgecolor=color, linewidth=1.15, zorder=4 + index)
    lower, upper = min(0, contrasts.min()), max(0, contrasts.max())
    pad = max((upper - lower) * 0.08, 0.02)
    ax.set_xlim(lower - pad, upper + pad)


def plot(results, output):
    contrasts, components, event_count = read_data(results)
    settings = {"font.family": "DejaVu Sans", "font.size": 10.3, "text.color": INK,
                "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK}
    with plt.rc_context(settings):
        fig = plt.figure(figsize=(12.6, 6.4))
        columns = fig.add_gridspec(1, 2, width_ratios=(1.14, 1), left=0.142, right=0.908,
                                   top=0.672, bottom=0.205, wspace=0.63)
        paired = columns[0].subgridspec(2, 1, height_ratios=(4.4, 1), hspace=0.78)
        left = fig.add_subplot(paired[0])
        worst = fig.add_subplot(paired[1])
        right = fig.add_subplot(columns[1])
        fig.text(0.04, 0.93, "A single shared time course as a prediction baseline", fontsize=21, weight="bold")
        fig.text(0.041, 0.875, "Widar3.0, Round 19  |  Room 3, horizontal Draw-O  |  5–60 Hz  |  Three visible and three hidden links",
                 color=MUTED)
        fig.text(0.041, 0.837, "D uses all three visible traces. B uses their normalized mean with source-fitted gains.", color=MUTED)

        plot_contrasts(left, contrasts[:-1], [label for _, label in CONTRASTS[:-1]], "MSE gain (Hz²)")
        plot_contrasts(worst, contrasts[-1:], [CONTRASTS[-1][1]], "Worst-link RMSE gain (Hz)")
        left.set_title(f"A  Held-out repeats 3–4 · {event_count} events", loc="left", pad=39, fontsize=11.5, weight="bold")
        left.axhspan(2.5, 4.52, color="#EDF5F4", linewidth=0, zorder=0)
        worst.axhspan(-0.55, 0.52, color="#EDF5F4", linewidth=0, zorder=0)
        handles = [Line2D([], [], color=INK, marker="D", linewidth=1.2, markersize=5, label="Three-person mean")]
        handles += [Line2D([], [], marker=marker, color=color, markerfacecolor="white", linestyle="none",
                           markersize=5.4, label=f"User {person}") for person, marker, color in PEOPLE]
        left.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.012, 1.18), ncol=4, frameon=False,
                    borderpad=0.05, handletextpad=0.32, columnspacing=0.78, fontsize=8.5)

        labels = [row[0] for row in components]
        style_axis(right, labels, "MSE components (Hz²)")
        right.set_title("B  Amplitude and alignment · User 7", loc="left", pad=39, fontsize=11.5, weight="bold")
        right.axhspan(1.5, 3.52, color="#EDF5F4", linewidth=0, zorder=0)
        handles = [Line2D([], [], marker="o", color=TEAL, linestyle="none", label="Alignment 2E[YP]"),
                   Line2D([], [], marker="s", color=OCHRE, linestyle="none", label="Cost E[P²]")]
        right.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.012, 1.118), ncol=2, frameon=False,
                     borderpad=0.05, handletextpad=0.45, columnspacing=1.25, fontsize=8.5)
        right.text(1.035, 1.065, "Gain vs zero\n(Hz²)", transform=right.transAxes, fontsize=8.8, color=MUTED,
                   ha="left", va="center", clip_on=False)
        for row, (_, energy, alignment, gain) in enumerate(components):
            right.hlines(row, energy, alignment, color="#A7B7BB", linewidth=1.35, zorder=3)
            right.scatter(energy, row, marker="s", s=59, color=OCHRE, zorder=4)
            right.scatter(alignment, row, marker="o", s=39, color=TEAL, edgecolor="white", linewidth=0.5, zorder=5)
            right.text(1.035, row, f"{gain:+.2f}".replace("-", "−"), transform=right.get_yaxis_transform(),
                       fontsize=9.4, ha="left", va="center", color=INK, clip_on=False)
        component_values = np.asarray([row[1:3] for row in components])
        lower, upper = min(0, component_values.min()), max(0, component_values.max())
        pad = max((upper - lower) * 0.10, 0.02)
        right.set_xlim(lower - pad, upper + pad)

        fig.text(0.041, 0.099, "Positive gain favors the first predictor. Swap uses the other repeat from the same person and condition.",
                 color=MUTED, fontsize=9.15)
        fig.text(0.041, 0.064, "Bars show 95% conditional intervals. Resampling holds the three people fixed and resamples conditions within each person.",
                 color=MUTED, fontsize=9.15)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=240, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROUND / "results.json")
    parser.add_argument("--out", type=Path, default=ROUND / "common_motion.png")
    args = parser.parse_args()
    plot(args.results, args.out)


if __name__ == "__main__":
    main()
