"""Plot the folded-Doppler sign ambiguity and frozen Round 22 policy evaluations."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


ROUND = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "22"
INK, MUTED, GRID, TEAL = "#203640", "#52666F", "#DEE6E9", "#006E69"
METHODS = (
    ("active", "Learned policy"),
    ("geometry_learned", "Geometric axis + learned decision"),
    ("physics", "Geometric axis + physical rule"),
    ("fixed_x", "Fixed x + learned decision"),
    ("fixed_y", "Fixed y + learned decision"),
    ("physics_x", "Fixed x + physical rule"),
    ("physics_y", "Fixed y + physical rule"),
    ("wrong_axis", "Execute other axis"),
    ("static", "Two stationary observations"),
    ("sham", "Sham motion"),
    ("masked_rf", "RF masked"),
)
PANELS = (
    ("matched", "Matched conditions"),
    ("shift", "Held-out conditions"),
    ("clutter", "Held-out + clutter"),
)


def read_accuracy(path):
    panels = json.loads(path.read_text(encoding="utf8"))["panels"]
    accuracy = {}
    for panel, _ in PANELS:
        stats = []
        for method, _ in METHODS:
            metric = panels[panel]["methods"][method]["accuracy"]
            low, high = metric["ci95"]
            estimate = metric["mean"]
            if not (0 <= low <= high <= 1 and 0 <= estimate <= 1):
                raise ValueError(f"Invalid accuracy interval in {panel}/{method}")
            stats.append((estimate, low, high))
        accuracy[panel] = np.array(stats)
    return accuracy


def plot_peaks(ax):
    wavelength = 299_792_458 / 24e9
    probe = np.linspace(0, 0.22, 151)
    for speed, label, style, color in ((-0.18, "Approaching", "-", TEAL),
                                       (0.18, "Receding", "--", "#BA6030")):
        frequency = 2 * np.abs(speed - probe) / wavelength
        ax.plot(probe, frequency, label=label, linestyle=style, color=color, linewidth=2.6)
    ax.scatter([0], [2 * .18 / wavelength], s=40, color=INK, zorder=3)
    ax.annotate("Same first peak", xy=(0, 2 * .18 / wavelength), xytext=(.015, 7.5),
                fontsize=9.0, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=.8))
    ax.set(xlim=(-.008, .232), ylim=(-1, 68), xticks=(0, .05, .10, .15, .20),
           yticks=(0, 20, 40, 60), xlabel="Radar speed projected on line of sight (m/s)",
           ylabel="Folded Doppler peak (Hz)")
    ax.legend(loc="upper left", fontsize=9.5, frameon=False, labelcolor=INK)
    ax.grid(visible=True, axis="y", color=GRID, linewidth=.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(GRID)
    ax.tick_params(length=0, pad=5)


def plot(results, output):
    accuracy = read_accuracy(results)
    opts = {"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
            "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK}
    with plt.rc_context(opts):
        fig = plt.figure(figsize=(15.4, 6.3))
        fig.text(.041, .925, "Inferring approach or recession from folded Doppler", fontsize=22, weight="bold")
        fig.text(.042, .86, "Round 22  |  Simulated single-target radar at 24 GHz  |  The policy can answer immediately or probe once.",
                 fontsize=11, color=MUTED)

        ax = fig.add_axes([.067, .272, .221, .435])
        fig.text(.042, .755, "One target, two possible directions", fontsize=12.2, weight="bold")
        plot_peaks(ax)

        # Reserve the gap between panels for a single set of readable method labels.
        rows = np.arange(len(METHODS))
        lower = min(.5, min(a[:, 1].min() for a in accuracy.values()))
        lower = max(0, np.floor((lower - .03) * 10) / 10)
        ticks = np.arange(0, 1.01, .25)
        for i, (key, title) in enumerate(PANELS):
            left = .462 + .173 * i
            axis = fig.add_axes([left, .245, .153, .466])
            fig.text(left, .755, title, fontsize=11.8, weight="bold",
                     color=TEAL if key == "shift" else INK)
            axis.axhspan(-.48, .48, color="#E7F3F0", linewidth=0, zorder=0)
            axis.axvline(.5, ls=(0, (4, 3)), color="#687981", lw=1.2, zorder=1)
            for y in (2.5, 6.5):
                axis.axhline(y, color=GRID, linewidth=.9)
            for j, (estimate, lo, hi) in enumerate(accuracy[key]):
                physical_rule = METHODS[j][0].startswith("physics")
                col = TEAL if j == 0 else ("#8A5C35" if physical_rule else "#4A606C")
                axis.hlines(j, lo, hi, color=col, linewidth=1.8, zorder=2)
                axis.scatter(estimate, j, color=col, s=36 if j == 0 else 25,
                             marker="D" if j == 0 else "o", zorder=3)
            axis.set(xlim=(lower - .013, 1.022), ylim=(len(rows) - .48, -.48),
                     yticks=rows, yticklabels=[label for _, label in METHODS] if not i else [],
                     xticks=ticks[ticks >= lower], xlabel="Direction accuracy")
            axis.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            axis.set_axisbelow(True)
            axis.xaxis.grid(True, color=GRID, linewidth=.65)
            axis.spines[:].set_visible(False)
            axis.tick_params(axis="both", length=0, pad=5)
            axis.tick_params(axis="y", labelsize=9.4)

        fig.text(.042, .136, "The theoretical peaks describe a noiseless target moving at ±0.18 m/s. The radar moves during the second observation.",
                 color=MUTED, fontsize=10)
        fig.text(.042, .083, "Accuracy bars are 95% bootstrap intervals over five training seeds and 32 scene batches per panel. The dashed vertical line marks 50% chance.",
                 color=MUTED, fontsize=10)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=220, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROUND / "results.json")
    parser.add_argument("--out", type=Path, default=ROUND / "direction_results.png")
    args = parser.parse_args()
    plot(args.results, args.out)
