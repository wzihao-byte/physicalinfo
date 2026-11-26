"""Plot metadata-only coverage for the Wasatch reference screen in round 54."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


ROUND_DIR = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "54"
INK = "#243648"
SECONDARY = "#536878"
WATER = "#22698a"
DENSITY = "#ad622f"
PAIR_GATE = 6
PANELS = (
    ("density", "Vary density at nearly fixed water", DENSITY,
     r"$|\Delta \rho| \geq 0.15\ \mathrm{g/cm^3}$ and $|\Delta \theta| \leq 0.015\ \mathrm{cm^3/cm^3}$"),
    ("water", "Vary water at nearly fixed density", WATER,
     r"$|\Delta \theta| \geq 0.06\ \mathrm{cm^3/cm^3}$ and $|\Delta \rho| \leq 0.05\ \mathrm{g/cm^3}$"),
)


def limits(values):
    low, high = min(values), max(values)
    margin = max((high - low) * 0.10, 0.01)
    return low - margin, high + margin


def show_panel(ax, by_row, panel, vary, title, color, conditions):
    rows = list(by_row.values())
    ax.scatter([row["water"] for row in rows], [row["density"] for row in rows],
               s=36, facecolor="white", edgecolor="#758897", linewidth=0.9, zorder=3)

    pairs = panel[vary]["pairs"]
    paired = set()
    for pair in pairs:
        first, last = pair["first_row"], pair["last_row"]
        if first == last or first in paired or last in paired:
            raise ValueError(f"Repeated row in the {vary} matching")
        paired.update((first, last))
        xs = [by_row[idx]["water"] for idx in (first, last)]
        ys = [by_row[idx]["density"] for idx in (first, last)]
        ax.plot(xs, ys, color=color, lw=2.2, solid_capstyle="round", zorder=2)
        ax.scatter(xs, ys, color=color, edgecolor="white", linewidth=0.7, s=50, zorder=4)

    ax.text(0, 1.23, title, transform=ax.transAxes, fontsize=12, fontweight="bold")
    ax.text(0, 1.11, conditions, transform=ax.transAxes, fontsize=9, color=SECONDARY)
    ax.text(0, 1.038, f"{len(pairs)} possible pairs  /  {PAIR_GATE} required",
            transform=ax.transAxes, fontsize=9, color=color, fontweight="bold")
    ax.set(xlim=limits([row["water"] for row in rows]), ylim=limits([row["density"] for row in rows]),
           xlabel=r"Volumetric water content, $\theta$ ($\mathrm{cm^3/cm^3}$)")
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.grid(True)


def plot(preview: Path, output: Path) -> None:
    data = json.loads(preview.read_text(encoding="utf-8"))
    diagnostic = data["diagnostic_vna_panel"]
    rows = diagnostic["records"]
    by_row = {row["source_row"]: row for row in rows}
    if not rows or len(by_row) != len(rows):
        raise ValueError("VNA label rows must be nonempty with unique source rows")
    panel = diagnostic["max_pairs_if_rows_distinct"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#a3b2bd",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.axisbelow": True,
        "grid.color": "#e5eaee",
        "grid.linewidth": 0.7,
    })
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 5.2), facecolor="white")
    fig.subplots_adjust(left=0.090, right=0.971, bottom=0.250, top=0.682, wspace=0.16)
    fig.text(0.090, 0.917, "Wasatch labels fall short of the water–density reference gate",
             fontsize=16.5, fontweight="bold")
    fig.text(0.090, 0.867,
             f"Each panel uses the same {len(rows)} VNA labels at {diagnostic['frequency_ghz']:g} GHz.",
             fontsize=10, color=SECONDARY)

    for ax, (vary, title, color, conditions) in zip(axes, PANELS):
        show_panel(ax, by_row, panel, vary, title, color, conditions)
    axes[0].set_ylabel(r"Reported bulk density, $\rho$ ($\mathrm{g/cm^3}$)")

    fig.text(0.090, 0.108,
             "Segments show maximum matchings if rows are distinct preparations. Preparation identity is unverified.",
             fontsize=8.6, color=SECONDARY)
    tdr = f"Usable density is available for {data['tdr_rows_with_density']} of {data['tdr_rows']} TDR rows."
    if data["vna_repeats_exact_ordered_physical_labels"]:
        repetitions = len(data["vna_frequencies_ghz"])
        tdr += f" All {repetitions} VNA frequencies repeat the same label set."
    fig.text(0.090, 0.067, tdr, fontsize=8.6, color=SECONDARY)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, default=ROUND_DIR / "reference_preview.json")
    parser.add_argument("--output", type=Path, default=ROUND_DIR / "result.png")
    args = parser.parse_args()
    plot(args.preview, args.output)


if __name__ == "__main__":
    main()
