"""Plot the imec February holdout and its phase controls from archived scores."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "45"
INK = "#172d39"
MUTED = "#435761"
BLUE = "#0072b2"


def draw_holdout(ax, rows):
    reference = [float(row["reference_delta_lateral_cosine"]) for row in rows]
    estimate = [float(row["estimated_delta_cosine"]) for row in rows]
    limit = .64
    ticks = [-.6, -.4, -.2, 0, .2, .4, .6]
    if any(not -limit < value < limit for value in reference + estimate):
        raise ValueError("All scored pairs must fit both axes.")
    ax.axhline(0, color="#c5d0d6", linewidth=.8, zorder=1)
    ax.axvline(0, color="#c5d0d6", linewidth=.8, zorder=1)
    ax.plot([-limit, limit], [-limit, limit], "--", color=MUTED,
            label="Exact agreement", linewidth=1.1, zorder=2)
    ax.scatter(reference, estimate, s=31, color=BLUE, edgecolors="white",
               linewidths=.55, zorder=3)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xticks=ticks, yticks=ticks)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Optical reference Δu", color=INK, fontsize=10.5, labelpad=7)
    ax.set_ylabel("ADC phase estimate Δu", color=INK, fontsize=10.5, labelpad=7)
    ax.legend(loc="upper left", frameon=False, labelcolor=MUTED, fontsize=8.5)
    ax.grid(color="#e7edf0", linewidth=.7)


def draw_controls(ax, held):
    controls = held["controls"]
    rows = [
        ("Phase readout", held["mae"]),
        ("Power only (zero change)", controls["zero_phase"]["mae"]),
        ("Phase masked", controls["phase_masked"]["mae"]),
        ("Shuffled within range", controls["shuffled_in_range"]["mae"]),
        ("Mirrored phase sign", controls["mirror"]["mae"]),
    ]
    ax.axhspan(-.4, .4, color="#eaf5fa", zorder=0)
    for y, (_, metric) in enumerate(rows):
        mean = metric["mean"]
        low, high = metric["ci95"]
        ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]], fmt="o",
                    color=BLUE if y == 0 else MUTED, markersize=4.8,
                    elinewidth=1.3, capsize=3, zorder=3)
    ax.set(xlim=(-.015, .88), ylim=(len(rows) - .47, -.53), xticks=[0, .2, .4, .6, .8])
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.tick_params(axis="y", length=0, pad=8)
    ax.get_yticklabels()[0].set_color(BLUE)
    ax.get_yticklabels()[0].set_weight("semibold")
    ax.set_xlabel("Mean absolute error in Δu", color=INK, fontsize=10.5, labelpad=7)
    ax.grid(axis="x", color="#e7edf0", linewidth=.7)


def main():
    with (OUT / "pairs.csv").open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["flight"] == "feb"]
    scores = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    held = scores["flights"]["feb"]
    if len(rows) != held["pairs"]:
        raise ValueError("Figure rows do not match the held-out score count.")

    fig = plt.figure(figsize=(10.6, 5.6))
    left = fig.add_axes([.095, .19, .328, .58])
    right = fig.add_axes([.665, .19, .30, .58])
    left.set_anchor("NW")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#aebdc4")
        ax.tick_params(labelsize=9, colors=MUTED)
        ax.set_axisbelow(True)
    right.spines["left"].set_visible(False)
    draw_holdout(left, rows)
    draw_controls(right, held)

    fig.suptitle("Radar phase tracks lateral direction change", x=.095, y=.968, ha="left",
                 fontsize=17.5, weight="semibold", color=INK)
    fig.text(.095, .898, "February holdout · Fixed reflector viewed from a moving radar",
             fontsize=10.5, color=MUTED)
    fig.text(.095, .827, "A  Optical and ADC estimates", fontsize=12, weight="semibold", color=INK)
    fig.text(.095, .786, f'{held["pairs"]} pairs · MAE {held["mae"]["mean"]:.3f} · '
             f'{held["direction"]["balanced"]:.0%} balanced direction accuracy', fontsize=9, color=MUTED)
    fig.text(.518, .827, "B  Phase and control errors", fontsize=12, weight="semibold", color=INK)
    fig.text(.518, .786, "Means and 95% bootstrap intervals", fontsize=9, color=MUTED)
    fig.text(.095, .065, "Δu is the change in lateral direction cosine. Each pair shares one reference-guided range bin.",
             fontsize=9, color=MUTED)
    fig.text(.095, .032, "The January flight fixed the beat-frequency side and phase sign. Phase masking preserves channel power.",
             fontsize=9, color=MUTED)
    fig.savefig(OUT / "phase_comparison.png", dpi=210, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
