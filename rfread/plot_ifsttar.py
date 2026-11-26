"""Plot IFSTTAR depth-set scores and the wing coverage behind their acceptance."""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np


OUT = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "50"
INK = "#172d39"
MUTED = "#435761"
GRID = "#e4eaed"
BASE = "#849197"
PRIMARY = "#215b9a"
REPEAT = "#007f78"
APEX = "#aa5228"
TEMPLATE = "#746192"
REFERENCE = "#263746"
WIDE = "#215b9a"
NARROW = "#008177"
FREQUENCIES = ((500, PRIMARY, "o"), (800, REPEAT, "s"))
HOSTS = ("limestone", "gneiss14", "gneiss0")
HOST_LABELS = {"limestone": "Limestone", "gneiss14": "Gneiss 14/20", "gneiss0": "Gneiss 0/20"}
METHODS = (
    ("wide", "Wide aperture"),
    ("narrow", "Narrow aperture"),
    ("apex", "Apex only"),
    ("reference_template", "Other-host template (no RF)"),
    ("shuffle", "Shuffled coordinates"),
)
DEPTH_MARKERS = (
    ("reference", "Surveyed depth", REFERENCE, "|", -.24, 9),
    ("apex", "Apex only", APEX, "o", 0., 4.8),
    ("reference_template", "No RF", TEMPLATE, "s", .22, 4.6),
    ("wide", "Wide", WIDE, "D", -.12, 4.8),
    ("narrow", "Narrow", NARROW, "^", .12, 4.8),
)


def style_axis(axis, grid):
    axis.spines[["left", "top", "right"]].set_visible(False)
    axis.spines["bottom"].set_color("#aebdc4")
    axis.tick_params(labelsize=9, colors=MUTED, length=3)
    axis.tick_params(axis="y", length=0, pad=8)
    axis.grid(axis=grid, color=GRID, linewidth=.65)
    axis.set_axisbelow(True)


def marker_handle(label, color, marker, size=5.8):
    return Line2D([], [], color=color, marker=marker, linestyle="none", markersize=size, label=label)


def plot_scores(axis, results):
    style_axis(axis, "x")
    axis.axvline(.40, color=BASE, linewidth=.9, linestyle=(0, (3, 3)))
    axis.set_xlim(0., .79)
    axis.xaxis.set_major_locator(MultipleLocator(.15))
    axis.set_yticks(range(len(METHODS)), [label for _, label in METHODS])
    axis.set_ylim(len(METHODS) - .5, -.5)
    axis.set_xlabel("Penalized mean absolute depth error (m)")
    numbers = (1.115, 1.235)
    for y, (name, _) in enumerate(METHODS):
        for i, (frequency, color, marker) in enumerate(FREQUENCIES):
            summary = results[str(frequency)]
            if name == "shuffle":
                rows = [stats for key, stats in summary["methods"].items() if key.startswith("shuffle_")]
                penalty = summary["shuffle_mean_penalty_mae_m"]
                hit_count = float(np.mean([row["group_hits"] for row in rows]))
                hits = f"{hit_count:g}/{rows[0]['reference_groups']}"
            else:
                row = summary["methods"][name]
                penalty = row["penalty_mae_m"]
                hits = f"{row['group_hits']}/{row['reference_groups']}"
            coordinate = y + (-.115 if i == 0 else .115)
            axis.plot(penalty, coordinate, marker=marker, color=color, ms=6., linestyle="none",
                      markeredgecolor="white", markeredgewidth=.6)
            axis.text(numbers[i], y, hits, transform=axis.get_yaxis_transform(), clip_on=False,
                      ha="center", va="center", color=color, fontsize=9.2, fontweight="medium")
    axis.text(.40, 1.037, "0.40 m primary limit", transform=axis.get_xaxis_transform(),
              ha="center", va="bottom", fontsize=8.6, color=MUTED, clip_on=False)
    axis.text(1.175, 1.105, "Depth groups hit", transform=axis.transAxes,
              ha="center", va="bottom", fontsize=9.3, color=MUTED, clip_on=False)
    for position, (frequency, color, _) in zip(numbers, FREQUENCIES):
        axis.text(position, 1.015, str(frequency), transform=axis.transAxes, clip_on=False,
                  ha="center", va="bottom", color=color, fontsize=8.6)
    return [marker_handle(f"{frequency} MHz", color, marker) for frequency, color, marker in FREQUENCIES]


def plot_depths(axis, profiles):
    style_axis(axis, "x")
    observed_methods = {"reference"}
    for profile in profiles.values():
        observed_methods.update(key for key, stats in profile["scores"].items() if stats["proposed_groups"])
    rows = [(host, frequency) for host in HOSTS for frequency, _, _ in FREQUENCIES]
    depths = []
    for y, (host, frequency) in enumerate(rows):
        profile = profiles[host, frequency]
        values = {
            "reference": profile["reference_depths_m"],
            **{key: [row["depth_m"] for row in stats["proposed_groups"]]
               for key, stats in profile["scores"].items()},
        }
        for name, _, color, marker, shift, size in DEPTH_MARKERS:
            if values[name]:
                points = values[name]
                depths.extend(points)
                axis.plot(points, np.full(len(points), y + shift), linestyle="none", marker=marker, color=color,
                          ms=size, markeredgewidth=1.25 if name == "reference" else .6,
                          markeredgecolor=color if name == "reference" else "white")
        if y % 2:
            axis.axhline(y + .49, color=GRID, linewidth=.85)

    axis.set_xlim(min(.48, min(depths) - .11), max(2.68, max(depths) + .12))
    axis.set_ylim(len(rows) - .45, -.56)
    axis.xaxis.set_major_locator(MultipleLocator(.5))
    axis.set_yticks(range(len(rows)), [f"{HOST_LABELS[host]}  ·  {frequency}" for host, frequency in rows])
    axis.set_xlabel("Pipe-top depth or proposal (m)")
    return [
        marker_handle(label, color, marker, size)
        for name, label, color, marker, _, size in DEPTH_MARKERS if name in observed_methods
    ]


def plot_coverage(axis, profiles):
    style_axis(axis, "x")
    axis.axvline(12., color=BASE, linewidth=.9, linestyle=(0, (3, 3)))
    rows = [(frequency, name, color) for frequency, _, _ in FREQUENCIES
            for name, color in (("wide", WIDE), ("narrow", NARROW))]
    accepted, complete, bounded = 0, 0, 0
    for y, (frequency, method, color) in enumerate(rows):
        fits = [fit for host in HOSTS for fit in profiles[host, frequency]["candidate_fits"][method]]
        counts = Counter(fit["wing_count"] for fit in fits)
        x = sorted(counts)
        axis.scatter(x, np.full(len(x), y), s=[18 + 8.5 * counts[k] for k in x],
                     color=color, edgecolor="white", linewidth=.58, zorder=2)
        complete += counts[12]
        accepted += sum(fit["accepted"] for fit in fits)
        bounded += sum(fit["reason"] == "parameter_at_bound" for fit in fits)
        axis.text(1.095, y, f"{counts[12]}/{len(fits)}", transform=axis.get_yaxis_transform(),
                  color=color, clip_on=False, ha="center", va="center", fontsize=9.2)
    axis.set_xlim(-.3, 12.85)
    axis.set_ylim(len(rows) - .5, -.5)
    axis.set_yticks(range(len(rows)), [f"{frequency} {method}" for frequency, method, _ in rows])
    axis.xaxis.set_major_locator(MultipleLocator(2))
    axis.set_xlabel("Tracked traces out of 12 required")
    axis.text(1.095, 1.025, "Complete", transform=axis.transAxes,
              ha="center", va="bottom", fontsize=9.1, color=MUTED, clip_on=False)
    return accepted, complete, bounded


def draw_figure(scores, trials):
    results = scores["frequencies"]
    profiles = {(item["host"], item["frequency_mhz"]): item for item in trials}
    fig = plt.figure(figsize=(12.4, 8.6), facecolor="white")
    score_axis = fig.add_axes([.235, .614, .575, .198])
    depth_axis = fig.add_axes([.167, .166, .365, .261])
    coverage_axis = fig.add_axes([.680, .166, .25, .261])
    score_handles = plot_scores(score_axis, results)
    depth_handles = plot_depths(depth_axis, profiles)
    accepted, complete, bounded = plot_coverage(coverage_axis, profiles)

    fig.suptitle("Testing pipe depth across three fill materials", x=.061, y=.967, ha="left",
                 fontsize=19, weight="semibold", color=INK)
    fig.text(.061, .922, "IFSTTAR ground-penetrating radar compared with independent construction depths",
             fontsize=10.4, color=MUTED)
    checks = scores["checks"]
    status = f"500 MHz decision   {sum(checks.values())}/{len(checks)} criteria met"
    fig.text(.948, .922, status, ha="right", color=REPEAT if scores["confirmed"] else APEX,
             fontsize=10.3, weight="semibold")
    for x, y, title in (
        (.061, .876, "A  Depth accuracy and missed groups"),
        (.061, .510, "B  Surveyed depth groups and proposals"),
        (.591, .510, "C  Coverage of the fitted aperture"),
    ):
        fig.text(x, y, title, fontsize=12, weight="semibold", color=INK)

    fig.legend(handles=score_handles, loc="center left", bbox_to_anchor=(.061, .845),
               ncol=2, frameon=False, labelcolor=MUTED, fontsize=8.9)
    fig.legend(handles=depth_handles, loc="center left", bbox_to_anchor=(.061, .479),
               ncol=len(depth_handles), frameon=False, labelcolor=MUTED, fontsize=8.2,
               columnspacing=.80, handletextpad=.33, handlelength=1.15)
    fig.text(.591, .475, "Larger circles indicate more candidates.", fontsize=8.8, color=MUTED)

    wide = sum(results[str(frequency)]["methods"]["wide"]["validation_count"] for frequency, _, _ in FREQUENCIES)
    narrow = sum(results[str(frequency)]["methods"]["narrow"]["validation_count"] for frequency, _, _ in FREQUENCIES)
    fig.text(.061, .083, "A depth group counts as a hit within 0.25 m. Missing and large errors are capped at 0.75 m.",
             fontsize=9., color=MUTED)
    fig.text(.061, .055, "The two frequencies repeat the same surveyed groups. The no-RF template uses the two other regions.",
             fontsize=9., color=MUTED)
    fig.text(.591, .103, f"{complete} complete · {bounded} at parameter limits · {accepted} accepted",
             fontsize=9., color=MUTED)
    fig.text(.591, .077, f"Held-out wing validations   {wide} wide · {narrow} narrow",
             fontsize=9., color=MUTED)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="Directory containing results and trials JSON.")
    args = parser.parse_args()
    score = json.loads((args.out / "results.json").read_text(encoding="utf-8"))
    trials = json.loads((args.out / "trials.json").read_text(encoding="utf-8"))
    figure = draw_figure(score, trials)
    figure.savefig(args.out / "result.png", dpi=210, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()

