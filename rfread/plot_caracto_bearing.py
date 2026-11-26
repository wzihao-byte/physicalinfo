"""Plot the reciprocal CaRaCTO-3D OptiTrack comparisons without refitting."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .caracto_bearing import OUT


INK = "#172d39"
MUTED = "#435761"
REFERENCE_LINE = "#5c6c75"


def draw_panel(ax, rows, reference, metrics, *, title, limits_text, field, quantity,
               unit, precision, limit, ticks, color):
    dates = {
        (row["first_slot"], row["second_slot"]): row["same_camera_utc_date"]
        for row in reference["pairs"]
    }
    points = {
        (row["first_slot"], row["second_slot"]):
        (float(row[f"delta_{field}"]), float(row[f"delta_rf_{field}"]))
        for row in rows
    }
    if len(points) != len(rows) or len(points) != metrics["pairs"] or points.keys() != dates.keys():
        raise ValueError("Plotted rows must match the scored and frozen pair IDs.")
    if any(not -limit < value < limit for point in points.values() for value in point):
        raise ValueError("Plotted coordinates must fit both axes.")

    ax.axhline(0, color="#c5d0d6", linewidth=.8, zorder=1)
    ax.axvline(0, color="#c5d0d6", linewidth=.8, zorder=1)
    ax.plot([-limit, limit], [-limit, limit], color=REFERENCE_LINE,
            linestyle="--", linewidth=1.1, zorder=2)
    for same_date in (False, True):
        coordinates = [point for ids, point in points.items() if dates[ids] == same_date]
        if coordinates:
            x, y = zip(*coordinates)
            ax.scatter(x, y, s=32, marker="o",
                       facecolors=color if same_date else "white",
                       edgecolors=color, linewidths=1.1, zorder=3)

    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xticks=ticks, yticks=ticks)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axisbelow(True)
    ax.grid(color="#e7edf0", linewidth=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#aebdc4")
    ax.tick_params(colors=MUTED, labelsize=9, length=3)
    ax.set_xlabel(f"OptiTrack {quantity} change ({unit})", fontsize=10.5, color=INK, labelpad=8)
    ax.set_ylabel(f"Radar {quantity} change ({unit})", fontsize=10.5, color=INK, labelpad=8)
    mae = f'{metrics["mae"]["estimate"]:.{precision}f}{"" if unit == "°" else " "}{unit}'
    accuracy = metrics["direction"]["balanced"]
    ax.text(0, 1.18, title, transform=ax.transAxes, fontsize=13, weight="semibold", color=INK)
    ax.text(0, 1.104, limits_text, transform=ax.transAxes, fontsize=9.6, color=MUTED)
    ax.text(0, 1.04, f'{metrics["pairs"]} pairs · MAE {mae} · {accuracy:.0%} balanced direction accuracy',
            transform=ax.transAxes, fontsize=9.6, color=MUTED)


def main():
    with (OUT / "pairs.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    reference = json.loads((OUT / "reference_screen.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 6.4))
    draw_panel(
        axes[0], [row for row in rows if row["panel"] == "primary"],
        reference["primary"], results["paired"]["primary"]["bearing"],
        title="A  Bearing at nearly fixed slant range",
        limits_text="|Δrange| ≤ 0.30 m, |Δazimuth| ≥ 20°, |Δelevation| ≤ 5°",
        field="azimuth_deg", quantity="bearing", unit="°", precision=2,
        limit=100, ticks=(-90, -60, -30, 0, 30, 60, 90), color="#0072b2",
    )
    draw_panel(
        axes[1], [row for row in rows if row["panel"] == "range_control"],
        reference["range_control"], results["paired"]["range_control"]["slant"],
        title="B  Slant range at nearly fixed bearing",
        limits_text="|Δazimuth| ≤ 5°, |Δelevation| ≤ 5°, |Δrange| ≥ 1.20 m",
        field="range_m", quantity="slant range", unit="m", precision=3,
        limit=2.55, ticks=(-2, -1, 0, 1, 2), color="#bc4b13",
    )

    fig.suptitle("CaRaCTO-3D bearing and slant-range changes",
                 x=.102, y=.969, horizontalalignment="left", fontsize=17.5,
                 weight="semibold", color=INK)
    fig.text(.102, .906, "Published radar detections compared with independent OptiTrack measurements",
             fontsize=10.5, color=MUTED)
    legend = [
        Line2D([], [], color=REFERENCE_LINE, linestyle="--", linewidth=1.1, label="Exact agreement"),
        Line2D([], [], color=MUTED, marker="o", linestyle="none", markersize=5.5, label="Same UTC date"),
        Line2D([], [], color=MUTED, marker="o", markerfacecolor="white",
               linestyle="none", markersize=5.5, label="Across UTC dates"),
    ]
    fig.legend(handles=legend, loc="center", bbox_to_anchor=(.5, .066), frameon=False,
               ncol=3, fontsize=9, labelcolor=MUTED, handletextpad=.45, columnspacing=1.8)
    fig.text(.5, .024, "Each point is a pair of static placements. Changes are later minus earlier.",
             horizontalalignment="center", fontsize=9, color=MUTED)
    fig.subplots_adjust(left=.1, right=.96, bottom=.17, top=.75, wspace=.24)
    fig.savefig(OUT / "bearing_range_comparison.png", dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
