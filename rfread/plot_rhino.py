"""Plot the frozen Rhino dual-path matches, paired contrasts, and geometry panels."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter


OUT = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "47"
INK = "#172d39"
MUTED = "#435761"
GRID = "#e4eaed"
BASE = "#829097"
ORDERED = "#007678"
CONTROL = "#a34f2a"
FIXED = "#52687b"
DOPPLER = "#215b9a"
DELAY = "#75569b"

MAIN_METHODS = (
    ("ordered", "Ordered slow time", ORDERED, "o"),
    ("slow_shuffle", "Rows shuffled", CONTROL, "D"),
    ("template", "Calibration template (no RF)", FIXED, "s"),
    ("no_static_removal", "Static component kept", FIXED, "s"),
    ("short_aperture", "Half-duration window", FIXED, "^"),
)
PAIRED = (
    ("ordered_minus_shuffle", "vs. row shuffle", .15, CONTROL),
    ("ordered_minus_template", "vs. no-RF template", .10, FIXED),
)
CONDITIONS = (
    ("main", "Delay overlap\nDoppler split"),
    ("easy", "Both axes\nseparated"),
    ("both_overlap", "Both axes\noverlap"),
    ("backscatter", "Backscatter"),
    ("forward_scatter", "Forward scatter"),
)


def style_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color("#aebdc4")
    axis.tick_params(labelsize=9, colors=MUTED, length=3)
    axis.set_axisbelow(True)


def horizontal_point(axis, y, metric, color, marker):
    point, low, high = metric
    axis.hlines(y, low, high, linewidth=1.45, color=color, zorder=2)
    axis.vlines([low, high], y - .11, y + .11, linewidth=1., color=color, zorder=2)
    axis.plot(point, y, marker=marker, markersize=5.2, color=color, linestyle="none",
              markeredgecolor="white", markeredgewidth=.65, zorder=3)


def main_matches(axis, main):
    style_axis(axis)
    axis.spines["left"].set_visible(False)
    axis.grid(axis="x", color=GRID, linewidth=.65)
    axis.axvline(.35, color=BASE, linewidth=1., linestyle=(0, (3, 3)), zorder=1)
    results = main["methods"]
    for y, (method, _, color, marker) in enumerate(MAIN_METHODS):
        horizontal_point(axis, y, results[method]["both_joint"], color, marker)
    axis.set_yticks(range(len(MAIN_METHODS)), [row[1] for row in MAIN_METHODS])
    axis.set_ylim(len(MAIN_METHODS) - .40, -.60)
    upper = max(.6, *(results[key]["both_joint"][2] for key, *_ in MAIN_METHODS))
    axis.set_xlim(-.022, min(1.025, upper + .03))
    axis.xaxis.set_major_locator(MaxNLocator(6))
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axis.tick_params(axis="y", length=0, pad=7)
    for tick, (_, _, color, _) in zip(axis.get_yticklabels(), MAIN_METHODS):
        tick.set_color(color)
    axis.set_xlabel("Windows with two joint matches")


def paired_gains(axis, main):
    style_axis(axis)
    axis.spines["left"].set_visible(False)
    axis.axvline(0, color=BASE, linewidth=1., linestyle=(0, (3, 3)), zorder=1)
    axis.grid(axis="x", color=GRID, linewidth=.65)
    bounds = [0.]
    for i, (key, _, cutoff, color) in enumerate(PAIRED):
        point, low, high = main["paired"][key]
        bounds.extend((cutoff, point, low, high))
        horizontal_point(axis, i, (point, low, high), color, "o")
        axis.plot(cutoff, i + .25, marker="v", color=INK, markerfacecolor="white",
                  markersize=6.2, linestyle="none", zorder=3)
    axis.set_yticks(range(len(PAIRED)), [row[1] for row in PAIRED])
    axis.set_ylim(1.52, -.44)
    axis.set_xlim(min(bounds) - .045, max(bounds) + .055)
    axis.xaxis.set_major_locator(MaxNLocator(5))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:g}"))
    axis.tick_params(axis="y", length=0, pad=7)
    axis.set_xlabel("Ordered advantage (percentage points)")
    cutoff = Line2D([], [], color=INK, marker="v", markerfacecolor="white",
                    markersize=6.2, linestyle="none", label="Protocol minimum")
    axis.legend(handles=[cutoff], loc="upper right", bbox_to_anchor=(1.005, 1.06),
                frameon=False, handletextpad=.35, labelcolor=MUTED, fontsize=8.8)


def geometry_panels(axis, panels):
    style_axis(axis)
    axis.grid(axis="y", color=GRID, linewidth=.65)
    axis.axvline(1.5, color=GRID, linewidth=1, zorder=1)
    comparisons = (
        ("ordered", "both_joint", "Ordered joint", ORDERED, "o", -.20),
        ("doppler_only", "both_doppler", "Doppler only", DOPPLER, "s", 0),
        ("delay_only", "both_delay", "Delay only", DELAY, "^", .20),
    )
    labels = []
    highest = .6
    for i, (panel, label) in enumerate(CONDITIONS):
        section = panels.get(panel)
        labels.append(f"{label}\n(n={section['n_frames'] if section else 0})")
        if section is None:
            continue
        for method, metric, _, color, marker, shift in comparisons:
            point, low, high = section["methods"][method][metric]
            highest = max(highest, high)
            x = i + shift
            axis.vlines(x, low, high, linewidth=1.4, color=color, zorder=2)
            axis.hlines([low, high], x - .026, x + .026, linewidth=1., color=color, zorder=2)
            axis.plot(x, point, marker=marker, markersize=5.3, color=color, linestyle="none",
                      markeredgecolor="white", markeredgewidth=.65, zorder=3)
    axis.set_xlim(-.55, len(CONDITIONS) - .45)
    axis.set_ylim(-.035, min(1.04, highest + .045))
    axis.set_xticks(range(len(CONDITIONS)), labels)
    axis.yaxis.set_major_locator(MaxNLocator(5))
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axis.set_ylabel("Both paths matched")
    handles = [
        Line2D([], [], color=color, marker=marker, markersize=5.3, linestyle="none", label=label)
        for _, _, label, color, marker, _ in comparisons
    ]
    axis.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.008, 1.02),
                ncol=3, frameon=False, handletextpad=.35, columnspacing=1.3, labelcolor=MUTED, fontsize=9)


def draw_figure(scores):
    panels = scores["panels"]
    main = panels["main"]
    fig = plt.figure(figsize=(11.8, 8.05), facecolor="white")
    left = fig.add_axes([.219, .548, .29, .253])
    right = fig.add_axes([.704, .548, .265, .253])
    bottom = fig.add_axes([.120, .172, .849, .202])
    main_matches(left, main)
    paired_gains(right, main)
    geometry_panels(bottom, panels)

    fig.suptitle("Rhino two-path delay–Doppler recovery", x=.063, y=.965, ha="left",
                 fontsize=19, color=INK, weight="semibold")
    fig.text(.063, .911, f"Held-out delay-overlap panel · {main['n_frames']} windows "
             f"from {len(main['angles_deg'])} receiver positions", color=MUTED, fontsize=10.5)
    verdict = "Joint criterion met" if scores["confirmed"] else "Joint criterion unmet"
    fig.text(.969, .916, verdict, ha="right", color=ORDERED if scores["confirmed"] else CONTROL,
             fontsize=11, weight="semibold")
    for x, y, title in (
        (.063, .858, "A  Joint recovery with two candidates"),
        (.553, .858, "B  Paired advantages over controls"),
        (.063, .411, "C  Recovery by geometry and observable"),
    ):
        fig.text(x, y, title, fontsize=12, color=INK, weight="semibold")
    fig.text(.063, .817, "Both paths must match in delay and signed Doppler.", fontsize=9, color=MUTED)
    fig.text(.063, .066, "Points are means with 95% intervals. The dashed line in A is the 35% protocol minimum.",
             fontsize=9, color=MUTED)
    fig.text(.063, .040, "Doppler-only and delay-only matches require agreement on that axis. Stress panels also differ in receiver angle.",
             fontsize=9, color=MUTED)
    return fig


def main():
    scores = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    fig = draw_figure(scores)
    fig.savefig(OUT / "result.png", dpi=210, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
