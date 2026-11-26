"""Plot held-out layered-path classification, action selection, and stress results."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter
import numpy as np


OUT = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "49"
INK = "#172d39"
MUTED = "#435761"
GRID = "#e4eaed"
REFERENCE = "#849197"
PHASE = "#007f78"
TIMING = "#215b9a"
FIXED = "#65558b"
LEARNED = "#b6542d"
MODES = (("timing", "Timing", TIMING, "s", -.13), ("phase", "77 GHz phase", PHASE, "o", .13))
BANDS = ("0.60–0.82", "1.50–1.80", "2.05–2.30")
ACTION_LABELS = ("Stop", "0 m", "0.15 m", "0.30 m", "0.60 m")
ACTION_COLORS = ("#d9e2e8", "#7e8792", "#bb7a37", "#576aa3", "#00867e")
PRESSURES = (
    ("primary", "Primary"),
    ("noise", "2× noise"),
    ("spacing", "±5% spacing"),
    ("uniform_phase", "Unknown\nphase"),
    ("clutter", "0.8× static\necho"),
)


def style_axis(axis, grid_axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color("#aebdc4")
    axis.tick_params(labelsize=9, colors=MUTED, length=3)
    axis.grid(axis=grid_axis, color=GRID, linewidth=.65)
    axis.set_axisbelow(True)


def marker_handle(label, color, marker):
    return Line2D([], [], color=color, marker=marker, linestyle="none",
                  markersize=5.8, label=label)


def dot_interval(axis, category, summary, color, marker, horizontal=False):
    value, low, high = summary
    if horizontal:
        axis.hlines(category, low, high, color=color, linewidth=1.45, zorder=2)
        axis.vlines([low, high], category - .06, category + .06, color=color, linewidth=.85, zorder=2)
        x, y = value, category
    else:
        axis.vlines(category, low, high, color=color, linewidth=1.45, zorder=2)
        axis.hlines([low, high], category - .025, category + .025, color=color, linewidth=.85, zorder=2)
        x, y = category, value
    axis.plot(x, y, marker=marker, color=color, linestyle="none", markersize=5.5,
              markeredgecolor="white", markeredgewidth=.63, zorder=3)
    return summary


def show_primary(axis, primary, rows, metric, null):
    style_axis(axis, "x")
    axis.spines["left"].set_visible(False)
    axis.axvline(null, color=REFERENCE, linewidth=.9, linestyle=(0, (3, 3)))
    values = [null]
    for y, (label, selector) in enumerate(rows):
        for mode, _, color, marker, shift in MODES:
            method = primary[mode].get(selector[mode] if isinstance(selector, dict) else selector)
            if method is not None:
                values.extend(dot_interval(axis, y + shift, method[metric], color, marker, horizontal=True))
    axis.set_yticks(range(len(rows)), [label for label, _ in rows])
    axis.set_ylim(len(rows) - .5, -.5)
    axis.tick_params(axis="y", length=0, pad=8)
    return min(values), max(values)


def show_actions(axis, phase):
    style_axis(axis, "y")
    methods = [("analytic_optional", "B")]
    methods.append(("learned", "L") if "learned" in phase else ("analytic_forced", "F"))
    for group in range(len(BANDS)):
        for (method, short), shift in zip(methods, (-.19, .19)):
            shares = phase[method]["by_band"][group]["fraction_action"]
            x = group + shift
            base = 0.
            for fraction, color in zip(shares, ACTION_COLORS):
                axis.bar(x, fraction, bottom=base, width=.29, color=color, edgecolor="white", linewidth=.46)
                base += fraction
            axis.text(x, 1.035, short, ha="center", va="bottom", color=MUTED, fontsize=8.1, clip_on=False)
    axis.set_ylim(0., 1.015)
    axis.set_xlim(-.59, len(BANDS) - .41)
    axis.set_yticks(np.linspace(0., 1., 5))
    axis.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
    axis.set_xticks(range(len(BANDS)), BANDS)
    axis.set_xlabel("Magnitude of normal-equivalent shift (mm)")
    axis.set_ylabel("Share of episodes", color=MUTED)
    return [Patch(facecolor=color, label=label) for label, color in zip(ACTION_LABELS, ACTION_COLORS)]


def show_pressure(axis, modes, fixed):
    style_axis(axis, "y")
    axis.axhline(0., color=REFERENCE, linewidth=.9, linestyle=(0, (3, 3)))
    series = [
        ("phase", "analytic_optional", "Phase Bayes", PHASE, "o", -.24),
        ("phase", fixed["phase"], "Phase train-best fixed", FIXED, "^", -.08),
        ("timing", "analytic_optional", "Timing Bayes", TIMING, "s", .08),
    ]
    if "learned" in modes["phase"]["primary"]["methods"]:
        series.append(("phase", "learned", "Phase learned", LEARNED, "D", .24))
    values = [0.]
    for mode, method, _, color, marker, shift in series:
        for x, (panel, _) in enumerate(PRESSURES):
            if panel in modes[mode]:
                metrics = modes[mode][panel]["methods"][method]
                values.extend(dot_interval(axis, x + shift, metrics["net_return"], color, marker))
    axis.set_xticks(range(len(PRESSURES)), [label for _, label in PRESSURES])
    axis.set_xlim(-.53, len(PRESSURES) - .46)
    axis.set_ylim(min(-.08, min(values) - .055), max(values) + .08)
    axis.yaxis.set_major_locator(MaxNLocator(5))
    axis.set_ylabel("Net return per episode", color=MUTED)
    return [marker_handle(label, color, marker) for _, _, label, color, marker, _ in series]


def draw_figure(scores, benchmark):
    modes = scores["modes"]
    primary = {mode: panels["primary"]["methods"] for mode, panels in modes.items()}
    offsets = scores["baselines_m"]
    fixed = {
        mode: f"fixed_optional_{benchmark['integrated_values'][mode]['best_fixed_optional']['action_index']}"
        for mode in modes
    }
    accuracy_rows = [
        (f"Fixed {offset:.2f} m", f"fixed_forced_{i}") for i, offset in enumerate(offsets)
    ] + [
        ("Adaptive Bayes, two looks", "analytic_forced"),
        ("RF masked", "analytic_masked"),
        ("Offset sham", "analytic_sham"),
    ]
    return_rows = [
        ("Adaptive Bayes", "analytic_optional"),
        ("Train-best fixed", fixed),
        ("Largest fixed, two looks", f"fixed_forced_{len(offsets) - 1}"),
        ("Guess immediately", "guess"),
    ]
    if any("learned" in methods for methods in primary.values()):
        accuracy_rows.insert(len(offsets) + 1, ("Learned policy", "learned"))
        return_rows.insert(3, ("Learned policy", "learned"))

    fig = plt.figure(figsize=(12.7, 8.9), facecolor="white")
    accuracy = fig.add_axes([.200, .584, .289, .237])
    returns = fig.add_axes([.694, .584, .266, .237])
    actions = fig.add_axes([.104, .142, .372, .250])
    pressure = fig.add_axes([.611, .142, .353, .250])

    left, _ = show_primary(accuracy, primary, accuracy_rows, "accuracy", .5)
    accuracy.set_xlim(min(.47, left - .02), 1.015)
    accuracy.xaxis.set_major_locator(MultipleLocator(.10))
    accuracy.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))
    accuracy.set_xlabel("Cause classification accuracy")

    left, right = show_primary(returns, primary, return_rows, "net_return", 0.)
    returns.set_xlim(min(-.05, left - .045), max(.60, right + .07))
    returns.xaxis.set_major_locator(MaxNLocator(5))
    returns.set_xlabel("Net return per episode")

    action_handles = show_actions(actions, primary["phase"])
    pressure_handles = show_pressure(pressure, modes, fixed)
    mode_handles = [marker_handle(label, color, marker) for _, label, color, marker, _ in MODES]

    fig.suptitle("Separating plate motion from dielectric change", x=.063, y=.967, ha="left",
                 fontsize=19, weight="semibold", color=INK)
    fig.text(.064, .924, "Both simulated modes start with a normal-incidence timing look that is identical for both causes",
             fontsize=10.5, color=MUTED)
    for x, y, title in (
        (.063, .874, "A  What the second look resolves"),
        (.546, .874, "B  Return after acquisition cost"),
        (.063, .486, "C  Phase policy choices by shift size"),
        (.546, .486, "D  Pressure on the frozen policies"),
    ):
        fig.text(x, y, title, fontsize=12, weight="semibold", color=INK)

    fig.legend(handles=mode_handles, loc="center left", bbox_to_anchor=(.063, .847),
               ncol=2, frameon=False, labelcolor=MUTED, fontsize=8.9)
    fig.legend(handles=action_handles, loc="center left", bbox_to_anchor=(.063, .453),
               ncol=5, frameon=False, labelcolor=MUTED, fontsize=8.7,
               columnspacing=.9, handletextpad=.35, handlelength=1.2)
    phase_learned = "learned" in primary["phase"]
    label = "B  Bayes with stopping     L  learned" if phase_learned else "B  Bayes with stopping     F  Bayes, two looks"
    fig.text(.105, .413, label, fontsize=8.8, color=MUTED)
    fig.legend(handles=pressure_handles, loc="center left", bbox_to_anchor=(.551, .437),
               ncol=2, frameon=False, labelcolor=MUTED, fontsize=8.7,
               columnspacing=.75, handletextpad=.38, handlelength=1.2)

    timing_delta = modes["timing"]["primary"]["paired"]["largest_fixed_minus_normal_accuracy"]
    phase_delta = modes["phase"]["primary"]["paired"]["analytic_minus_best_fixed_accuracy"]
    fig.text(.064, .517, format_gain("Largest minus zero offset, timing", timing_delta),
             fontsize=8.9, color=MUTED)
    fig.text(.546, .517, format_gain("Adaptive minus best fixed, phase", phase_delta),
             fontsize=8.9, color=MUTED)
    fig.text(.064, .054, "Points show means with 95% bootstrap intervals. Dashed lines mark chance accuracy or zero return.",
             fontsize=9, color=MUTED)
    fig.text(.064, .029, "Train-best fixed uses the frozen analytic prior. Unknown phase and the added static echo apply to phase only.",
             fontsize=9, color=MUTED)
    return fig


def format_gain(label, interval):
    point, low, high = (number * 100. for number in interval)
    return f"{label}   {point:+.1f} pp [{low:+.1f}, {high:+.1f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="Directory containing results and benchmark JSON.")
    args = parser.parse_args()
    scores = json.loads((args.out / "results.json").read_text(encoding="utf-8"))
    benchmark = json.loads((args.out / "benchmark.json").read_text(encoding="utf-8"))
    figure = draw_figure(scores, benchmark)
    figure.savefig(args.out / "result.png", dpi=210, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()

