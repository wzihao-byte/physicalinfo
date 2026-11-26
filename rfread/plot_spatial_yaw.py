"""Plot the locked spatial-yaw accuracy, utility, and held-out stress comparisons."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


OUT = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "46"
INK = "#172d39"
MUTED = "#435761"
GRID = "#e4eaed"
BASELINE = "#829097"
ANALYTIC = "#007f78"
FIXED = "#627180"
LEARNED = "#125da6"
CONTROL = "#b65b25"
HARDWARE = "#765592"

ACCURACY_ROWS = (
    ("bayes_adaptive_forced", "Adaptive Bayes, 2 looks", ANALYTIC, "o"),
    ("best_fixed_forced", "Best fixed yaw, 2 looks", FIXED, "s"),
    ("best_second_only", "Best second look only", FIXED, "^"),
    ("fixed_forced_0", "No turn, 2 looks", FIXED, "s"),
    ("learned", "Learned policy", LEARNED, "o"),
    ("learned_rf_masked", "RF masked", CONTROL, "D"),
    ("learned_fake_yaw", "Turn reported only", CONTROL, "D"),
    ("passive_half_wave", "Half-wave, 1 look", HARDWARE, "^"),
)
RETURN_ROWS = (
    ("bayes_adaptive_optional", "Adaptive Bayes", ANALYTIC, "o"),
    ("best_fixed_optional", "Best fixed yaw", FIXED, "s"),
    ("learned", "Learned policy", LEARNED, "o"),
    ("learned_yaw_bayes_report", "Learned yaw + Bayes report", LEARNED, "D"),
    ("bayes_yaw_learned_report", "Bayes yaw + learned report", ANALYTIC, "D"),
    ("immediate_guess", "Immediate guess", CONTROL, "s"),
)
STRESS_PANELS = (
    ("primary", "Single return"),
    ("noise", "Higher noise"),
    ("clutter_025", "Extra return\n0.25×"),
    ("clutter_070", "Extra return\n0.70×"),
    ("clutter_130", "Extra return\n1.30×"),
)


def style_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color("#aebdc4")
    axis.tick_params(labelsize=9, colors=MUTED, length=3)
    axis.set_axisbelow(True)


def horizontal_intervals(axis, panel, rows, metric, null):
    style_axis(axis)
    axis.spines["left"].set_visible(False)
    axis.axvline(null, color=BASELINE, linewidth=.95, linestyle=(0, (3, 3)), zorder=1)
    axis.grid(axis="x", color=GRID, linewidth=.65)
    bounds = [null]
    for y, (key, _, color, marker) in enumerate(rows):
        mean, lo, hi = panel[key][metric]
        bounds.extend((mean, lo, hi))
        axis.hlines(y, lo, hi, color=color, linewidth=1.45, zorder=2)
        axis.vlines([lo, hi], y - .14, y + .14, color=color, linewidth=1., zorder=2)
        axis.plot(mean, y, marker=marker, markersize=4.6, color=color, linestyle="none",
                  markeredgecolor="white", markeredgewidth=.65, zorder=3)
    axis.set_yticks(range(len(rows)), [label for _, label, _, _ in rows])
    axis.set_ylim(len(rows) - .48, -.52)
    axis.tick_params(axis="y", length=0, pad=7)
    for tick, (_, _, color, _) in zip(axis.get_yticklabels(), rows):
        tick.set_color(color)
    return min(bounds), max(bounds)


def stress_intervals(axis, panels):
    style_axis(axis)
    axis.axhline(0, color=BASELINE, linewidth=.95, linestyle=(0, (3, 3)), zorder=1)
    axis.grid(axis="y", color=GRID, linewidth=.65)
    comparisons = (
        ("bayes_adaptive_optional", "Adaptive Bayes", ANALYTIC, "o", -.20),
        ("best_fixed_optional", "Best fixed yaw", FIXED, "s", 0.),
        ("learned", "Learned policy", LEARNED, "D", .20),
    )
    bounds = [0.]
    for method, label, color, marker, shift in comparisons:
        for idx, (panel, _) in enumerate(STRESS_PANELS):
            mean, lo, hi = panels[panel][method]["net_return"]
            bounds.extend((mean, lo, hi))
            x = idx + shift
            axis.vlines(x, lo, hi, linewidth=1.4, color=color, zorder=2)
            axis.hlines([lo, hi], x - .028, x + .028, linewidth=1., color=color, zorder=2)
            axis.plot(x, mean, marker=marker, markersize=5.2, color=color, linestyle="none",
                      markeredgecolor="white", markeredgewidth=.75,
                      label=label if idx == 0 else None, zorder=3)
    axis.set_xlim(-.52, len(STRESS_PANELS) - .48)
    axis.set_ylim(min(bounds) - .07, max(bounds) + .08)
    axis.set_xticks(range(len(STRESS_PANELS)), [label for _, label in STRESS_PANELS])
    axis.yaxis.set_major_locator(MaxNLocator(5))
    axis.set_ylabel("Net return")
    axis.legend(loc="lower right", bbox_to_anchor=(1.005, 1.02), ncol=3, frameon=False,
                markerscale=.92, handletextpad=.3, columnspacing=1.3, labelcolor=MUTED, fontsize=9)


def draw_figure(scores):
    panels = scores["panels"]
    primary = panels["primary"]
    fig = plt.figure(figsize=(11.7, 7.8), facecolor="white")
    accuracy = fig.add_axes([.218, .53, .278, .285])
    returns = fig.add_axes([.696, .53, .272, .285])
    stress = fig.add_axes([.106, .137, .862, .241])

    low, _ = horizontal_intervals(accuracy, primary, ACCURACY_ROWS, "accuracy", .5)
    accuracy.set_xlim(min(.46, low - .025), 1.015)
    accuracy.xaxis.set_major_locator(MaxNLocator(6))
    accuracy.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    accuracy.set_xlabel("Left/right accuracy")

    low, high = horizontal_intervals(returns, primary, RETURN_ROWS, "net_return", 0)
    returns.set_xlim(min(-.04, low - .04), min(1.04, high + .055))
    returns.xaxis.set_major_locator(MaxNLocator(5))
    returns.set_xlabel("Net return per episode")

    stress_intervals(stress, panels)

    fig.suptitle("Resolving spatial aliases with one radar turn", x=.062, y=.964, ha="left",
                 fontsize=19, weight="semibold", color=INK)
    fig.text(.063, .909, "Held-out simulations with equal target range and an initially ambiguous phase",
             fontsize=10.5, color=MUTED)
    for x, y, title in (
        (.063, .856, "A  Bearing accuracy"),
        (.542, .856, "B  Utility with optional probing"),
        (.063, .406, "C  Noise and same-range returns"),
    ):
        fig.text(x, y, title, fontsize=12, weight="semibold", color=INK)
    fig.text(.063, .052, "Points show means and lines show 95% intervals. Dashed lines mark chance accuracy or zero return.",
             fontsize=9, color=MUTED)
    fig.text(.063, .027, "Extra return labels give amplitude relative to the target. Net return includes the probe and turn cost.",
             fontsize=9, color=MUTED)
    return fig


def main():
    score = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    figure = draw_figure(score)
    figure.savefig(OUT / "result.png", dpi=210, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
