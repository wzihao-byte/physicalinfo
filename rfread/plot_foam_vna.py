"""Plot fixed-plate echo delays, repeat drift, and the independent range check."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


OUT = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "48"
MATERIALS = ("EPE3", "EPS1", "EPS3")
INK = "#172d39"
MUTED = "#435761"
GRID = "#e4eaed"
BASE = "#87959c"
BACK = "#007678"
FRONT = "#215b9a"
ENVELOPE_NARROW = "#75569b"
BRACKET = "#496c87"
REPEAT = "#ad552a"


BACK_READOUTS = (
    ("peak_ps", "Power peak", BACK, "o", -.36),
    ("envelope_50_ps", "Envelope ±50 ps", FRONT, "s", -.18),
    ("envelope_35_ps", "Envelope ±35 ps", ENVELOPE_NARROW, "^", 0.),
    ("bracketed_drift_ps", "Bracketing bare scans", BRACKET, "D", .18),
)


def style_axis(axis):
    axis.spines[["left", "right", "top"]].set_visible(False)
    axis.spines["bottom"].set_color("#aebdc4")
    axis.tick_params(labelsize=9, colors=MUTED, length=3)
    axis.tick_params(axis="y", length=0, pad=7)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID, linewidth=.65)
    axis.axvline(0, color=BASE, linewidth=.9, linestyle=(0, (3, 3)), zorder=1)
    axis.set_yticks(range(len(MATERIALS)), MATERIALS)
    axis.set_ylim(len(MATERIALS) - .5, -.52)


def marker_handle(label, color, marker):
    return Line2D([], [], color=color, marker=marker, linestyle="none", markersize=5.8, label=label)


def point(axis, y, x, color, marker):
    axis.plot(x, y, color=color, marker=marker, linestyle="none", markersize=5.3,
              markeredgecolor="white", markeredgewidth=.6, zorder=3)


def interval(axis, y, estimate, color, marker, origin=0.):
    value = estimate["median"]
    if value is None:
        return []
    value -= origin
    low, high = (end - origin for end in estimate["ci95"])
    axis.hlines(y, low, high, color=color, linewidth=1.35, zorder=2)
    axis.vlines([low, high], y - .061, y + .061, color=color, linewidth=.95, zorder=2)
    point(axis, y, value, color, marker)
    return [value, low, high]


def plot_back(axis, materials):
    style_axis(axis)
    values = [0.]
    for i, material in enumerate(MATERIALS):
        back = materials[material]["back"]
        for key, _, color, marker, offset in BACK_READOUTS:
            values.extend(interval(axis, i + offset, back[key], color, marker))
        repeat = back["bare_repeat_abs_q95_ps"]
        if repeat is not None:
            point(axis, i + .36, repeat, REPEAT, "v")
            values.append(repeat)
        apparent = back["plate_apparent_mm"]["median"]
        if apparent is not None:
            axis.text(1.022, i, f"{apparent:+.2f} mm", transform=axis.get_yaxis_transform(),
                      ha="left", va="center", fontsize=9.3, color=INK, weight="semibold")
    axis.set_xlim(min(values) - .6, max(values) + 1.05)
    axis.set_xlabel("Foam minus bare echo delay (ps)")
    axis.xaxis.set_major_locator(MaxNLocator(7))
    return [marker_handle(label, color, marker) for _, label, color, marker, _ in BACK_READOUTS] + [
        marker_handle("Bare repeat 95th percentile", REPEAT, "v")
    ]


def plot_planes(axis, materials):
    style_axis(axis)
    values = [0.]
    for i, material in enumerate(MATERIALS):
        back, front = (materials[material][plane] for plane in ("back", "front_late"))
        values.extend(interval(axis, i - .19, back["peak_ps"], BACK, "o"))
        values.extend(interval(axis, i, front["peak_ps"], FRONT, "s"))
        repeat = front["bare_repeat_abs_q95_ps"]
        if repeat is not None:
            point(axis, i + .19, repeat, REPEAT, "v")
            values.append(repeat)
    axis.set_xlim(min(values) - .6, max(values) + 1.05)
    axis.set_xlabel("Foam minus bare peak delay (ps)")
    axis.xaxis.set_major_locator(MaxNLocator(5))
    return [
        marker_handle("Back peak", BACK, "o"),
        marker_handle("Front late peak", FRONT, "s"),
        marker_handle("Front bare repeat", REPEAT, "v"),
    ]


def plot_geometry(axis, materials):
    style_axis(axis)
    values = [0.]
    for i, material in enumerate(MATERIALS):
        section = materials[material]
        reference = section["physical_reference"]
        thickness = reference["thickness_mm"]
        spread = reference["thickness_reported_spread_mm"]
        values.extend((-spread, spread))
        axis.fill_between([-spread, spread], i - .16, i + .16, color="#e6edf3", zorder=0)
        values.extend(interval(axis, i, section["front_late"]["bare_position_mm"], FRONT, "o", origin=thickness))
    axis.set_xlim(min(values) - .075, max(values) + .075)
    axis.set_xlabel("Front bare radar range minus thickness (mm)")
    axis.xaxis.set_major_locator(MaxNLocator(5))


def draw_figure(scores):
    materials = scores["materials"]
    figure = plt.figure(figsize=(11.9, 8.2), facecolor="white")
    back = figure.add_axes([.108, .563, .788, .222])
    planes = figure.add_axes([.118, .184, .337, .204])
    geometry = figure.add_axes([.615, .184, .344, .204])
    back_handles = plot_back(back, materials)
    planes_handles = plot_planes(planes, materials)
    plot_geometry(geometry, materials)

    figure.suptitle("Foam and the apparent range of a fixed plate", x=.061, y=.968, ha="left",
                    fontsize=19, color=INK, weight="semibold")
    figure.text(.061, .920, "Three specimens measured with calibrated VNA reflection traces",
                fontsize=10.5, color=MUTED)
    passed = scores["confirmed"]
    figure.text(.962, .923, "Relative-delay criterion met" if passed else "Relative-delay criterion unmet",
                ha="right", fontsize=10.5, color=BACK if passed else REPEAT, weight="semibold")
    for x, y, title in (
        (.061, .871, "A  Back reference plane"),
        (.061, .462, "B  Comparison across reference planes"),
        (.574, .462, "C  Independent front-plane range check"),
    ):
        figure.text(x, y, title, fontsize=12, color=INK, weight="semibold")
    figure.legend(handles=back_handles, loc="center left", bbox_to_anchor=(.060, .827), ncol=5,
                  frameon=False, labelcolor=MUTED, handletextpad=.4, columnspacing=1.4, fontsize=8.8)
    figure.text(.974, .795, "Air-equivalent shift", ha="right", fontsize=8.6, color=MUTED)
    figure.legend(handles=planes_handles, loc="center left", bbox_to_anchor=(.060, .422), ncol=3,
                  frameon=False, labelcolor=MUTED, handletextpad=.4, columnspacing=.95, fontsize=8.6)
    figure.text(.575, .420, "Bare echo range compared with mechanical thickness", fontsize=9, color=MUTED)

    figure.text(.061, .088, "Whiskers show 95% within-specimen bootstrap intervals around medians. "
                "Bracketing uses four pairs and direct comparisons use five.", fontsize=9, color=MUTED)
    figure.text(.061, .059, "Bare repeat markers summarize absolute changes across ten bare-scan pairs. "
                "Shading in C shows reported thickness spread.", fontsize=9, color=MUTED)
    return figure


def main():
    scores = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    figure = draw_figure(scores)
    figure.savefig(OUT / "result.png", dpi=210, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
