"""Plot the locked KU OFDM blank gate and an optional independent delay audit."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np


OUT = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "51"
INK = "#172d39"
MUTED = "#435761"
GRID = "#e4eaed"
LINE = "#8b969e"
ORIGINAL = "#a7522c"
AUDIT = "#007c76"
WINDOW = "#f6e9de"
SEARCH_HALF_WIDTH_M = 64.
MIN_GAIN_FRACTION = .10
MIN_VALID_SYMBOL_FRACTION = .90


def style(axis):
    axis.spines[["left", "top", "right"]].set_visible(False)
    axis.spines["bottom"].set_color("#aebdc4")
    axis.tick_params(labelsize=9, colors=MUTED, length=3)
    axis.tick_params(axis="y", length=0, pad=7)
    axis.grid(axis="x", color=GRID, linewidth=.65)
    axis.set_axisbelow(True)


def handle(color, marker, label):
    return Line2D([], [], marker=marker, color=color, linestyle="none", markersize=6.3, label=label)


def plot_points(axis, position, values, color, marker):
    if not values:
        return
    median = np.median(values)
    axis.hlines(position, min(values), max(values), color=color, linewidth=1.4, zorder=2)
    axis.plot(median, position, marker=marker, linestyle="none", markersize=5.7,
              color=color, markeredgewidth=.65, markeredgecolor="white", zorder=3)


def by_link(rows, field):
    values = defaultdict(list)
    for row in rows:
        value = row.get(field)
        if value is not None and np.isfinite(value):
            values[row["tx"], row["rx"]].append(value)
    return values


def delay_panel(axis, links, original, expanded):
    style(axis)
    axis.axvspan(-SEARCH_HALF_WIDTH_M, SEARCH_HALF_WIDTH_M, color=WINDOW, zorder=0)
    for position, link in enumerate(links):
        plot_points(axis, position, [original[link]], ORIGINAL, "o")
        plot_points(axis, position, expanded.get(link), AUDIT, "D")
    max_path = max([SEARCH_HALF_WIDTH_M, *original.values(), *(max(items) for items in expanded.values())])
    axis.set_xlim(-82., max_path + 27.)
    axis.set_yticks(range(len(links)), [f"TX {tx}   ·   RX {rx}" for tx, rx in links])
    axis.set_ylim(len(links) - .47, -.54)
    axis.set_xlabel("Light-equivalent delay before timing calibration (m)")
    axis.axhline(3.5, color=GRID, linewidth=.85)


def audit_power_panel(axis, links, original, expanded):
    style(axis)
    axis.axvline(MIN_GAIN_FRACTION, color=LINE, linewidth=.95, linestyle=(0, (3, 3)))
    for position, link in enumerate(links):
        plot_points(axis, position, original.get(link), ORIGINAL, "o")
        plot_points(axis, position, expanded.get(link), AUDIT, "D")
    axis.set_xscale("log")
    medians = [value for series in original.values() for value in series if value > 0.]
    axis.set_xlim(min(1e-5, min(medians) / 1.6) if medians else 1e-5, 1.25)
    axis.set_xticks([1e-5, 1e-4, 1e-3, .01, .10, 1.], ["0.001%", "0.01%", "0.1%", "1%", "10%", "100%"])
    axis.set_yticks([])
    axis.set_ylim(len(links) - .47, -.54)
    axis.set_xlabel("Hann reference peak / link power")
    axis.text(MIN_GAIN_FRACTION, 1.02, "Frozen minimum", transform=axis.get_xaxis_transform(),
              ha="center", va="bottom", fontsize=8.5, color=MUTED)
    axis.axhline(3.5, color=GRID, linewidth=.85)


def valid_fraction_panel(axis, links, all_frames):
    style(axis)
    axis.axvline(MIN_VALID_SYMBOL_FRACTION, color=LINE, linewidth=.95, linestyle=(0, (3, 3)))
    for position, (tx, rx) in enumerate(links):
        plot_points(axis, position, [row["valid_fraction"][rx] for row in all_frames[tx]], ORIGINAL, "o")
    axis.set_xlim(-.02, 1.02)
    axis.set_yticks([])
    axis.set_ylim(len(links) - .47, -.54)
    axis.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))
    axis.set_xlabel("Usable symbols per frame and link")
    axis.text(MIN_VALID_SYMBOL_FRACTION, 1.02, "Frozen minimum",
              transform=axis.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5, color=MUTED)
    axis.axhline(3.5, color=GRID, linewidth=.85)


def draw_figure(calibration, audit=None):
    original = {(row["tx"], rx): value for row in calibration["by_tx"]
                for rx, value in enumerate(row["anchors_m"])}
    all_frames = {row["tx"]: row["frames"] for row in calibration["by_tx"]}
    links = sorted(original)
    diagnostics = (audit or {}).get("independent_blank_iq", {})
    original_power = by_link(diagnostics.get("blank_frame_link_checks", []), "median_local_peak_gain_fraction")
    broad_rows = diagnostics.get("posthoc_full_signed_delay", [])
    broad_paths = by_link(broad_rows, "median_peak_m")
    broad_power = by_link(broad_rows, "median_gain_fraction")
    show_audit = all(group for group in (original_power, broad_paths, broad_power))

    fig = plt.figure(figsize=(12.3, 7.1), facecolor="white")
    delay_axis = fig.add_axes([.183, .277, .365, .466])
    power_axis = fig.add_axes([.610, .277, .340, .466])
    delay_panel(delay_axis, links, original, broad_paths)
    if show_audit:
        audit_power_panel(power_axis, links, original_power, broad_power)
    else:
        valid_fraction_panel(power_axis, links, all_frames)

    fig.suptitle("The frozen empty-scene timing gate", x=.065, y=.972, ha="left",
                 color=INK, fontsize=19, weight="semibold")
    frame_count = sum(len(rows) for rows in all_frames.values())
    frame_links = sum(len(row["valid_fraction"]) for frames in all_frames.values() for row in frames)
    zero_usable = sum(value == 0. for frames in all_frames.values() for row in frames
                      for value in row["valid_fraction"])
    fig.text(.065, .912, f"KU Leuven OFDM  ·  {frame_count} empty frames  ·  {zero_usable}/{frame_links} frame and link combinations had zero usable symbols",
             color=MUTED, fontsize=10.2)
    qualified = calibration["same_side_links_passed"]
    fig.text(.952, .912, f"{qualified}/4 same-side links passed", ha="right",
             color=AUDIT if calibration["passed"] else ORIGINAL, fontsize=10.2, weight="semibold")
    fig.text(.065, .853, "A  Location of the calibration peak", color=INK, fontsize=12, weight="semibold")
    title = "B  Signal strength at the candidate peaks" if show_audit else "B  Frozen symbol-coverage gate"
    fig.text(.601, .853, title, color=INK, fontsize=12, weight="semibold")

    handles = [Patch(facecolor=WINDOW, label="Frozen ±64 m search"), handle(ORIGINAL, "o", "Frozen search peak")]
    if show_audit:
        handles.append(handle(AUDIT, "D", "Broad empty-only audit"))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.064, .814), ncol=len(handles),
               frameon=False, labelcolor=MUTED, fontsize=8.8, columnspacing=1.15, handletextpad=.4)
    fig.text(.065, .126, "Before calibration, the delay coordinate includes the acquisition timing offset. "
             "Each row identifies one transmitter–receiver link.",
             color=MUTED, fontsize=9.)
    if show_audit:
        fig.text(.065, .091, "The full-delay audit used the same empty frames after the frozen gate ran. "
                 "Points show the median and spans cover the available frame medians.",
                 color=MUTED, fontsize=9.)
    if not calibration["passed"]:
        fig.text(.065, .056, "The round stopped at the empty-scene gate. Target frames remained unopened.",
                 color=MUTED, fontsize=9.)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="Directory with calibration and optional audit JSON.")
    args = parser.parse_args()
    calibration = json.loads((args.out / "calibration.json").read_text(encoding="utf-8"))
    audit_path = args.out / "audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else None
    figure = draw_figure(calibration, audit)
    figure.savefig(args.out / "result.png", dpi=210, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()

