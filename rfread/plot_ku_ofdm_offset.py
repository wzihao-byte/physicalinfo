"""Plot R52 path attribution and the corrected empty-scene calibration."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


OUT = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "52"
INK = "#172d39"
MUTED = "#435761"
GRID = "#e4eaed"
BASE = "#8b969e"
RESIDUAL = "#007e75"
RAW = "#255f99"
SHUFFLED = "#a15832"
EMPTY = "#796093"
FAIL = "#a7522c"
METHODS = (
    ("subtracted", "Background subtracted", RESIDUAL, "o"),
    ("aligned_only", "No subtraction", RAW, "s"),
    ("phase_scramble", "Carrier phase shuffled", SHUFFLED, "D"),
    ("empty_sham", "Held empty frames", EMPTY, "^"),
)
MAIN_PANEL = "one_bin"
DIRECTION_FLOOR_M = .10
EMPTY_DRIFT_LIMIT_M = .45
EMPTY_SYMBOL_FRACTION = .90


def style(axis, grid, left=True):
    axis.spines[["top", "right"]].set_visible(False)
    if not left:
        axis.spines["left"].set_visible(False)
    axis.spines[["bottom", "left"]].set_color("#aebdc4")
    axis.tick_params(labelsize=9, colors=MUTED, length=3)
    if not left:
        axis.tick_params(axis="y", length=0, pad=8)
    axis.grid(axis=grid, color=GRID, linewidth=.65)
    axis.set_axisbelow(True)


def legend_marker(label, color, marker, hollow=False):
    return Line2D([], [], color=color, marker=marker, markerfacecolor="none" if hollow else color,
                  linestyle="none", markersize=5.7, label=label)


def paired_path_panel(axis, rows):
    style(axis, "both")
    axis.axvline(0., color=BASE, linewidth=.78, zorder=1)
    axis.axhline(0., color=BASE, linewidth=.78, zorder=1)
    axis.axhspan(-DIRECTION_FLOOR_M, DIRECTION_FLOOR_M, color="#eadfd6", alpha=.80, linewidth=0)
    bounds = [0.]
    styles = (METHODS[1], METHODS[0])
    for method, _, color, marker in styles:
        expected = [row["delta_m"] for row in rows if row[method]["peak_delta_m"] is not None]
        observed = [row[method]["peak_delta_m"] for row in rows if row[method]["peak_delta_m"] is not None]
        bounds.extend(expected + observed)
        axis.scatter(expected, observed, edgecolor=color, marker=marker,
                     s=32. if method == "aligned_only" else 26.,
                     facecolor="none" if method == "aligned_only" else color, linewidth=.9, alpha=.84, zorder=3)
    span = max(2., max(abs(value) for value in bounds) + .37)
    axis.plot([-span, span], [-span, span], color=BASE, linestyle=(0, (4, 3)), linewidth=.85, zorder=1)
    axis.set(xlim=(-span, span), ylim=(-span, span), aspect="equal", adjustable="box")
    axis.xaxis.set_major_locator(MaxNLocator(7, symmetric=True, integer=True))
    axis.yaxis.set_major_locator(MaxNLocator(7, symmetric=True, integer=True))
    axis.set_xlabel("Optical signed path change (m)")
    axis.set_ylabel("Radar signed peak change (m)")
    return [
        legend_marker(label, color, marker, hollow=(method == "aligned_only"))
        for method, label, color, marker in (METHODS[0], METHODS[1])
    ]


def geometry_panel(axis, scores):
    style(axis, "x", left=False)
    axis.axvline(0., color=BASE, linewidth=.85)
    axis.axvline(1., color=BASE, linewidth=.9, linestyle=(0, (3, 3)))
    bounds = [0., 1.]
    for position, (method, _, color, marker) in enumerate(METHODS):
        row = scores[method]
        value = row["mean_geometry_db"]
        interval = row["geometry_ci95_by_block_db"]
        if interval is not None:
            lower, upper = interval
            bounds.extend(interval)
            axis.hlines(position, lower, upper, color=color, linewidth=1.4, zorder=2)
            axis.vlines([lower, upper], position - .065, position + .065, color=color, linewidth=.85, zorder=2)
        if value is not None:
            bounds.append(value)
            axis.plot(value, position, color=color, marker=marker, markersize=5.6,
                      markeredgewidth=.6, markeredgecolor="white", linestyle="none", zorder=3)
        axis.text(1.115, position, f"{row['correct_direction']}/{row['comparisons']}",
                  transform=axis.get_yaxis_transform(), clip_on=False, color=color,
                  ha="center", va="center", fontsize=9.5, fontweight="medium")
    margin = max(.33, .09 * (max(bounds) - min(bounds)))
    axis.set_xlim(min(bounds) - margin, max(bounds) + margin)
    axis.set_yticks(range(len(METHODS)), [label for _, label, _, _ in METHODS])
    axis.set_ylim(len(METHODS) - .48, -.51)
    axis.set_xlabel("Same RF, correct minus swapped placement (dB)")
    axis.xaxis.set_major_locator(MaxNLocator(6))
    axis.text(1.115, 1.016, "Direction hits", ha="center", va="bottom", fontsize=9.2,
              color=MUTED, transform=axis.transAxes, clip_on=False)
    axis.text(1., 1.016, "+1 dB primary gate", color=MUTED, fontsize=8.,
              ha="left", va="bottom", transform=axis.get_xaxis_transform())


def calibration_axes(anchors, drift, calibration):
    rows = [(report, rx) for report in calibration["by_tx"] for rx in range(len(report["anchors_m"]))]
    style(anchors, "x", left=False)
    style(drift, "x", left=False)
    anchors.axvline(0., color=BASE, linewidth=.8, linestyle=(0, (3, 3)))
    drift.axvline(0., color=BASE, linewidth=.8)
    for boundary in (-EMPTY_DRIFT_LIMIT_M, EMPTY_DRIFT_LIMIT_M):
        drift.axvline(boundary, color=BASE, linewidth=.8, linestyle=(0, (3, 3)))

    detected_residuals = []
    all_drifts = []
    frame_symbols_accepted = 0
    frame_links = 0
    for row, (report, rx) in enumerate(rows):
        passed = report["passing_receivers"][rx]
        marker, color = ("o", RESIDUAL) if passed else ("x", FAIL)
        residual = report["centered_minus_optical_direct_m"][rx]
        if residual is not None:
            detected_residuals.append(residual)
            anchors.plot(residual, row, color=color, marker=marker, markersize=4.8, linestyle="none")
        shifts = [entry["median_shift_m"][rx] for entry in report["frames"] if entry["median_shift_m"][rx] is not None]
        if shifts:
            all_drifts.extend(shifts)
            drift.hlines(row, min(shifts), max(shifts), color=color, linewidth=1.35)
            drift.plot(np.median(shifts), row, color=color, marker=marker, markersize=4.7, linestyle="none")
        frame_symbols_accepted += sum(entry["valid_fraction"][rx] >= EMPTY_SYMBOL_FRACTION
                                      for entry in report["frames"])
        frame_links += len(report["frames"])

    for axis in (anchors, drift):
        axis.set_ylim(len(rows) - .46, -.53)
        axis.axhline(3.5, color=GRID, linewidth=.82)
    anchors.set_yticks(range(len(rows)), [f"TX {report['tx']} · RX {rx}" for report, rx in rows])
    anchors.set_xlabel("Corrected empty reference minus optical direct path (m)")
    anchor_range = max([.15, *(abs(value) for value in detected_residuals)]) + .035
    anchors.set_xlim(-anchor_range, anchor_range)
    anchors.xaxis.set_major_locator(MaxNLocator(6, symmetric=True))
    drift.set_yticks([])
    drift.set_xlabel("Frame median shift from its empty reference (m)")
    drift_range = max([EMPTY_DRIFT_LIMIT_M, *(abs(value) for value in all_drifts)]) + .047
    drift.set_xlim(-drift_range, drift_range)
    drift.xaxis.set_major_locator(MaxNLocator(5, symmetric=True))
    largest_shift = max(map(abs, all_drifts)) if all_drifts else None
    return frame_symbols_accepted, frame_links, largest_shift


def draw_figure(calibration, results=None, trials=None):
    have_score = calibration["passed"] and results is not None and trials is not None
    fig = plt.figure(figsize=(12.6, 9.25 if have_score else 6.1), facecolor="white")
    fig.suptitle("OFDM path changes after time-origin correction", x=.065, y=.973, ha="left",
                 fontsize=19, weight="semibold", color=INK)
    subtitle_y = .922 if have_score else .902
    fig.text(.065, subtitle_y, f"Fixed correction from prior empty data   {calibration['origin_samples']} samples"
             f"  ·  {calibration['origin_m']:.2f} m of light-equivalent delay", fontsize=10.2, color=MUTED)
    if have_score:
        checks = results["checks"]
        status = f"Target decision   {sum(checks.values())}/{len(checks)} criteria met"
        status_color = RESIDUAL if results["confirmed"] else FAIL
    else:
        status = "New empty calibration passed" if calibration["passed"] else "New empty calibration failed"
        status_color = RESIDUAL if calibration["passed"] else FAIL
    fig.text(.957, subtitle_y, status, color=status_color, ha="right", fontsize=10.1, weight="semibold")

    if have_score:
        scatter = fig.add_axes([.123, .453, .328, .357])
        controls = fig.add_axes([.682, .482, .220, .295])
        anchors = fig.add_axes([.148, .126, .341, .168])
        drift = fig.add_axes([.591, .126, .361, .168])
        rows = trials[MAIN_PANEL]
        main = results["comparisons"][MAIN_PANEL]
        handles = paired_path_panel(scatter, rows)
        geometry_panel(controls, main)
        fig.text(.065, .874, "A  Signed change at held-out placements", fontsize=12, weight="semibold", color=INK)
        fig.text(.543, .874, "B  Geometry advantage and direction controls", fontsize=12, weight="semibold", color=INK)
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.064, .840),
                   ncol=2, frameon=False, fontsize=8.8, labelcolor=MUTED,
                   columnspacing=1.1, handletextpad=.35)
        fig.text(.543, .836, "Points are means. Spans show 95% placement-block intervals.",
                 fontsize=8.7, color=MUTED)
        positive = sum(row["delta_m"] > 0. for row in rows)
        available = sum(row["subtracted"]["peak_delta_m"] is not None for row in rows)
        majority = max(positive, len(rows) - positive)
        fig.text(.065, .393, f"Residual peaks present for {available}/{len(rows)} comparisons. "
                 f"Best constant direction {majority}/{len(rows)}.", fontsize=8.55, color=MUTED)
        rx = main["subtracted"]["mean_same_side_rx_swap_db"]
        if rx is not None:
            fig.text(.543, .393, f"Residual advantage over same-side RX mapping swap   {rx:+.2f} dB",
                     fontsize=8.65, color=MUTED)
        heading = "C  Independent empty-scene timing check"
        section_y = .350
    else:
        anchors = fig.add_axes([.150, .259, .340, .491])
        drift = fig.add_axes([.591, .259, .361, .491])
        heading = "Independent empty-scene timing check"
        section_y = .845

    eligible, frame_links, largest_shift = calibration_axes(anchors, drift, calibration)
    fig.text(.065, section_y, heading, color=INK, fontsize=12, weight="semibold")
    passed = calibration["same_side_links_passed"]
    calibration_caption = (
        f"{passed}/4 same-side links passed. {eligible}/{frame_links} frame and link combinations"
        " retained at least 90% of pilot symbols."
    )
    if largest_shift is not None:
        calibration_caption += f" Maximum absolute frame shift {largest_shift:.3f} m."
    fig.text(.065, section_y - (.027 if have_score else .038), calibration_caption, fontsize=8.8, color=MUTED)
    if have_score:
        fig.text(.065, .052, "Optical endpoints clear the direct path and each other by at least 1.514 m. "
                 "A radar change within ±0.10 m or missing counts as a missed direction.",
                 fontsize=8.65, color=MUTED)
        fig.text(.065, .029, "The empty controls were recorded in one block after all target placements.",
                 fontsize=8.65, color=MUTED)
    else:
        text = ("Target attribution scoring is pending." if calibration["passed"]
                else "The round stopped at the empty gate. Target frames remained unopened.")
        fig.text(.065, .090, text, fontsize=9.2, color=MUTED)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="Directory with the calibration and optional target score.")
    args = parser.parse_args()
    calibration = json.loads((args.out / "calibration.json").read_text(encoding="utf-8"))
    score_path = args.out / "results.json"
    trials_path = args.out / "trials.json"
    results = json.loads(score_path.read_text(encoding="utf-8")) if score_path.exists() else None
    trials = json.loads(trials_path.read_text(encoding="utf-8")) if trials_path.exists() else None
    figure = draw_figure(calibration, results, trials)
    figure.savefig(args.out / "result.png", dpi=210, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()

