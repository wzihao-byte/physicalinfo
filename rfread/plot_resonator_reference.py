"""Plot paired simulated RF readouts from the round 56 archive."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
import numpy as np


ROUND_DIR = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "56"
INK = "#152d3a"
MUTED = "#506774"
GRID = "#e3ebee"
PASSIVE = "#566b80"
EMPTY = "#216588"
STANDARD = "#b05224"
PAIRED = "#216079"
DIRECT = "#82579b"


def style(axis, grid_axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color("#adbcc3")
    axis.tick_params(labelsize=8.5, colors=MUTED, length=3)
    axis.grid(axis=grid_axis, color=GRID, linewidth=.7)
    axis.set_axisbelow(True)


def title(axis, letter, label):
    axis.set_title(f"{letter}   {label}", loc="left", fontsize=11.9, fontweight="bold", pad=12)


def main_grid(cases):
    main = [case for case in cases if case["loading_sigma_mhz"] == 25.]
    grid = {(case["angle_deg"], case["repeatability"]): case for case in main}
    angles = sorted({case["angle_deg"] for case in main})
    repeatability = sorted({case["repeatability"] for case in main})
    if len(grid) != len(main) or not angles or not repeatability or len(grid) != len(angles) * len(repeatability):
        raise ValueError("The round 56 archive has an incomplete angle × repeatability grid")
    return angles, repeatability, grid


def error_panel(axis, angles, grid):
    style(axis, "y")
    title(axis, "A", "Mixture error with repeatable loading")
    methods = (
        ("passive", "Sample only", PASSIVE, "o", "--"),
        ("empty", "Empty fixture", EMPTY, "s", "-"),
        ("standard", "Loaded standard", STANDARD, "D", "-"),
        ("mispaired", "Mismatched standard", MUTED, "x", ":"),
    )
    for method, label, color, marker, line in methods:
        values = [100. * grid[angle, 1.]["spectral"]["methods"][method]["mae"] for angle in angles]
        axis.plot(angles, values, color=color, linestyle=line, marker=marker, ms=4.5, lw=1.55, label=label)
    masked = 100. * grid[angles[0], 1.]["spectral"]["methods"]["masked"]["mae"]
    axis.axhline(masked, color="#6b7378", linestyle=(0, (2, 3)), linewidth=1., alpha=.85, label="RF masked")
    axis.set(xlabel="Angle between mixture and loading shifts (°)", ylabel="Mixture MAE (percentage points)",
             xticks=angles, xlim=(-3, max(angles) + 4), ylim=(0, None))
    axis.yaxis.set_major_locator(MaxNLocator(5))
    axis.legend(loc="upper left", bbox_to_anchor=(-.015, -.22), frameon=False,
                ncols=3, handlelength=1.6, columnspacing=.95, fontsize=7.8)


def net_panel(figure, axis, angles, repeatability, grid):
    title(axis, "B", "Which reference wins after its cost?")
    shape = len(repeatability), len(angles)
    differences = np.empty(shape)
    passive_wins = np.empty(shape, dtype=bool)
    for j, repeat in enumerate(repeatability):
        for i, angle in enumerate(angles):
            methods = grid[angle, repeat]["spectral"]["methods"]
            empty = methods["empty"]["net_loss"]
            standard = methods["standard"]["net_loss"]
            differences[j, i] = 100. * (empty - standard)
            passive_wins[j, i] = methods["passive"]["net_loss"] < min(empty, standard)
    color_range = max(1., float(np.ceil(np.max(abs(differences)))))
    cmap = LinearSegmentedColormap.from_list("reference_tradeoff", ["#2d618a", "#f8f8f1", "#ab4b22"])
    image = axis.imshow(differences, origin="lower", aspect="auto", cmap=cmap,
                        norm=TwoSlopeNorm(0., -color_range, color_range))
    for j, i in np.ndindex(shape):
        gain = differences[j, i]
        suffix = " P" if passive_wins[j, i] else ""
        label = f"{gain:+.1f}{suffix}" if abs(gain) >= .05 else f"0.0{suffix}"
        axis.text(i, j, label, ha="center", va="center", fontsize=8.1, fontweight="medium",
                  color="white" if abs(gain) > .63 * color_range else INK)
    axis.set(xticks=range(len(angles)), xticklabels=[f"{x:g}" for x in angles],
             yticks=range(len(repeatability)), yticklabels=[f"{x:g}" for x in repeatability],
             xlabel="Angle between mixture and loading shifts (°)", ylabel="Loading repeatability (ρ)")
    axis.set_xticks(np.arange(-.5, len(angles), 1.), minor=True)
    axis.set_yticks(np.arange(-.5, len(repeatability), 1.), minor=True)
    axis.grid(which="minor", color="white", lw=1.2)
    axis.tick_params(which="both", length=0, colors=MUTED, labelsize=8.5)
    axis.spines[:].set_visible(False)
    bar = figure.colorbar(image, ax=axis, fraction=.046, pad=.036, ticks=[-color_range, 0., color_range])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, colors=MUTED, length=0)
    bar.set_label("Empty − standard net loss (pp)", fontsize=8.6)


def contrast_panel(axis, grid):
    style(axis, "x")
    axis.set_title("C   Paired effects by RF readout", loc="left", fontsize=11.9, fontweight="bold", pad=26)
    contrasts = (
        (0., 1., "empty_minus_standard", "0°, ρ=1    Empty − standard"),
        (0., 1., "mispaired_minus_standard", "0°, ρ=1    Wrong pair − standard"),
        (0., 0., "empty_minus_standard", "0°, ρ=0    Empty − standard"),
        (60., 1., "passive_minus_empty", "60°, ρ=1   Sample only − empty"),
    )
    axis.axvline(0, color=MUTED, linestyle=(0, (3, 3)), lw=1.)
    reads = (
        ("spectral", "Spectrum fit", PAIRED, "o", -.13),
        ("center", "Direct noisy centers", DIRECT, "D", .13),
    )
    for readout, label, color, marker, offset in reads:
        for y, (angle, repeat, method, _) in enumerate(contrasts):
            effect = grid[angle, repeat][readout]["differences"][method]
            point = 100. * effect["estimate"]
            lower, upper = (100. * x for x in effect["interval95"])
            axis.hlines(y + offset, lower, upper, color=color, lw=1.2)
            axis.scatter(point, y + offset, color=color, marker=marker, s=22, zorder=3,
                         label=label if y == 0 else None)
    axis.set_yticks(range(len(contrasts)), [item[3] for item in contrasts])
    axis.set(ylim=(len(contrasts) - .5, -.5), xlabel="Paired MAE difference (percentage points)")
    axis.tick_params(axis="y", length=0, pad=6, labelsize=8)
    axis.spines["left"].set_visible(False)
    axis.xaxis.set_major_locator(MaxNLocator(5))
    axis.legend(loc="lower right", bbox_to_anchor=(1., 1.02), ncols=2, frameon=False,
                handletextpad=.25, columnspacing=.8, fontsize=7.7)


def fit_panel(axis, cases):
    style(axis, "x")
    title(axis, "D", "Spectral center recovery across conditions")
    roles = (("target", "Sample", PAIRED), ("empty", "Empty fixture", EMPTY), ("standard", "Loaded standard", STANDARD))
    right = 0.
    labels = []
    for y, (role, label, color) in enumerate(roles):
        measurements = [case["spectral_center_fit"][role] for case in cases]
        values = [m["center_rmse_mhz"] for m in measurements if m["center_rmse_mhz"] is not None]
        minimum_success = min(m["successful_sweeps"] / m["total_sweeps"] for m in measurements)
        lower, upper = min(values), max(values)
        axis.hlines(y, lower, upper, color=color, lw=2, alpha=.65)
        axis.scatter(np.median(values), y, color=color, s=31, zorder=3)
        right = max(right, upper)
        labels.append(f"{label} · {minimum_success:.1%}")
    axis.set_yticks(range(len(roles)), labels)
    axis.set(xlim=(0., 1.08 * right), ylim=(len(roles) - .55, -.55),
             xlabel="Center fit RMSE inside valid sweeps (MHz)")
    axis.tick_params(axis="y", length=0, pad=7, labelsize=8)
    axis.spines["left"].set_visible(False)
    axis.xaxis.set_major_locator(MaxNLocator(5))
    axis.text(0., 1.015, "Point and line show median and range. Labels show minimum sweep success.",
              transform=axis.transAxes, fontsize=8, color=MUTED)


def plot(round_dir, output):
    results = json.loads((round_dir / "results.json").read_text(encoding="utf-8"))
    cases = results["cases"]
    angles, repeatability, grid = main_grid(cases)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                         "axes.labelcolor": INK, "axes.titlecolor": INK})
    figure = plt.figure(figsize=(13.9, 8.6), facecolor="white")
    layout = figure.add_gridspec(2, 2, left=.20, right=.95, top=.826, bottom=.152,
                                 width_ratios=(1., 1.13), height_ratios=(1.12, .9), wspace=.56, hspace=.80)
    panels = [figure.add_subplot(layout[slot]) for slot in np.ndindex(2, 2)]
    error_panel(panels[0], angles, grid)
    net_panel(figure, panels[1], angles, repeatability, grid)
    contrast_panel(panels[2], grid)
    fit_panel(panels[3], cases)

    empty_cost = 100. * grid[0., 1.]["spectral"]["methods"]["empty"]["cost"]
    standard_cost = 100. * grid[0., 1.]["spectral"]["methods"]["standard"]["cost"]
    figure.text(.054, .939, "Which reference can separate mixture and loading shifts?",
                fontsize=19, fontweight="bold")
    figure.text(.054, .895, "Two-resonance RF simulation  |  One additional reference sweep  |  Main loading drift 25 MHz SD",
                fontsize=10, color=MUTED)
    figure.text(.054, .066,
                f"Positive net gain favors the loaded standard. P marks cells where sample-only wins. "
                f"Empty costs {empty_cost:g} pp, standard costs {standard_cost:g} pp.", fontsize=8.5, color=MUTED)
    figure.text(.054, .036,
                "Paired intervals are 95%. Center fits are scored against the jittered centers. "
                "The readout knows each condition’s angle and repeatability.", fontsize=8.5, color=MUTED)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-dir", type=Path, default=ROUND_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plot(args.round_dir, args.output or args.round_dir / "result.png")


if __name__ == "__main__":
    main()
