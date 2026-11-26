"""Plot two-camera agreement and held-out RF joint-speed prediction in Round 21."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROUND = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "21"
INK = "#183039"
MUTED = "#4E646C"
GRID = "#DFE7E9"
PANELS = (("fresh_room1", "New Room 1"), ("historical_room2", "Historical Room 2"))
CAMERAS = (("camera1", "Kinect 1", "o", "#006F63"), ("camera2", "Kinect 2", "s", "#526C94"))
CONTRASTS = (("common_vs_zero", "Common vs zero"), ("common_vs_swap", "Common vs swap"),
             ("full_vs_common", "Three vs common"))


def read_estimate(metric):
    values = np.asarray([metric["estimate"], *metric["ci95"]], dtype=float)
    people = np.asarray(list(metric["by_person"].values()), dtype=float)
    if values.shape != (3,) or values[1] > values[2] or not np.isfinite(values).all() or not np.isfinite(people).all():
        raise ValueError("Invalid estimate or interval.")
    np.testing.assert_allclose(people.mean(), values[0], atol=1e-10)
    return values, people


def read_data(path):
    data = json.loads(path.read_text(encoding="utf-8"))["panels"]
    optical, rf, counts = [], [], []
    for key, _ in PANELS:
        panel = data[key]
        baseline = panel["optical"]["baseline"]
        selected = panel["optical"]["selected"]
        people = set(selected["ccc"]["by_person"])
        if people != set(baseline["ccc"]["by_person"]):
            raise ValueError("Optical comparisons must use the same people.")
        counts.append(len(people))
        for estimator in (baseline, selected):
            group, individuals = read_estimate(estimator["ccc"])
            agreement_rmse = estimator["rmse_mps"]
            if not np.isfinite(agreement_rmse):
                raise ValueError("Invalid camera agreement RMSE.")
            optical.append((group, individuals, agreement_rmse))
        comparisons = []
        for camera, *_ in CAMERAS:
            values = panel["bands"]["60"][camera]["targets"]["joint_speed"]["contrasts_mse"]
            if any(set(values[name]["by_person"]) != people for name, _ in CONTRASTS):
                raise ValueError("RF and optical panels must use the same people.")
            comparisons.append([read_estimate(values[name])[0] for name, _ in CONTRASTS])
        rf.append(comparisons)
    return optical, np.asarray(rf), counts


def style_axis(ax, rows, names, xlabel):
    ax.set(yticks=rows, yticklabels=names, ylim=(len(rows) - 0.47, -0.55), xlabel=xlabel)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)


def errorbar(ax, row, values, marker, color):
    ax.hlines(row, values[1], values[2], color=color, linewidth=1.45, zorder=3)
    ax.scatter(values[0], row, marker=marker, color=color, s=45, zorder=4)


def plot(results, output):
    optical, rf, counts = read_data(results)
    settings = {"font.family": "DejaVu Sans", "font.size": 10.4, "text.color": INK,
                "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK}
    with plt.rc_context(settings):
        fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.7), gridspec_kw={"width_ratios": (1.22, 1, 1)})
        fig.subplots_adjust(left=0.161, right=0.965, top=0.665, bottom=0.238, wspace=0.58)
        fig.text(0.040, 0.925, "Kinect agreement and radio prediction of changes in joint speed", fontsize=21, weight="bold")
        fig.text(0.041, 0.867, "OPERAnet, Round 21  |  Same events for both cameras  |  5–60 Hz  |  Common model uses the three-link mean",
                 color=MUTED)

        ax = axes[0]
        optical_rows = np.arange(4)
        labels = [f"{room} · {name}" for _, room in PANELS for name in ("baseline", "selected")]
        style_axis(ax, optical_rows, labels, "Lin concordance coefficient (CCC)")
        ax.set_title("A  Optical reference agreement", loc="left", pad=13, fontsize=11.7, weight="bold")
        optical_values = np.concatenate([np.r_[group, people] for group, people, _ in optical])
        lo, hi = min(0, optical_values.min()), max(0.5, optical_values.max())
        pad = max((hi - lo) * 0.05, 0.035)
        ax.set_xlim(lo - pad, hi + pad)
        ax.axvline(0.5, color=MUTED, linewidth=1.05, linestyle=(0, (4, 3)), zorder=2)
        ax.axhspan(1.5, 3.51, color="#F0F5F5", linewidth=0, zorder=0)
        ax.text(0.5, 1.017, "0.5", transform=ax.get_xaxis_transform(), ha="center", va="bottom", color=MUTED, fontsize=8.7)
        fig.legend(handles=[Line2D([], [], color=INK, marker="D", linewidth=1.45, label="Equal-weight mean"),
                            Line2D([], [], color=MUTED, marker="o", linestyle="none", markerfacecolor="white",
                                   label="Individual people")], loc="upper left", bbox_to_anchor=(0.155, 0.817),
                   ncol=2, frameon=False, handletextpad=0.42, columnspacing=0.94, fontsize=8.9)
        for row, (group, individuals, _) in enumerate(optical):
            errorbar(ax, row - 0.15, group, "D", INK)
            offsets = np.linspace(0.06, 0.26, len(individuals))
            ax.scatter(individuals, row + offsets, facecolor="white", edgecolor=MUTED, linewidth=1.05, s=26, zorder=4)

        rf_values = 1000 * rf
        lo, hi = min(0, rf_values.min()), max(0, rf_values.max())
        pad = max((hi - lo) * 0.09, 0.04)
        rf_labels = [label for _, label in CONTRASTS]
        handles = [Line2D([], [], color=color, marker=marker, linewidth=1.3, label=name)
                   for _, name, marker, color in CAMERAS]
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.966, 0.817), ncol=2, frameon=False,
                   handletextpad=0.42, columnspacing=1.02, fontsize=8.9)
        for index, (ax, (_, label), count) in enumerate(zip(axes[1:], PANELS, counts)):
            rows = np.arange(len(CONTRASTS))
            style_axis(ax, rows, rf_labels if index == 0 else [""] * len(rows), "MSE gain (10⁻³ m²/s²)")
            ax.set_title(f"{'BC'[index]}  {label} · {count} people", loc="left", pad=13, fontsize=11.4, weight="bold")
            ax.set_xlim(lo - pad, hi + pad)
            ax.axvline(0, color=MUTED, linewidth=1.03, linestyle=(0, (4, 3)), zorder=2)
            ax.axhspan(1.5, 2.51, color="#F0F5F5", linewidth=0, zorder=0)
            for j, (_, _, marker, color) in enumerate(CAMERAS):
                for row, estimate in zip(rows, rf_values[index, j]):
                    errorbar(ax, row + (-0.13, 0.13)[j], estimate, marker, color)

        agreement = [row[2] for row in optical]
        fig.text(0.041, 0.118, "Inter-camera RMSE, baseline → selected: "
                 f"New Room 1 {agreement[0]:.3f} → {agreement[1]:.3f} m/s   |   "
                 f"Historical Room 2 {agreement[2]:.3f} → {agreement[3]:.3f} m/s", color=MUTED, fontsize=9.25)
        fig.text(0.041, 0.080, "Bars are 95% person-level bootstrap intervals. The dashed line in A marks the prespecified optical CCC threshold of 0.5.",
                 color=MUTED, fontsize=9.25)
        fig.text(0.041, 0.042, "In B and C positive gain favors the first model. The swapped prediction uses another segment of the same activity and recording.",
                 color=MUTED, fontsize=9.25)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=240, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROUND / "results.json")
    parser.add_argument("--out", type=Path, default=ROUND / "reference_transfer.png")
    args = parser.parse_args()
    plot(args.results, args.out)


if __name__ == "__main__":
    main()
