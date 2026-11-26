"""Plot OPERAnet held-out joint-speed prediction against its Kinect reference."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROUND = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "20"
INK = "#16313A"
MUTED = "#50656D"
GRID = "#DFE7E9"
PEOPLE_STYLES = (("o", "#A95A2A"), ("s", "#00796D"), ("^", "#4D6392"),
                 ("v", "#287F9A"), ("p", "#8E547C"), ("X", "#658029"))
PEOPLE_ORDER = ("one", "two", "three", "four", "five", "six", "seven")
CONTRASTS = (("common_vs_zero", "Common vs zero"), ("common_vs_swap", "Common vs swapped"),
             ("full_vs_common", "Three traces vs common"))
ERROR_MODELS = (("zero", "Zero"), ("common", "Common"), ("full", "Three traces"))
ROOM_STYLES = (("#496985", "o"), ("#00796D", "s"))


def read_data(path):
    rooms = json.loads(path.read_text(encoding="utf-8"))["bands"]["60"]["rooms"]
    panels, errors, people = [], [], set()
    for room in ("1", "2"):
        target = rooms[room]["primary"]["targets"]["joint_speed"]
        metrics = target["contrasts_mse"]
        panel = []
        room_people = set(metrics[CONTRASTS[0][0]]["by_person"])
        for name, _ in CONTRASTS:
            m = metrics[name]
            group = np.asarray([m["estimate"], *m["ci95"]], dtype=float)
            individuals = {str(p): float(v) for p, v in m["by_person"].items()}
            if set(individuals) != room_people or not np.isfinite(group).all() or group[1] > group[2]:
                raise ValueError(f"Invalid contrast or person coverage in Room {room}.")
            np.testing.assert_allclose(np.mean(list(individuals.values())), group[0], atol=1e-10)
            panel.append((group, individuals))
        values = np.asarray([target["rmse_mps"][name] for name, _ in ERROR_MODELS], dtype=float)
        np.testing.assert_allclose(values[0]**2 - values[1]**2, panel[0][0][0], atol=1e-10)
        np.testing.assert_allclose(values[1]**2 - values[2]**2, panel[2][0][0], atol=1e-10)
        panels.append((len(room_people), panel))
        errors.append(values)
        people.update(room_people)
    ordering = {person: index for index, person in enumerate(PEOPLE_ORDER)}
    people = sorted(people, key=lambda p: (ordering.get(p.lower(), len(ordering)), p))
    return panels, np.asarray(errors), people


def style_axis(ax, labels, unit):
    rows = np.arange(len(labels))
    ax.set(yticks=rows, yticklabels=labels, ylim=(len(labels) - 0.52, -0.56), xlabel=unit)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    return rows


def plot(results, output):
    panels, errors, people = read_data(results)
    if len(people) > len(PEOPLE_STYLES):
        raise ValueError("Figure supports up to six participants.")
    styles = dict(zip(people, PEOPLE_STYLES))
    ranges = [0.0]
    for _, panel in panels:
        for group, individual_values in panel:
            ranges.extend(group)
            ranges.extend(individual_values.values())
    lo, hi = min(ranges), max(ranges)
    pad = max((hi - lo) * 0.08, 1e-5)
    settings = {"font.family": "DejaVu Sans", "font.size": 10.35, "text.color": INK,
                "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK}
    with plt.rc_context(settings):
        fig, axes = plt.subplots(1, 3, figsize=(13.7, 5.7), gridspec_kw={"width_ratios": (1, 1, 0.92)})
        fig.subplots_adjust(left=0.145, right=0.961, top=0.653, bottom=0.249, wspace=0.47)
        fig.text(0.041, 0.927, "Predicting changes in Kinect joint speed from Wi-Fi radar", fontsize=21, weight="bold")
        fig.text(0.042, 0.868, "OPERAnet, Round 20  |  Kinect 1  |  5–60 Hz  |  Four 1 s blocks within each activity segment",
                 color=MUTED)
        handles = [Line2D([], [], color=INK, marker="D", linewidth=1.3, markersize=5.3, label="Equal-weight mean")]
        handles += [Line2D([], [], marker=marker, markerfacecolor="white", markeredgewidth=1.2,
                           color=color, linestyle="none", label=f"Person {person.title()}")
                    for person, (marker, color) in styles.items()]
        fig.legend(handles=handles, bbox_to_anchor=(0.139, 0.819), loc="upper left", ncol=len(handles), frameon=False,
                   handletextpad=0.32, columnspacing=0.88, fontsize=8.9)

        for i, (ax, (count, panel)) in enumerate(zip(axes[:2], panels)):
            labels = [label for _, label in CONTRASTS] if i == 0 else ["", "", ""]
            rows = style_axis(ax, labels, "Paired MSE gain (m²/s²)")
            ax.set_title(f"{'AB'[i]}  Room {i+1} · {count} people", loc="left", pad=13, fontsize=11.7, weight="bold")
            ax.set_xlim(lo - pad, hi + pad)
            ax.axvline(0, color=MUTED, linewidth=0.95, linestyle=(0, (4, 3)), zorder=2)
            ax.axhspan(1.51, 2.5, color="#EDF5F4", linewidth=0, zorder=0)
            offsets = np.linspace(0.03, 0.31, len(people))
            for row, (group, individuals) in zip(rows, panel):
                ax.hlines(row - 0.22, group[1], group[2], color=INK, linewidth=1.5, zorder=3)
                ax.scatter(group[0], row - 0.22, color=INK, marker="D", s=36, zorder=4)
                for person, offset in zip(people, offsets):
                    if person in individuals:
                        marker, color = styles[person]
                        ax.scatter(individuals[person], row + offset, marker=marker, s=34, facecolor="white",
                                   edgecolor=color, linewidth=1.12, zorder=4)

        ax = axes[2]
        rows = style_axis(ax, [label for _, label in ERROR_MODELS], "RMSE (m/s)")
        ax.set_title("C  Prediction RMSE", loc="left", pad=13, fontsize=11.7, weight="bold")
        lo, hi = errors.min(), errors.max()
        pad = max((hi - lo) * 0.18, hi * 0.016, 1e-5)
        ax.set_xlim(max(0, lo - pad), hi + pad)
        for i, (color, marker) in enumerate(ROOM_STYLES):
            levels = rows + (-0.125, 0.125)[i]
            ax.plot(errors[i], levels, color=color, marker=marker, linewidth=1.15,
                    markersize=5.9, label=f"Room {i + 1}", zorder=4)
            for error, level in zip(errors[i], levels):
                ax.annotate(f"{error:.4f}", (error, level), textcoords="offset points", xytext=((7, -7)[i], 0),
                            ha=("left", "right")[i], va="center", fontsize=8.3, color=color)
        ax.legend(loc="upper left", bbox_to_anchor=(-0.008, 1.41), ncol=2, frameon=False,
                  handletextpad=0.43, columnspacing=0.8, fontsize=8.9)

        fig.text(0.042, 0.111, "Each test person was held out from the Room 1 fit. The common model uses an average of standardized traces.",
                 color=MUTED, fontsize=9.2)
        fig.text(0.042, 0.075, "Positive gain favors the first model. Swap uses another segment of the same activity from the same recording.",
                 color=MUTED, fontsize=9.2)
        fig.text(0.042, 0.039, "Horizontal bars give 95% bootstrap intervals over people, conditional on the fitted folds and eligible recordings.",
                 color=MUTED, fontsize=9.2)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=240, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROUND / "results.json")
    parser.add_argument("--out", type=Path, default=ROUND / "motion_reference.png")
    args = parser.parse_args()
    plot(args.results, args.out)


if __name__ == "__main__":
    main()
