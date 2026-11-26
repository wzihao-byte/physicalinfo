"""Plot the Draw-O participants and matched three-room bridge in Round 18."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROUND = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "18"
INK = "#17303A"
MUTED = "#4E636B"
PEOPLE = ("7", "8", "9")
ROOMS = (("1", "Room 1 · 2018-11-21"), ("2", "Room 2 · 2018-12-05"), ("3", "Room 3 · 2018-12-11"))
COMPARISONS = (
    ("removed_vs_original", "Compared with original predictor", "#147467", "o"),
    ("removed_vs_zero", "Compared with zero trajectory", "#496985", "s"),
)


def interval(item):
    v = np.asarray([item["estimate"], *item["conditional_ci95"]], dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all() or v[1] > v[2]:
        raise ValueError("Invalid estimate or conditional interval.")
    return v


def read_data(path):
    band = json.loads(path.read_text(encoding="utf-8"))["bands"]["60"]
    panel = band["panel"]["contrasts"]
    bridge_data = band["bridge"]
    room_data = bridge_data["rooms"]
    figures = []
    for key, *_ in COMPARISONS:
        p = panel[key]
        if set(p["by_person"]) != set(PEOPLE):
            raise ValueError("The panel must contain the three specified Room 3 people.")
        items = np.asarray([p["by_person"][person] for person in PEOPLE], dtype=float)
        np.testing.assert_allclose(items.mean(), p["estimate"], atol=1e-10)
        bridge = np.asarray([interval(room_data[room]["contrasts"][key]) for room, _ in ROOMS])
        figures.append((items, interval(p), bridge))
    counts = band["panel"]["events_by_person"]
    matched = bridge_data["matched_cells"]
    conditions = len({tuple(cell[:2]) for cell in matched})
    if conditions * 2 != len(matched):
        raise ValueError("Each matched condition must have two repetitions.")
    return figures, counts, conditions


def style_axis(ax, labels, title):
    y = np.arange(len(labels))
    ax.set(yticks=y, yticklabels=labels, ylim=(len(labels) - 0.42, -0.6), xlabel="Paired MSE gain (Hz²)")
    ax.set_title(title, loc="left", pad=13)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(axis="x", color="#E1E8EA", linewidth=0.8)
    ax.axvline(0, color=MUTED, linewidth=0.95, linestyle=(0, (4, 3)), zorder=2)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    return y


def plot(results, output):
    payload, counts, conditions = read_data(results)
    settings = {"font.family": "DejaVu Sans", "font.size": 10.4, "text.color": INK,
                "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                "axes.titleweight": "bold", "axes.titlesize": 11.5}
    with plt.rc_context(settings):
        fig, (left, right) = plt.subplots(1, 2, figsize=(12.3, 5.15))
        fig.subplots_adjust(left=0.153, right=0.968, top=0.672, bottom=0.239, wspace=0.73)
        fig.text(0.043, 0.928, "Fixed-term removal across three rooms", fontsize=22, weight="bold")
        fig.text(0.044, 0.872, "Widar3.0, Round 18  |  Horizontal Draw-O  |  5–60 Hz primary band  |  Three open, three hidden",
                 color=MUTED, fontsize=10.3)
        handles = [
            Line2D([], [], color=color, marker=marker, linestyle="none", markersize=7.5, label=label)
            for _, label, color, marker in COMPARISONS
        ]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.037, 0.838),
                   ncol=2, frameon=False, fontsize=9.8, handletextpad=0.48, columnspacing=1.35)

        panel_labels = [f"User {p}  ·  {counts[p]} events" for p in PEOPLE] + ["Mean of these 3"]
        panel_rows = style_axis(left, panel_labels, "A  Three people in Room 3")
        bridge_rows = style_axis(right, [label for _, label in ROOMS], f"B  User 3 · {conditions} matched conditions")
        left.axhspan(panel_rows[-1] - 0.43, panel_rows[-1] + 0.43, color="#EFF5F5", linewidth=0, zorder=0)
        for index, (_, _, color, marker) in enumerate(COMPARISONS):
            individuals, pooled, rooms = payload[index]
            offset = (-0.13, 0.13)[index]
            left.scatter(individuals, panel_rows[:3] + offset, color=color, marker=marker, s=45, zorder=4)
            left.hlines(panel_rows[-1] + offset, pooled[1], pooled[2], color=color, linewidth=1.5, zorder=3)
            left.scatter(pooled[0], panel_rows[-1] + offset, color=color, marker=marker, s=49, zorder=4)
            right.hlines(bridge_rows + offset, rooms[:, 1], rooms[:, 2], color=color, linewidth=1.5, zorder=3)
            right.scatter(rooms[:, 0], bridge_rows + offset, color=color, marker=marker, s=45, zorder=4)

        values = np.concatenate([np.zeros(1)] + [part.ravel() for block in payload for part in block])
        lo, hi = values.min(), values.max()
        pad = max((hi - lo) * 0.085, 0.02)
        left.set_xlim(lo - pad, hi + pad)
        right.set_xlim(left.get_xlim())
        fig.text(0.044, 0.096,
                 "Positive gains favor removal. Bars show 95% conditional intervals resampling matched conditions with people held fixed.",
                 fontsize=9.1, color=MUTED)
        fig.text(0.044, 0.058,
                 "Panel A uses the frozen Room 2 fit. Panel B uses a separate source fit excluding User 3. Room and recording date change together.",
                 fontsize=9.1, color=MUTED)

        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=240, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROUND / "results.json")
    parser.add_argument("--out", type=Path, default=ROUND / "room_transfer.png")
    args = parser.parse_args()
    plot(args.results, args.out)


if __name__ == "__main__":
    main()
