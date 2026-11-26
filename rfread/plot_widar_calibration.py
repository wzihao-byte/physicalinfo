"""Plot participant-level Widar3.0 calibration gains and receiver intercepts."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


ROUND = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "13"
ROOM1 = "#216A6C"
ROOM3 = "#A35B32"
INK = "#182D35"
MUTED = "#52636A"


def load_results(path):
    band = json.loads(path.read_text(encoding="utf-8"))["bands"]["60"]
    comparison = band["paired"]["room1_link_vs_ridge"]
    by_user = comparison["gain_hz2_by_user"]
    users = sorted(map(int, by_user))
    if users != list(range(12, 18)):
        raise ValueError(f"Unexpected Room 1 score participants: {users}")
    gains = np.asarray([by_user[str(user)] for user in users])
    offsets = np.asarray([band[f"room{room}_link_offset_hz"] for room in (1, 3)])
    if offsets.shape != (2, 6) or not np.isfinite(offsets).all() or not np.isfinite(gains).all():
        raise ValueError("The plot requires six finite participant gains and two six-receiver offset vectors.")
    np.testing.assert_allclose(comparison["gain_hz2"], gains.mean())
    return users, gains, offsets, comparison["ci95_hz2"]


def style_axis(ax, labels, x_label):
    y = np.arange(len(labels))
    ax.set(yticks=y, yticklabels=labels, ylim=(len(labels) - 0.42, -0.6), xlabel=x_label)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(axis="x", color="#E1E7E8", linewidth=0.8)
    ax.axvline(0, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)


def plot(path, output):
    users, gains, intercepts, interval = load_results(path)
    settings = {"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
                "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                "axes.titleweight": "bold", "axes.titlesize": 11.5}
    with plt.rc_context(settings):
        fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.9))
        fig.subplots_adjust(left=0.11, right=0.963, top=0.722, bottom=0.242, wspace=0.32)
        fig.text(0.055, 0.938, "Receiver calibration in Widar3.0", fontsize=22, weight="bold")
        fig.text(0.056, 0.878, "Round 13  |  5–60 Hz primary band  |  Held-out receiver Doppler RMS",
                 color=MUTED, fontsize=10.4)

        y = np.arange(len(users))
        style_axis(left, [f"User {user}" for user in users], "MSE improvement over source ridge (Hz²)")
        left.set_title("A  Room 1 test participants", loc="left", pad=19)
        left.barh(y, gains, height=0.54, color=ROOM1, zorder=3)
        lo, hi = min(gains.min(), 0), max(gains.max(), 0)
        span = max(hi - lo, 0.1)
        left.set_xlim(lo - 0.23 * span, hi + 0.29 * span)
        for row, gain in zip(y, gains):
            pad = 0.033 * span
            left.text(gain + pad * (1 if gain >= 0 else -1), row, f"{gain:+.2f}",
                      va="center", ha="left" if gain >= 0 else "right", fontsize=9.3)
        left.annotate(f"Six-person mean {gains.mean():+.2f} Hz²  ·  95% CI [{interval[0]:.2f}, {interval[1]:.2f}]",
                      xy=(0, -0.34), xycoords="axes fraction", fontsize=9.2, color=MUTED)

        style_axis(right, [f"Rx {number}" for number in range(1, 7)], "Calibration intercept (Hz)")
        right.set_title("B  Receiver intercepts by room", loc="left", pad=19)
        for row, values in zip(y, intercepts.T):
            right.plot(values, [row, row], color="#CBD5D6", linewidth=1.7, zorder=3)
        right.scatter(intercepts[0], y, color=ROOM1, s=57, marker="o", zorder=5,
                      edgecolors="white", linewidths=0.65, label="Room 1 · users 10–11")
        right.scatter(intercepts[1], y, color=ROOM3, s=55, marker="D", zorder=4,
                      edgecolors="white", linewidths=0.65, label="Room 3 · users 7–8")
        lo, hi = min(intercepts.min(), 0), max(intercepts.max(), 0)
        span = max(hi - lo, 0.1)
        right.set_xlim(lo - 0.10 * span, hi + 0.10 * span)
        right.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.265), ncol=2, frameon=False,
                     fontsize=8.8, columnspacing=1.05, handletextpad=0.35)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=240, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROUND / "results.json")
    parser.add_argument("--out", type=Path, default=ROUND / "calibration.png")
    args = parser.parse_args()
    plot(args.results, args.out)


if __name__ == "__main__":
    main()
