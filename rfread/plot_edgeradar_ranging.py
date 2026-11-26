"""Plot the frozen EdgeRadar absolute and paired range estimates."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .edgeradar_ranging import OUT


def read_csv(filename):
    with (OUT / filename).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def draw_panel(ax, rows, x_key, title, subtitle, xlim, ylim, xticks, yticks, color, marker, deltas=False):
    x = [float(row[x_key]) for row in rows]
    y = [float(row["raw_range_m"]) for row in rows]
    if deltas:
        ax.axhline(0, color="#c4cdd2", linewidth=0.8, zorder=1)
        ax.axvline(0, color="#c4cdd2", linewidth=0.8, zorder=1)
    ax.axline((0, 0), slope=1, linestyle="--", color="#52616b", linewidth=1, zorder=2)
    ax.scatter(x, y, s=30, marker=marker, color=color, alpha=0.76,
               edgecolors="white", linewidths=0.45, zorder=3)

    ax.set(xlim=xlim, ylim=ylim, xticks=xticks, yticks=yticks)
    ax.tick_params(labelsize=9, colors="#35454f", length=3)
    ax.set_axisbelow(True)
    ax.grid(color="#e5eaed", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#aab8c0")
    ax.text(0, 1.16, title, transform=ax.transAxes, fontsize=12,
            fontweight="semibold", color="#172c38")
    ax.text(0, 1.05, subtitle, transform=ax.transAxes, fontsize=9.5, color="#35454f")
    quantity = "range change" if deltas else "range"
    measured = "distance change" if deltas else "distance"
    ax.set_xlabel(f"Published physical {measured} (m)", fontsize=10, labelpad=6)
    ax.set_ylabel(f"Radar {quantity} (m)", fontsize=10, labelpad=7)


def main():
    summary = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    absolute = summary["absolute_raw"]["all"]
    relative = summary["relative_distance"]
    coarse = relative["primary"]["raw_range_m"]
    fine = relative["within_band"]["raw_range_m"]
    sessions = [row for row in read_csv("sessions.csv") if row["target_range_m"]]
    pairs = read_csv("pairs.csv")
    coarse_pairs = [row for row in pairs if row["panel"] == "primary"]
    fine_pairs = [row for row in pairs if row["panel"] == "within_band"]
    if (len(sessions), len(coarse_pairs), len(fine_pairs)) != (
        absolute["scored"], coarse["scored_pairs"], fine["scored_pairs"]
    ):
        raise ValueError("Figure rows do not match the frozen score counts.")

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.6))
    draw_panel(
        axes[0], sessions, "target_range_m", "A  Absolute distance",
        f'{absolute["scored"]} sessions · MAE {absolute["mae_m"]:.3f} m',
        (.24, 2.06), (.24, 2.06), [.4, .8, 1.2, 1.6, 2.0], [.4, .8, 1.2, 1.6, 2.0],
        "#0072b2", "o",
    )
    draw_panel(
        axes[1], coarse_pairs, "true_delta_m", "B  Coarse distance change",
        f'{coarse["scored_pairs"]} same-day pairs · MAE {coarse["delta_mae_m"]["estimate"]:.3f} m',
        (-1.76, .54), (-1.76, .54), [-1.5, -1, -.5, 0, .5], [-1.5, -1, -.5, 0, .5],
        "#0072b2", "o", deltas=True,
    )
    draw_panel(
        axes[2], fine_pairs, "true_delta_m", "C  Within-band distance change",
        f'{fine["scored_pairs"]} pairs · MAE {fine["delta_mae_m"]["estimate"]:.3f} m',
        (-.12, .184), (-.97, .36), [-.1, 0, .1], [-.9, -.6, -.3, 0, .3],
        "#d55e00", "D", deltas=True,
    )

    fig.suptitle("EdgeRadar ranging from pre-CFAR spectra",
                 x=.077, y=.951, ha="left", fontsize=17, fontweight="semibold", color="#172c38")
    fig.text(.077, .872, "Fixed beat-frequency conversion and independent physical measurements",
             fontsize=10, color="#35454f")
    identity = Line2D([], [], color="#52616b", linestyle="--", linewidth=1, label="Exact agreement")
    fig.legend(handles=[identity], loc="upper right", bbox_to_anchor=(.972, .915),
               frameon=False, fontsize=9, labelcolor="#35454f")

    gain = fine["gain_over_rf_mask_m"]
    low, high = (f"{bound:.3f}".replace("-", "−") for bound in gain["ci95"])
    verdict = "passed" if summary["within_band_order_control_passed"] else "failed"
    fig.text(.077, .104, f"Within-band change magnitude criterion {verdict}", fontsize=10,
             fontweight="semibold", color="#172c38")
    fig.text(.077, .064, f'Within-band MAE gain over masked RF was {gain["estimate"]:.3f} m '
             f"(95% CI {low} to {high} m). Changes are later minus earlier. "
             "Panels B and C use different axis scales.",
             fontsize=9.5, color="#35454f")
    fig.subplots_adjust(left=.077, right=.972, bottom=.246, top=.715, wspace=.32)
    fig.savefig(OUT / "range_comparison.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
