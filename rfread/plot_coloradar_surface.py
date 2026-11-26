"""Plot the frozen ColoRadar surface comparison with paired error bars."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .coloradar_surface import OUT


def main():
    data = json.loads((OUT / "results.json").read_text(encoding="utf-8"))["surfaces"]
    rows = [data[surface]["devices"][device] for surface in ("floor", "wall")
            for device in ("single", "cascade")]
    labels = ["Floor · single chip", "Floor · cascade", "Wall · single chip", "Wall · cascade"]
    y = np.array([3.4, 2.65, 1.25, .5])
    fig, (rates, gain) = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True,
                                     gridspec_kw={"width_ratios": [1.44, 1]})
    styles = [("true_occupancy", -.085, "#116874", "Confirmed surface"),
              ("control_occupancy", .085, "#9b6742", "Matched air volume")]
    for key, offset, color, label in styles:
        values = 100 * np.array([row[key]["estimate"] for row in rows])
        intervals = 100 * np.array([row[key]["ci95"] for row in rows]).T
        errors = [values - intervals[0], intervals[1] - values]
        rates.errorbar(values, y + offset, xerr=np.maximum(errors, 0), fmt="o", ms=5,
                       capsize=2.5, color=color, label=label, zorder=3)
    for point, row in zip(y, rows):
        value = row["gain"]["estimate"] * 100
        low, high = [x * 100 for x in row["gain"]["ci95"]]
        gain.errorbar(value, point, xerr=[[value - low], [high - value]], fmt="o", ms=5,
                      capsize=2.5, color="#173c49", zorder=3)
    for ax in (rates, gain):
        ax.axhspan(.08, 1.63, color="#f3f2eb", zorder=0)
        ax.grid(axis="x", color="#e5eaec", linewidth=.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b5bec2")
        ax.set_ylim(.08, 3.9)
    gain.axvline(0, color="#87959a", linewidth=1.2)
    gain.axvline(10, color="#8c7a53", linewidth=1., linestyle=":")
    rates.set_yticks(y, labels)
    rates.set_xlim(-2.5, 103)
    gain.set_xlim(-8, 57)
    rates.set_xlabel("Patch occupancy (%)")
    gain.set_xlabel("Surface − air (percentage points)")
    rates.legend(loc="upper right", frameon=False, fontsize=9)
    fig.suptitle("ColoRadar Aspen · laser-verified surfaces", x=.195, y=.956,
                 ha="left", fontsize=16, fontweight="semibold")
    fig.text(.195, .065,
             "95% paired time-block intervals. Shaded wall rows are diagnostic (22 frames, 5 blocks).",
             fontsize=9, color="#465b64")
    fig.subplots_adjust(left=.194, bottom=.196, right=.975, top=.858, wspace=.18)
    fig.savefig(OUT / "surface_comparison.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
