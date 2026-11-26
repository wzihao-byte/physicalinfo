"""Plot the frozen reflector-versus-empty range spectra and signed excess."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .delft_reflector import OUT


def main():
    table = np.genfromtxt(OUT / "range_profiles.csv", delimiter=",", names=True)
    result = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    subset = table[table["in_blind_search"] == 1]
    distance = subset["range_m"]
    filled, empty = (subset[name] for name in ("reflector_static_power", "empty_static_power"))
    ref = max(filled.max(), empty.max())
    excess = subset["static_power_excess"] / ref * 100
    truth, peak = result["laser_range_m"], result["blind_excess_peak_m"]
    width = result["processing"]["gate_half_width_m"]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.8, 5.4), sharex=True)
    for ax in (top, bottom):
        ax.axvspan(truth - width, truth + width, color="#b7d6d7", alpha=.46, linewidth=0)
        ax.axvline(truth, color="#35767c", linewidth=.8, linestyle=":")
        if peak is not None:
            ax.axvline(peak, color="#a64f26", linewidth=1, linestyle="--")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#a0afb1")
        ax.set_axisbelow(True)
        ax.grid(color="#e5eaec", linewidth=.7)
    top.plot(distance, 10 * np.log10(np.maximum(filled / ref, 1e-20)), color="#164453",
             linewidth=1.6, label="Reflector recording")
    top.plot(distance, 10 * np.log10(np.maximum(empty / ref, 1e-20)), color="#859da4",
             linewidth=1.4, linestyle="--", label="Empty room")
    top.set_ylabel("Zero-bin power (dB rel. max.)")
    top.legend(frameon=False, loc="upper right")
    bottom.axhline(0, color="#a0afb1", linewidth=.9)
    bottom.plot(distance, excess, color="#843d20", linewidth=1.4)
    bottom.set_ylabel("Filled − empty\n(% of raw peak power)")
    bottom.set_xlabel("Range (m)")
    bottom.set_xlim(*result["processing"]["search_m"])
    if peak is not None:
        bottom.annotate(f"Blind peak {peak:.2f} m", (peak, np.interp(peak, distance, excess)),
                        xytext=(-43, -19), textcoords="offset points", ha="right",
                        color="#843d20", arrowprops={"arrowstyle": "-", "color": "#a64f26"})
    fig.suptitle("Delft right radar · static reflector insertion", x=.143, y=.964,
                 ha="left", fontsize=15, fontweight="semibold")
    fig.text(.143, .038, f"Shaded band: independent laser range {truth:.1f} m ± {width:.2f} m.",
             color="#465b64", fontsize=9)
    fig.subplots_adjust(left=.143, right=.968, top=.872, bottom=.144, hspace=.19)
    fig.savefig(OUT / "range_comparison.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
