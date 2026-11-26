"""Plot the Round 17 fixed-trajectory ablation and its error decomposition."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROUND = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "17"
INK = "#17303A"
MUTED = "#4F626A"
TEAL = "#147467"
BLUE = "#496985"
SIENNA = "#A15C35"
GESTURES = (
    ("seen", "Seen gestures"), ("clap", "Clap"), ("slide", "Slide"), ("drawo", "Draw-O (new)"),
)
MODELS = (
    ("zero", "Zero trajectory"), ("template", "Source template"),
    ("original", "λ = 1 · original"), ("half", "λ = 0.5"),
    ("removed", "λ = 0 · removed"), ("calibrated", "Calibrated λ"),
)


def interval(summary):
    values = np.asarray([summary["estimate"], *summary["ci95"]], dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all() or values[1] > values[2]:
        raise ValueError("Invalid estimate or percentile interval.")
    return values


def read_data(history, results):
    bands = json.loads(history.read_text(encoding="utf-8"))["bands"]
    groups = bands["60"]["history"]
    test = json.loads(results.read_text(encoding="utf-8"))["bands"]["60"]["drawo"]
    summaries = {**groups, "drawo": test}
    errors = np.asarray([[test[key][name] for name, _ in MODELS]
                         for key in ("rmse_hz", "worst_rmse_hz")], dtype=float)
    gains, decomposition = [], []
    for name, _ in GESTURES:
        s = summaries[name]
        gain = interval(s["contrasts"]["removed_vs_original"])
        terms = np.asarray([interval(s["decomposition"][key]) for key in ("energy", "twice_alignment")])
        np.testing.assert_allclose(gain[0], terms[0, 0] - terms[1, 0], atol=1e-10)
        np.testing.assert_allclose(gain[0], s["rmse_hz"]["original"]**2 - s["rmse_hz"]["removed"]**2, atol=1e-10)
        gains.append(gain)
        decomposition.append(terms)
    if not np.isfinite(errors).all() or np.any(errors < 0):
        raise ValueError("Invalid Draw-O trajectory errors.")
    return errors, np.asarray(gains), np.asarray(decomposition), test["events"]


def style_axis(ax, labels, title, xlabel, *, hidden_labels=False):
    y = np.arange(len(labels))
    ax.set(yticks=y, yticklabels=labels, ylim=(len(labels) - 0.4, -0.6), xlabel=xlabel)
    ax.set_title(title, loc="left", pad=11)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="x", color="#E1E8EA", linewidth=0.8)
    ax.tick_params(axis="both", length=0, pad=6)
    if hidden_labels:
        ax.tick_params(axis="y", labelleft=False)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    return y


def limits(values, *, include_zero=False, fraction=0.1):
    lo, hi = np.min(values), np.max(values)
    if include_zero:
        lo, hi = min(lo, 0), max(hi, 0)
    pad = max((hi - lo) * fraction, 0.01)
    return lo - pad, hi + pad


def plot(history, results, output):
    errors, gains, terms, events = read_data(history, results)
    settings = {"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
                "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                "axes.titleweight": "bold", "axes.titlesize": 12}
    with plt.rc_context(settings):
        fig, axs = plt.subplots(2, 2, figsize=(11.6, 7.9))
        left, right = axs[0]
        gain_ax, terms_ax = axs[1]
        fig.subplots_adjust(left=0.166, right=0.962, top=0.779, bottom=0.175, hspace=0.66, wspace=0.31)
        fig.text(0.044, 0.943, "Removing the source-trained fixed trajectory", fontsize=21, weight="bold")
        fig.text(0.045, 0.907, "Widar3.0, Round 17  |  Room 1  |  Three open, three hidden  |  5–60 Hz",
                 fontsize=10.4, color=MUTED)
        fig.text(0.045, 0.864, "Prediction = D + λF, with D from open receivers and F a source-trained trajectory",
                 fontsize=10.4, color=MUTED)

        model_labels = [label for _, label in MODELS]
        model_rows = style_axis(left, model_labels, f"A  Draw-O trajectory error ({events} events)", "RMSE (Hz)")
        style_axis(right, model_labels, "B  Draw-O worst hidden receiver",
                   "Mean worst-receiver RMSE (Hz)", hidden_labels=True)
        for i, ax in enumerate((left, right)):
            values = errors[i]
            lo, hi = limits(values, fraction=0.15)
            ax.set_xlim(lo, hi + 0.11 * (hi - lo))
            for row, (name, _) in zip(model_rows, MODELS):
                color = SIENNA if name == "calibrated" else TEAL if name == "removed" else BLUE
                marker = "D" if name == "calibrated" else "s" if name in ("zero", "template") else "o"
                value = values[row]
                ax.scatter(value, row, color=color, marker=marker, s=40, zorder=3)
                ax.text(value + 0.026 * (hi - lo), row, f"{value:.3f}", va="center", fontsize=8.6)

        gesture_labels = [label for _, label in GESTURES]
        rows = style_axis(gain_ax, gesture_labels, "C  Paired effect of removing the fixed term", "MSE gain (Hz²)")
        style_axis(terms_ax, gesture_labels, "D  Terms that determine the gain", "Mean term (Hz²)", hidden_labels=True)
        for ax in (gain_ax, terms_ax):
            ax.axvline(0, color=MUTED, linewidth=0.95, linestyle=(0, (4, 3)), zorder=2)
            ax.axhspan(rows[-1] - 0.43, rows[-1] + 0.43, color="#EFF6F5", linewidth=0, zorder=0)
        for row in rows:
            color = TEAL if row == rows[-1] else BLUE
            gain, low, high = gains[row]
            gain_ax.hlines(row, low, high, color=color, linewidth=1.55, zorder=3)
            gain_ax.scatter(gain, row, color=color, marker="o", s=40, zorder=4)
        for term, (color, marker) in enumerate(((SIENNA, "D"), (BLUE, "s"))):
            value, low, high = terms[:, term].T
            offset = (-0.14, 0.14)[term]
            terms_ax.hlines(rows + offset, low, high, color=color, linewidth=1.45, zorder=3)
            terms_ax.scatter(value, rows + offset, color=color, marker=marker, s=33, zorder=4)
        gain_ax.set_xlim(limits(gains, include_zero=True, fraction=0.075))
        terms_ax.set_xlim(limits(terms, include_zero=True, fraction=0.075))

        handles = [
            Line2D([], [], color=SIENNA, marker="D", linestyle="none", label=r"Fixed term $E[F^2]$"),
            Line2D([], [], color=BLUE, marker="s", linestyle="none", label=r"Alignment $2E[(Y-D)F]$"),
        ]
        terms_ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.015, 1.34), ncol=2,
                        labelspacing=0.2, frameon=False, fontsize=8.4, columnspacing=0.9, handletextpad=0.3)
        fig.text(0.045, 0.094,
                 "Panels C–D show 95% participant-bootstrap intervals. Gain equals the squared fixed term minus twice the alignment.",
                 fontsize=9.1, color=MUTED)
        fig.text(0.045, 0.058,
                 "The calibrated weight uses Clap and Slide from other people in Room 1. Preset weights share the Room 2 fit.",
                 fontsize=9.1, color=MUTED)

        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=240, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=ROUND / "calibration.json")
    parser.add_argument("--results", type=Path, default=ROUND / "results.json")
    parser.add_argument("--out", type=Path, default=ROUND / "fixed_term.png")
    args = parser.parse_args()
    plot(args.history, args.results, args.out)


if __name__ == "__main__":
    main()
