"""Summarize paired changes from out-of-fold subject losses."""
import argparse
import json
from pathlib import Path

import numpy as np


def paired(left, right, columns, draws=5000):
    if left.keys() != right.keys():
        raise ValueError("Paired estimates require the same held-out subjects.")
    ids = sorted(left, key=int)
    totals = []
    for name in ids:
        a, b = left[name], right[name]
        np.testing.assert_allclose(a["base_sse"], b["base_sse"])
        if a["n"] != b["n"]:
            raise ValueError(f"Different window cohorts for subject {name}")
        sums = [np.asarray(row[key])[columns].sum()
                for row, key in ((a, "base_sse"), (a, "sse"), (b, "sse"))]
        totals.append([a["n"], *sums])
    arr = np.asarray(totals)
    # Preserve the observed 10-subject-per-environment composition in resamples.
    env = (np.asarray(ids, dtype=int) - 1) // 10
    rng = np.random.default_rng(27)
    groups = [np.flatnonzero(env == e) for e in np.unique(env)]
    samples = np.concatenate([rng.choice(group, size=(draws, len(group))) for group in groups], 1)
    sums = np.concatenate((arr.sum(0)[None], arr[samples].sum(1)), axis=0)
    n, base, ae, be = sums.T
    gain_r2 = (ae - be) / base
    gain_rmse = np.sqrt(ae / n) - np.sqrt(be / n)
    return {
        "left_rmse": float(np.sqrt(ae[0] / n[0])),
        "right_rmse": float(np.sqrt(be[0] / n[0])),
        "baseline_rmse": float(np.sqrt(base[0] / n[0])),
        "left_r2": float(1 - ae[0] / base[0]),
        "right_r2": float(1 - be[0] / base[0]),
        "right_minus_left_r2": float(gain_r2[0]),
        "right_minus_left_r2_ci95": np.quantile(gain_r2[1:], [0.025, 0.975]).tolist(),
        "left_minus_right_rmse": float(gain_rmse[0]),
        "left_minus_right_rmse_ci95": np.quantile(gain_rmse[1:], [0.025, 0.975]).tolist(),
    }


def load_score(scores, name):
    if "::" in name:
        condition, feature = name.split("::", maxsplit=1)
        return scores[condition][feature]["subjects"]
    return scores[name]["subjects"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("targets", nargs="+")
    args = parser.parse_args()
    data = json.loads(args.summary.read_text(encoding="utf-8"))
    scores = data["results"]
    columns = [data["targets"].index(name) for name in args.targets]
    print(json.dumps(paired(load_score(scores, args.left), load_score(scores, args.right), columns),
                     indent=2))


if __name__ == "__main__":
    main()
