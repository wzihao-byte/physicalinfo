"""Evaluate two-person receiver calibration in an independent eight-person room."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from .widar_capped_transfer import FRACTION, limit_parameters, rms_frequency
from .widar_confirmation import RESULTS, load_cohorts
from .widar_gain_audit import reconstruct, verify_unseen_receiver
from .widar_holdout import geometry
from .widar_shrinkage import components

ROUND = RESULTS / "13"


def summarize(pred, truth, subjects):
    names = np.unique(subjects)
    mse = {key: np.array([np.mean((value[subjects == s] - truth[subjects == s])**2)
                          for s in names]) for key, value in pred.items()}
    # Six fixed test persons: enumerate the ordinary person bootstrap exactly.
    samples = np.array(list(itertools.product(range(len(names)), repeat=len(names))))
    pairs = (("ridge", "room1_link"), ("room1_global", "room1_link"), ("room3_link", "room1_link"),
             ("room1_link_swap", "room1_link"), ("room1_link", "room1_link_capped"),
             ("template", "ridge"), ("ridge", "capped"), ("ridge", "only_user10"),
             ("ridge", "only_user11"))
    paired = {}
    for before, after in pairs:
        gain = mse[before] - mse[after]
        ci = np.quantile(gain[samples].mean(1), [0.025, 0.975])
        paired[after + "_vs_" + before] = {
            "gain_hz2": float(gain.mean()), "ci95_hz2": ci.tolist(),
            "relative_gain": float(gain.mean() / mse[before].mean()),
            "positive_users": int(np.sum(gain > 0)),
            "gain_hz2_by_user": {str(u): float(v) for u, v in zip(names, gain)},
        }
    return {"rmse_hz": {k: float(np.sqrt(v.mean())) for k, v in mse.items()}, "paired": paired}


def test_band(panel, room3, high):
    data, train, target, exchange, _ = panel
    rms = rms_frequency(data, high)
    source, pred, _ = reconstruct(data, rms, train, target, exchange)
    verify_unseen_receiver(data, rms, train, target, exchange, pred)
    limit, _ = limit_parameters(source)
    people = data["subject"][target]
    cal = np.isin(people, [10, 11])
    test = ~cal
    donor_residual = rms[target[cal]] - pred["ridge"][cal]
    bias = donor_residual.mean(axis=(0, 2), keepdims=True)

    old, train3, donor3, _, _ = room3
    rms3 = rms_frequency(old, high)
    pred3 = components(old, rms3, train3, donor3, geometry(old, donor3))
    other_bias = (rms3[donor3] - pred3["ridge"]).mean(axis=(0, 2), keepdims=True)

    ridge = pred["ridge"][test]
    cap = FRACTION * np.clip(pred["anisotropic"][test] - ridge, -limit, limit)
    calibrated = {
        "template": pred["template"][test], "ridge": ridge, "capped": ridge + cap,
        "room1_link": np.maximum(0, ridge + bias),
        "room1_global": np.maximum(0, ridge + bias.mean()),
        "room3_link": np.maximum(0, ridge + other_bias),
        "room1_link_capped": np.maximum(0, ridge + bias + cap),
        "room1_link_swap": np.maximum(0, pred["ridge_swap"][test] + bias),
    }
    by_donor = {}
    for s in (10, 11):
        b = donor_residual[people[cal] == s].mean(axis=(0, 2), keepdims=True)
        by_donor[str(s)] = b.ravel().tolist()
        calibrated[f"only_user{s}"] = np.maximum(0, ridge + b)
    score = summarize(calibrated, rms[target[test]], people[test])
    return {**score, "room1_link_offset_hz": bias.ravel().tolist(),
            "room1_global_offset_hz": float(bias.mean()),
            "room1_link_offset_by_donor_hz": by_donor,
            "room3_link_offset_hz": other_bias.ravel().tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=RESULTS / "06" / "observations.npz")
    parser.add_argument("--extra-train", type=Path, default=RESULTS / "07" / "confirmation.npz")
    parser.add_argument("--room3", type=Path, default=RESULTS / "09" / "challenge.npz")
    parser.add_argument("--panel", type=Path, default=ROUND / "room1panel.npz")
    parser.add_argument("--out", type=Path, default=ROUND / "results.json")
    args = parser.parse_args()
    protocol = hashlib.sha256((ROUND / "protocol.md").read_bytes()).hexdigest()
    if protocol != (ROUND / "protocol.sha256").read_text(encoding="ascii").split()[0].lower():
        raise ValueError("Protocol checksum mismatch.")
    panel = load_cohorts(args.train, args.panel, (args.extra_train,))
    room3 = load_cohorts(args.train, args.room3, (args.extra_train,))
    data, train, target, exchange, _ = panel
    old, train3, donor3, _, _ = room3
    np.testing.assert_array_equal(data["event_id"][train], old["event_id"][train3])
    np.testing.assert_array_equal(np.unique(data["subject"][target]), np.arange(10, 18))
    np.testing.assert_array_equal(np.unique(data["session"][target]), ["20181130"])
    np.testing.assert_array_equal(np.unique(old["subject"][donor3]), [7, 8])
    np.testing.assert_array_equal(np.unique(old["session"][donor3]), ["20181211"])
    np.testing.assert_array_equal(np.unique(data["gesture"][target]), [1, 2])
    np.testing.assert_array_equal(np.unique(data["orientation"][target]), [1, 3])
    people = data["subject"][target]
    cal = np.isin(people, [10, 11])
    np.testing.assert_array_equal(data["subject"][exchange[target]], people)
    ids = data["event_id"][target]
    result = {"protocol_sha256": protocol, "train_ids": data["event_id"][train].tolist(),
              "room3_calibration_ids": old["event_id"][donor3].tolist(),
              "calibration_ids": ids[cal].tolist(), "test_ids": ids[~cal].tolist(),
              "events_by_user": {str(s): int((people == s).sum()) for s in np.unique(people)},
              "bands": {str(high): test_band(panel, room3, high) for high in (60, 45)}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Room 1 scored {sum(~cal)} test events after calibration on {sum(cal)} distinct events.")


if __name__ == "__main__":
    main()
