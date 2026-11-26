"""Test a source-calibrated limit on the amplitude of Widar geometry corrections."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .widar_confirmation import RESULTS, comparisons, load_cohorts
from .widar_gain_audit import reconstruct, verify_unseen_receiver
from .widar_holdout import geometry, normalize
from .widar_moments import sqrt_width
from .widar_shrinkage import components

ROUND = RESULTS / "12"
FRACTION = 0.10
QUANTILE = 0.90


def rms_frequency(data, high):
    freq = data["freq_hz"].astype(float)
    keep = np.abs(freq) <= high
    return sqrt_width(normalize(data["power"][..., keep].astype(float)) @ freq[keep]**2)


def limit_parameters(source):
    """Match the uniform control to the clipped correction's source energy, per receiver."""
    delta = source["anisotropic"] - source["ridge"]
    limit = np.quantile(np.abs(delta), QUANTILE, axis=(0, 2), keepdims=True)
    energy = (delta**2).mean(axis=(0, 2), keepdims=True)
    capped_delta = np.clip(delta, -limit, limit)
    capped_energy = (capped_delta**2).mean(axis=(0, 2), keepdims=True)
    scale = np.sqrt(np.divide(capped_energy, energy, out=np.zeros_like(energy), where=energy > 0))
    np.testing.assert_allclose(energy * scale**2, capped_energy, atol=1e-10)
    return limit, scale


def apply_rule(inputs, limit, scale, bias):
    ridge = inputs["ridge"]
    delta = inputs["anisotropic"] - ridge
    correction = FRACTION * np.clip(delta, -limit, limit)
    switched = inputs["anisotropic_swap"] - inputs["ridge_swap"]
    wrong = inputs["anisotropic_wrong"] - ridge
    return {
        "template": inputs["template"],
        "ridge": ridge,
        "fixed": ridge + FRACTION * delta,
        "capped": ridge + correction,
        "uniform": ridge + FRACTION * scale * delta,
        "wrong_capped": ridge + FRACTION * np.clip(wrong, -limit, limit),
        "swap_capped": inputs["ridge_swap"] + FRACTION * np.clip(switched, -limit, limit),
        "calibrated_ridge": np.maximum(0, ridge + bias),
        "calibrated_capped": np.maximum(0, ridge + bias + correction),
    }


def test_band(evaluation, donors, high):
    data, train, test, exchange, group = evaluation
    donor_data, donor_train, calibration, _, _ = donors
    rms = rms_frequency(data, high)
    source, target, _ = reconstruct(data, rms, train, test, exchange)
    verify_unseen_receiver(data, rms, train, test, exchange, target)
    limit, scale = limit_parameters(source)

    donor_rms = rms_frequency(donor_data, high)
    donor_preds = components(donor_data, donor_rms, donor_train, calibration,
                             geometry(donor_data, calibration))
    bias = (donor_rms[calibration] - donor_preds["ridge"]).mean(axis=(0, 2), keepdims=True)
    predictions = apply_rule(target, limit, scale, bias)
    loss = {key: (rms[test] - value)**2 for key, value in predictions.items()}
    pairs = (("ridge", "capped"), ("fixed", "capped"), ("uniform", "capped"),
             ("wrong_capped", "capped"), ("swap_capped", "capped"), ("template", "ridge"),
             ("ridge", "calibrated_ridge"), ("calibrated_ridge", "calibrated_capped"))
    delta = target["anisotropic"] - target["ridge"]
    residual = rms[test] - target["ridge"]
    tails = np.abs(delta) > limit
    parts = {}
    for region, mask in (("all", np.ones_like(tails)), ("beyond_limit", tails), ("within_limit", ~tails)):
        if not mask.any():
            parts[region] = {"cells": 0}
            continue
        parts[region] = {"cells": int(mask.sum())}
        for name in ("fixed", "uniform", "capped"):
            adjustment = predictions[name] - predictions["ridge"]
            benefit = 2 * np.mean((residual * adjustment)[mask])
            penalty = np.mean((adjustment**2)[mask])
            gain = np.mean((loss["ridge"] - loss[name])[mask])
            np.testing.assert_allclose(benefit - penalty, gain, atol=1e-10)
            parts[region][name] = dict(alignment_hz2=float(benefit), penalty_hz2=float(penalty),
                                       gain_hz2=float(gain))
    return {
        "source_limit_hz_by_link": limit.ravel().tolist(),
        "uniform_effective_weight_by_link": (FRACTION * scale).ravel().tolist(),
        "donor_bias_hz_by_link": bias.ravel().tolist(),
        "rmse_hz": {name: float(np.sqrt(v.mean())) for name, v in loss.items()},
        "gain_hz2": comparisons(loss, data["subject"][test], group, pairs),
        "geometry_capped_gain_hz2_by_link": (loss["ridge"] - loss["capped"]).mean(axis=(0, 2)).tolist(),
        "geometry_capped_gain_hz2_by_gesture": {
            str(int(label)): float((loss["ridge"] - loss["capped"])[data["gesture"][test] == label].mean())
            for label in np.unique(data["gesture"][test])},
        "tail_diagnostic": parts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=RESULTS / "06" / "observations.npz")
    parser.add_argument("--extra-train", type=Path, default=RESULTS / "07" / "confirmation.npz")
    parser.add_argument("--donors", type=Path, default=RESULTS / "09" / "challenge.npz")
    parser.add_argument("--test", type=Path, default=ROUND / "transfer9.npz")
    parser.add_argument("--out", type=Path, default=ROUND / "results.json")
    args = parser.parse_args()
    protocol = hashlib.sha256((ROUND / "protocol.md").read_bytes()).hexdigest()
    if protocol != (ROUND / "protocol.sha256").read_text(encoding="ascii").split()[0].lower():
        raise ValueError("Protocol checksum mismatch.")
    evaluation = load_cohorts(args.train, args.test, (args.extra_train,))
    donors = load_cohorts(args.train, args.donors, (args.extra_train,))
    data, train, test, _, groups = evaluation
    donor_data, donor_train, calibration, _, _ = donors
    np.testing.assert_array_equal(data["event_id"][train], donor_data["event_id"][donor_train])
    np.testing.assert_array_equal(np.unique(data["subject"][test]), [9])
    np.testing.assert_array_equal(np.unique(donor_data["subject"][calibration]), [7, 8])
    for cohort, rows in ((data, test), (donor_data, calibration)):
        np.testing.assert_array_equal(np.unique(cohort["session"][rows]), ["20181211"])
        np.testing.assert_array_equal(np.unique(cohort["gesture"][rows]), [1, 2])
        np.testing.assert_array_equal(np.unique(cohort["orientation"][rows]), [1, 3])
    test_ids = data["event_id"][test]
    donor_ids = donor_data["event_id"][calibration]
    if np.intersect1d(test_ids, donor_ids).size:
        raise ValueError("Calibration and test events overlap.")
    result = {"protocol_sha256": protocol, "train_ids": data["event_id"][train].tolist(),
              "donor_ids": donor_ids.tolist(), "test_ids": test_ids.tolist(),
              "test_groups": int(len(np.unique(groups))),
              "bands": {str(high): test_band(evaluation, donors, high) for high in (60, 45)}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Scored {len(test)} held-out events, {result['test_groups']} matched groups.")


if __name__ == "__main__":
    main()
