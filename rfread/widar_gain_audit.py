"""Decompose the held-out error gain from the Widar directional correction."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .widar_confirmation import RESULTS, load_cohorts
from .widar_holdout import BOOTSTRAP, geometry, normalize, paired_cohort
from .widar_moments import sqrt_width
from .widar_shrinkage import MODELS, apply_mix, components, train_mix

ROUND = RESULTS / "10"
METRIC_NAMES = ("ridge_mse_hz2", "cross_hz2", "direction_mse_hz2", "normalized_alignment",
                "alignment_benefit_hz2", "amplitude_penalty_hz2", "net_gain_hz2",
                "diagnostic_unconstrained_weight", "diagnostic_convex_weight")


def event_groups(data):
    order, _, groups = paired_cohort(data)
    result = np.empty(len(order), dtype=int)
    result[order] = groups
    return result


def reconstruct(data, rms, train, test, exchange):
    """Generate source predictions with an independent person omitted per fold."""
    subject = data["subject"][train]
    oof = {}
    for person in np.unique(subject):
        others, fold = train[subject != person], train[subject == person]
        for name, value in components(data, rms, others, fold, geometry(data, fold)).items():
            oof.setdefault(name, np.full_like(rms, np.nan))[fold] = value
    source = {name: value[train] for name, value in oof.items()}
    if any(not np.isfinite(value).all() for value in source.values()):
        raise ValueError("Incomplete source person-held-out predictions.")
    weights = {name: train_mix(source, rms[train], parts) for name, parts in MODELS.items()}
    target = components(data, rms, train, test, geometry(data, test), exchange)
    for name, parts in MODELS.items():
        source[name] = apply_mix(source, parts, weights[name])
        for suffix in ("", "_swap"):
            target[name + suffix] = apply_mix(target, parts, weights[name], suffix)
    wrong = dict(target, anisotropic=target["anisotropic_wrong"])
    target["full_blend_wrong"] = apply_mix(wrong, MODELS["full_blend"], weights["full_blend"])
    return source, target, weights


def verify_round9(previous, source, target, weights, rms, train, test):
    for key, named in previous["weights"].items():
        np.testing.assert_array_equal(weights[key], list(named.values()))
    for name, rmse in previous["calibration_rmses_hz"].items():
        np.testing.assert_allclose(np.sqrt(((rms[train] - source[name]) ** 2).mean()), rmse, atol=1e-12)
    for name, rmse in previous["rmse_hz"].items():
        np.testing.assert_allclose(np.sqrt(((rms[test] - target[name]) ** 2).mean()), rmse, atol=1e-12)
    for key, metrics in previous["paired_squared_error"].items():
        candidate, reference = key.split("_vs_", maxsplit=1)
        gain = np.mean((rms[test] - target[reference]) ** 2 - (rms[test] - target[candidate]) ** 2)
        np.testing.assert_allclose(gain, metrics["gain"], atol=1e-12)


def verify_unseen_receiver(data, rms, train, test, exchange, predictions):
    """Only the evaluation copy of a held-out receiver is perturbed."""
    rng = np.random.default_rng(613)
    a = geometry(data, test)
    for held in range(rms.shape[1]):
        perturbed = rms.copy()
        perturbed[test, held] = rng.uniform(5, 55, (len(test), rms.shape[2]))
        changed = components(data, perturbed, train, test, a, exchange)
        for name, value in changed.items():
            np.testing.assert_array_equal(value[:, held], predictions[name][:, held],
                                          err_msg=f"r{held+1} {name}")


def terms(predictions, truth, weight):
    e = truth - predictions["ridge"]
    d = predictions["anisotropic"] - predictions["ridge"]
    measured_gain = e**2 - (truth - predictions["full_blend"])**2
    np.testing.assert_allclose(measured_gain, 2 * weight * e * d - weight**2 * d**2, atol=1e-10)
    return np.stack((e**2, e * d, d**2), axis=-1)


def values(moment, weight):
    ridge, cross, magnitude = np.moveaxis(moment, -1, 0)
    quotient = np.divide(cross, magnitude, out=np.zeros_like(cross), where=magnitude > 0)
    variance = np.sqrt(ridge * magnitude)
    aligned = np.divide(cross, variance, out=np.zeros_like(cross), where=variance > 0)
    benefit = 2 * weight * cross
    penalty = weight**2 * magnitude
    return np.stack((ridge, cross, magnitude, aligned, benefit, penalty,
                     benefit - penalty, quotient, np.clip(quotient, 0, 1)), axis=-1)


def summarize(blocks, weight):
    flat = blocks.reshape(-1, blocks.shape[-1])
    return {"scored_cells": len(flat),
            **dict(zip(METRIC_NAMES, values(flat.mean(0), weight).tolist()))}


def person_cluster_bootstrap(blocks, subjects, groups, seed, weight):
    included = np.unique(groups)
    sums = np.stack([blocks[groups == group].sum(axis=(0, 1, 2)) for group in included])
    cells_per_event = blocks.shape[1] * blocks.shape[2]
    sizes = np.asarray([(groups == group).sum() * cells_per_event for group in included])
    owner = np.asarray([subjects[np.flatnonzero(groups == group)[0]] for group in included])
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(owner == person) for person in np.unique(subjects)]
    draw = np.concatenate([rng.choice(rows, size=(BOOTSTRAP, len(rows))) for rows in strata], axis=1)
    return values(sums[draw].sum(1) / sizes[draw].sum(1, keepdims=True), weight)


def intervals(draws):
    return dict(zip(METRIC_NAMES, np.quantile(draws, (0.025, 0.975), axis=0).T.tolist()))


def grouped(blocks, weight, data, rows):
    out = {}
    for field in ("subject", "position", "orientation", "gesture"):
        column = data[field][rows]
        out[field] = {str(i): summarize(blocks[column == i], weight) for i in np.unique(column)}
    out["held_receiver"] = {str(i + 1): summarize(blocks[:, i], weight)
                            for i in range(blocks.shape[1])}
    out["center_seconds"] = {str(float(t)): summarize(blocks[:, :, i], weight)
                             for i, t in enumerate(data["centers_s"])}
    return out


def examine_band(data, train, test, exchange, groups, freq_limit, previous):
    freq = data["freq_hz"].astype(np.float64)
    inside = np.abs(freq) <= freq_limit
    rms = sqrt_width(normalize(data["power"][..., inside].astype(np.float64)) @ freq[inside]**2)
    source, target, weights = reconstruct(data, rms, train, test, exchange)
    verify_round9(previous, source, target, weights, rms, train, test)
    verify_unseen_receiver(data, rms, train, test, exchange, target)
    w_ridge, w_iso, weight = weights["full_blend"]
    if w_iso != 0 or not np.isclose(w_ridge + weight, 1):
        raise ValueError("The directional decomposition uses ridge plus anisotropic only.")
    by_domain, draws = {}, []
    for name, rows, predictions, seed in (("room2_oof", train, source, 945),
                                           ("room3_holdout", test, target, 722)):
        blocks = terms(predictions, rms[rows], weight)
        samples = person_cluster_bootstrap(blocks, data["subject"][rows], groups[rows], seed, weight)
        draws.append(samples)
        by_domain[name] = {"point": summarize(blocks, weight), "ci95": intervals(samples),
                           "events": len(rows), "groups": len(np.unique(groups[rows])),
                           "strata": grouped(blocks, weight, data, rows)}
    summary = by_domain["room3_holdout"]["point"], by_domain["room2_oof"]["point"]
    return {"frozen_directional_weight": float(weight),
            "round9_reproduced": True, "hidden_replacement_bit_exact": True,
            **by_domain,
            "room3_minus_room2": {"point": {key: summary[0][key] - summary[1][key]
                                             for key in METRIC_NAMES},
                                  "ci95": intervals(draws[1] - draws[0])}}


def protocol_sha256():
    expected = (ROUND / "protocol.sha256").read_text(encoding="ascii").split()[0]
    actual = hashlib.sha256((ROUND / "protocol.md").read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError("The pre-run protocol differs from its recorded SHA256.")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=RESULTS / "06" / "observations.npz")
    parser.add_argument("--extra-train", type=Path, default=RESULTS / "07" / "confirmation.npz")
    parser.add_argument("--challenge", type=Path, default=RESULTS / "09" / "challenge.npz")
    parser.add_argument("--round9", type=Path, default=RESULTS / "09" / "results.json")
    parser.add_argument("--out", type=Path, default=ROUND / "results.json")
    args = parser.parse_args()
    digest = protocol_sha256()
    data, train, test, exchange, _ = load_cohorts(args.train, args.challenge, (args.extra_train,))
    previous = json.loads(args.round9.read_text(encoding="utf-8"))
    if data["event_id"][train].tolist() != previous["train_ids"] or data["event_id"][test].tolist() != previous["test_ids"]:
        raise ValueError("Round 10 cohort does not match Round 9.")
    groups = event_groups(data)
    result = {"protocol_sha256": digest, "units": "Hz and Hz²",
              "train_ids": previous["train_ids"], "test_ids": previous["test_ids"],
              "bootstrap_draws": BOOTSTRAP, "conditions": {}}
    for band in (60, 45):
        key = str(band)
        result["conditions"][key] = examine_band(data, train, test, exchange, groups, band,
                                                  previous["conditions"][key])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{len(train)} source OOF and {len(test)} held-out events; protocol SHA256 {digest}")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
