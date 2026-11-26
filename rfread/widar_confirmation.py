"""Confirm short-window Widar receiver prediction on two independent participants."""
import argparse
import json
from pathlib import Path

import numpy as np

from .widar_holdout import (RIDGE, ROOT, centroid_prediction, geometry, linear_map,
                            matching_template, normalize, paired_cohort, paired_interval,
                            spectral_features, spectrum_ridge, w1)

RESULTS = ROOT / "results" / "physical_cycles"
EVENT_FIELDS = ("power", "valid", "subject", "session", "gesture", "position", "orientation",
                "repetition", "event_id", "position_xy_m")
SHARED_FIELDS = ("freq_hz", "receiver_xy_m", "transmitter_xy_m", "centers_s")


def load_cohorts(train_path, confirm_path, additional_train_paths=()):
    arrays, size = {}, 0
    paths = (train_path, *additional_train_paths, confirm_path)
    for phase, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as dat:
            idx, _, _ = paired_cohort(dat)
            for name in EVENT_FIELDS:
                arrays[name] = np.concatenate((arrays[name], dat[name][idx])) if phase else dat[name][idx]
            for name in SHARED_FIELDS:
                if phase:
                    np.testing.assert_allclose(arrays[name], dat[name], err_msg=name)
                else:
                    arrays[name] = dat[name]
            if phase < len(paths) - 1:
                size += len(idx)
    train, test = np.arange(size), np.arange(size, len(arrays["subject"]))
    if np.intersect1d(arrays["subject"][train], arrays["subject"][test]).size:
        raise ValueError("Confirmation participants overlap the training cohort.")
    if np.intersect1d(arrays["session"][train], arrays["session"][test]).size:
        raise ValueError("Confirmation dates overlap the training cohort.")
    order, pair, group = paired_cohort(arrays)
    if len(order) != len(arrays["subject"]):
        raise ValueError("Unexpected change to the combined matched cohort.")
    exchange = np.empty_like(pair)
    clusters = np.empty_like(group)
    exchange[order] = order[pair]
    clusters[order] = group
    return arrays, train, test, exchange, clusters[test]


def center_time(values):
    return values - values.mean(1, keepdims=True)


def centered_spectrum(pdf, base, freq, other, hidden, train, test, pair):
    # Center only the observed channels in the test event.
    observed = spectral_features(pdf[:, other], freq) - spectral_features(base[:, other], freq)
    X = observed.transpose(0, 2, 1, 3).reshape(len(pdf), pdf.shape[2], -1)
    X = center_time(X)
    fit = linear_map(X[train], center_time(pdf[train, hidden] - base[train, hidden]), RIDGE)
    out = {}
    for name, observation in (("centered", X[test]), ("centered_swap", X[pair[test]]),
                              ("centered_shift", np.roll(X[test], 2, axis=1))):
        p = np.maximum(0, base[test, hidden] + fit(observation))
        mass = p.sum(-1, keepdims=True)
        out[name] = np.divide(p, mass, out=base[test, hidden].copy(), where=mass > 0)
    return out


def evaluate(data, train, test, pair, cluster):
    freq = data["freq_hz"]
    pdf = normalize(data["power"].astype(np.float64))
    moments = pdf @ freq
    conditions = np.column_stack([data[name] for name in ("gesture", "position", "orientation")])
    base = matching_template(pdf, conditions, train, np.arange(len(pdf)))
    a = geometry(data, test)
    spec_errors, signed_errors = {}, {}
    for hidden in range(6):
        other = np.delete(np.arange(6), hidden)
        fitted = spectrum_ridge(pdf, base, freq, other, hidden, train, np.r_[test, pair[test]])
        models = {"template": base[test, hidden], "r6_ridge": fitted[:len(test)],
                  "r6_swap": fitted[len(test):],
                  **centered_spectrum(pdf, base, freq, other, hidden, train, test, pair)}
        for name, prediction in models.items():
            score = w1(pdf[test, hidden], prediction, freq)
            spec_errors.setdefault(name, []).append(score)
        f = moments[test, hidden]
        seen = moments[test][:, other]
        signed_models = {"zero": np.zeros_like(f),
                         "median": np.median(seen, axis=1),
                         "mean": seen.mean(1),
                         "geometry": centroid_prediction(a, other, hidden, seen),
                         "geometry_wrong": centroid_prediction(a, other, hidden, seen, wrong=True),
                         "geometry_swap": centroid_prediction(a, other, hidden, moments[pair[test]][:, other])}
        for name, prediction in signed_models.items():
            signed_errors.setdefault(name, []).append((f - prediction) ** 2)
    scores = {name: np.stack(v, axis=1) for name, v in spec_errors.items()}
    squared = {name: np.stack(v, axis=1) for name, v in signed_errors.items()}
    subject = data["subject"][test]
    return {
        "scored_events": len(test),
        "train_events": len(train),
        "test_subjects": np.unique(subject).tolist(),
        "train_subjects": np.unique(data["subject"][train]).tolist(),
        "test_ids": data["event_id"][test].tolist(),
        "train_ids": data["event_id"][train].tolist(),
        "w1_hz": {k: float(v.mean()) for k, v in scores.items()},
        "signed_rmse_hz": {k: float(np.sqrt(v.mean())) for k, v in squared.items()},
        "w1_paired": comparisons(scores, subject, cluster, (
            ("template", "r6_ridge"), ("r6_swap", "r6_ridge"), ("template", "centered"),
            ("centered_swap", "centered"), ("centered_shift", "centered"), ("r6_ridge", "centered"))),
        "signed_paired_sse": comparisons(squared, subject, cluster, (
            ("zero", "geometry"), ("median", "geometry"), ("mean", "geometry"),
            ("geometry_wrong", "geometry"), ("geometry_swap", "geometry"))),
    }


def comparisons(loss, subject, cluster, pairs):
    result = {}
    for condition, model in pairs:
        gain = loss[condition] - loss[model]
        result[f"{model}_vs_{condition}"] = {
            "gain": float(gain.mean()),
            "relative_gain": float(gain.mean() / loss[condition].mean()),
            "ci95": paired_interval(gain, subject, cluster),
            "gain_by_subject": {str(p): float(gain[subject == p].mean()) for p in np.unique(subject)},
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=RESULTS / "06" / "observations.npz")
    parser.add_argument("--confirm", type=Path, default=RESULTS / "07" / "confirmation.npz")
    parser.add_argument("--out", type=Path, default=RESULTS / "07" / "results.json")
    args = parser.parse_args()
    score = evaluate(*load_cohorts(args.train, args.confirm))
    args.out.write_text(json.dumps(score, indent=2) + "\n", encoding="utf-8")
    print(f"{score['scored_events']} independent participant events; results written to {args.out}")


if __name__ == "__main__":
    main()
