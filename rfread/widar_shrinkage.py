"""Learn how much geometry to retain on Room 2 and test on Room 3 recordings."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from .widar_confirmation import RESULTS, comparisons, load_cohorts
from .widar_holdout import RIDGE, geometry, linear_map, matching_template, normalize
from .widar_moments import isotropic_projection, project_moment, sqrt_width

MODELS = {"geometry_blend": ("isotropic", "anisotropic"),
          "ridge_iso_blend": ("ridge", "isotropic"),
          "full_blend": ("ridge", "isotropic", "anisotropic")}


def components(data, rms, train, test, a, exchange=None):
    labels = np.column_stack([data[name] for name in ("gesture", "position", "orientation")])
    base = matching_template(rms, labels, train, np.arange(len(rms)))
    differences = rms - base
    delta = rms**2 - base**2
    models = {}
    observed_rows = {"": test} if exchange is None else {"": test, "_swap": exchange[test]}
    for hidden in range(6):
        other = np.delete(np.arange(6), hidden)
        x = differences[:, other].transpose(0, 2, 1)
        fit = linear_map(x[train], differences[train, hidden], RIDGE)
        ref = base[test, hidden]
        models.setdefault("template", []).append(ref)
        for suffix, use in observed_rows.items():
            power = delta[use][:, other]
            iso = isotropic_projection(a, other, hidden, power)
            aniso = project_moment(a, other, hidden, power, psd=False)
            values = {"ridge": np.maximum(0, ref + fit(x[use]).squeeze(-1)),
                      "isotropic": sqrt_width(ref**2 + iso), "anisotropic": sqrt_width(ref**2 + aniso)}
            for name, estimate in values.items():
                models.setdefault(name + suffix, []).append(estimate)
        models.setdefault("anisotropic_wrong", []).append(sqrt_width(
            ref**2 + project_moment(a, np.roll(other, 1), hidden, delta[test][:, other], psd=False)))
    return {k: np.stack(pred, axis=1) for k, pred in models.items()}


def apply_mix(components_by_name, names, weights, suffix=""):
    return sum(value * components_by_name[name + suffix] for name, value in zip(names, weights))


def train_mix(components_by_name, truth, names):
    search = (np.asarray(trial) / 10 for trial in itertools.product(range(11), repeat=len(names))
              if sum(trial) == 10)
    # On exact ties prefer earlier listed, simpler components.
    return min(search, key=lambda weights: (
        np.mean((truth - apply_mix(components_by_name, names, weights))**2), tuple(-weights)))


def experiment(data, train, test, exchange, cluster, max_hz):
    freq = data["freq_hz"].astype(np.float64)
    select = np.abs(freq) <= max_hz
    rms = sqrt_width(normalize(data["power"][..., select].astype(np.float64)) @ freq[select]**2)
    oof = {}
    train_subject = data["subject"][train]
    for subject in np.unique(train_subject):
        split, validation = train[train_subject != subject], train[train_subject == subject]
        fold = components(data, rms, split, validation, geometry(data, validation))
        for name, preds in fold.items():
            oof.setdefault(name, np.full_like(rms, np.nan))[validation] = preds
    if any(not np.isfinite(v[train]).all() for v in oof.values()):
        raise ValueError("Missing calibration predictions.")
    inputs = {name: pred[train] for name, pred in oof.items()}
    chosen = {name: train_mix(inputs, rms[train], parts) for name, parts in MODELS.items()}
    held = components(data, rms, train, test, geometry(data, test), exchange)
    for model, names in MODELS.items():
        for suffix in ("", "_swap"):
            held[model + suffix] = apply_mix(held, names, chosen[model], suffix)
    full_wrong = dict(held, anisotropic=held["anisotropic_wrong"])
    held["full_blend_wrong"] = apply_mix(full_wrong, MODELS["full_blend"], chosen["full_blend"])
    loss = {label: (prediction - rms[test])**2 for label, prediction in held.items()}
    return {
        "weights": {name: {key: float(weight) for key, weight in zip(MODELS[name], v)}
                    for name, v in chosen.items()},
        "calibration_rmses_hz": {name: float(np.sqrt(np.mean((rms[train] - apply_mix(inputs, MODELS[name], v))**2)))
                                 for name, v in chosen.items()},
        "rmse_hz": {name: float(np.sqrt(np.mean(v))) for name, v in loss.items()},
        "paired_squared_error": comparisons(loss, data["subject"][test], cluster, (
            ("template", "ridge"), ("template", "full_blend"), ("ridge", "full_blend"),
            ("ridge_iso_blend", "full_blend"), ("geometry_blend", "full_blend"),
            ("full_blend_swap", "full_blend"), ("full_blend_wrong", "full_blend"))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=RESULTS / "06" / "observations.npz")
    parser.add_argument("--extra-train", type=Path, default=RESULTS / "07" / "confirmation.npz")
    parser.add_argument("--challenge", type=Path, default=RESULTS / "09" / "challenge.npz")
    parser.add_argument("--out", type=Path, default=RESULTS / "09" / "results.json")
    args = parser.parse_args()
    data, train, test, exchange, cluster = load_cohorts(args.train, args.challenge, (args.extra_train,))
    result = {"scored_events": len(test), "training_events": len(train),
              "train_ids": data["event_id"][train].tolist(), "test_ids": data["event_id"][test].tolist(),
              "test_cohort": "Room 3 participants and date withheld from all calibration", "conditions": {}}
    for max_hz in (60, 45):
        result["conditions"][str(max_hz)] = experiment(data, train, test, exchange, cluster, max_hz)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{len(test)} independent events scored; results written to {args.out}")


if __name__ == "__main__":
    main()
