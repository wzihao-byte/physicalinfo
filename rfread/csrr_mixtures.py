"""Test RF estimates of nominal mixture fraction under joint day and recipe holdout."""

import argparse
from collections import Counter, defaultdict
import csv
from io import TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import csrr_reference as source


OUT = source.OUT
RIDGE_PENALTY = 1.
REFERENCE_BAND = (1.9e9, 2.3e9)


def freeze(out, *, create=False):
    preview_path = out / "reference_preview.json"
    preview = source.read(preview_path)
    if not preview["passed"] or preview["acquisition_sha256"] != source.sha(out / "acquisition.json"):
        raise ValueError("The independent CSRR reference screen failed or changed")
    paths = (Path("rfread/csrr_mixtures.py"), Path("rfread/csrr_reference.py"), Path("rfread/csrr_mendeley_acquire.py"),
             *(out / name for name in ("acquisition.json", "reference_protocol.md", "selection.md", "protocol.md", "reference_preview.json")))
    manifest = {path.as_posix(): source.sha(path) for path in paths}
    lock = out / "freeze.json"
    if lock.exists():
        if source.read(lock) != manifest:
            raise ValueError("The frozen CSRR data custody, protocol, or scoring sources changed")
    elif create:
        source.write(lock, manifest)
    else:
        raise ValueError("Freeze the CSRR experimental design before decoding RF amplitudes")
    return preview


def read_magnitude(archive, member, axis):
    with archive.open(member) as binary, TextIOWrapper(binary, encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        if tuple(next(rows)) != source.SWEEP_COLUMNS:
            raise ValueError(f"Unexpected released source fields in {member}")
        values = np.array([[float(value) for value in row] for row in rows if row])
    if values.shape != (len(axis), 3) or not np.array_equal(values[:, 0], axis) or not np.isfinite(values).all():
        raise ValueError(f"The original frequency grid or coefficient values differ in {member}")
    magnitude = np.hypot(values[:, 1], values[:, 2])
    if not (magnitude > 0.).all():
        raise ValueError(f"A released CSRR coefficient has zero magnitude in {member}")
    return 20. * np.log10(magnitude)


def collect_sweeps(out, preview):
    path = source.verified_path(source.read(out / "acquisition.json")["archive"])
    axis = np.array(preview["frequency_axis_hz"])
    metadata = preview["sample_members"]
    with ZipFile(path) as archive:
        raw = np.stack([read_magnitude(archive, row["member"], axis) for row in metadata])
        baseline = {session: read_magnitude(archive, member, axis) for session, member in preview["baseline_members"].items()}
    return metadata, axis, raw, baseline


def aggregate(metadata, raw, axis, baselines, *, order_ready):
    groups = defaultdict(list)
    for row, stamp in enumerate(metadata):
        groups[stamp["day"], stamp["level"], stamp["vial"]].append(row)
    keys = sorted(groups)
    bucket = [groups[key] for key in keys]

    def by_vial(array):
        return np.stack([np.mean(array[index], axis=0) for index in bucket])

    full = by_vial(raw)
    obs = {"raw_full": full}
    if all(stamp["session"] in baselines for stamp in metadata):
        obs["baseline_subtracted"] = by_vial(raw - np.stack([baselines[stamp["session"]] for stamp in metadata]))
    band = (axis >= REFERENCE_BAND[0]) & (axis <= REFERENCE_BAND[1])
    if band.any() and axis[0] <= 2.1e9 <= axis[-1]:
        notch = axis[band][np.argmin(full[:, band], axis=1)] / 1.e9
        point = full[:, np.argmin(abs(axis - 2.1e9))]
        obs.update({"notch_frequency": notch[:, None], "point_amplitude": point[:, None],
                    "notch_and_point": np.column_stack((notch, point))})
    if order_ready:
        order = [[metadata[i]["order_fraction"] for i in index if metadata[i]["order_fraction"] is not None]
                 for index in bucket]
        obs["order_only"] = np.array([[float(np.mean(values)) if values else np.nan] for values in order])
    return keys, bucket, obs


def wrong_baseline_features(metadata, raw, baselines, bucket, held_day, training_days):
    first_session = {day: min(session for session in baselines if session.startswith(day + "_")) for day in training_days}
    alternate = {day: first_session[min(set(training_days) - {day})] for day in (*training_days, held_day)}
    wrong = raw - np.stack([baselines[alternate[row["day"]]] for row in metadata])
    return np.stack([wrong[ids].mean(axis=0) for ids in bucket])


def weights_for(cases):
    cell_counts = Counter((day, level) for day, level, _ in cases)
    levels_by_day = Counter(day for day, _ in cell_counts)
    return np.array([1. / (len(levels_by_day) * levels_by_day[day] * cell_counts[day, level]) for day, level, _ in cases])


def fit_predict(features, target, training, evaluate, keys, min_scale):
    training = training & np.isfinite(features).all(axis=1)
    finite = np.isfinite(features).all(axis=1)
    fitted = features[training]
    w = weights_for([key for key, use in zip(keys, training) if use])
    center = np.average(fitted, axis=0, weights=w)
    scale = np.sqrt(np.average((fitted - center) ** 2, axis=0, weights=w))
    scale = np.where(scale > min_scale, scale, min_scale if min_scale > 0. else 1.)
    z = (fitted - center) / scale
    intercept = np.average(target[training], weights=w)
    cov = z.T @ (w[:, None] * z)
    beta = np.linalg.solve(cov + RIDGE_PENALTY * np.eye(fitted.shape[1]), z.T @ (w * (target[training] - intercept)))
    estimate = np.full(len(keys), np.nan)
    keep = evaluate & finite
    estimate[keep] = intercept + ((features[keep] - center) / scale) @ beta
    return estimate


def eval_folds(keys, features, dates, test_levels, *, sweep_inputs=None):
    date_ids = np.array([row[0] for row in keys])
    levels = np.array([row[1] for row in keys])
    y = levels / 100.
    primary = "baseline_subtracted" if "baseline_subtracted" in features else "raw_full"
    rows, folds = [], []
    for day in dates:
        other_days = [date for date in dates if date != day]
        source_mask = np.isin(date_ids, other_days)
        on_date = date_ids == day
        data = dict(features)
        if sweep_inputs is not None and len(dates) >= 3 and primary == "baseline_subtracted":
            data["wrong_baseline"] = wrong_baseline_features(*sweep_inputs, day, other_days)
        for level in test_levels:
            train = source_mask & (levels != level)
            test = on_date & (levels == level)
            alternate = on_date & np.isin(levels, test_levels) & (levels != level)
            evaluate = test | alternate
            models = {name: fit_predict(x, y, train, evaluate, keys, .01 if x.shape[1] > 2 else 0.)
                      for name, x in data.items()}
            mean = np.average(y[train], weights=weights_for([key for key, keep in zip(keys, train) if keep]))
            models["no_rf"] = np.full(len(keys), mean)
            scored = {}
            for name, estimate in models.items():
                values = estimate[test]
                finite = np.isfinite(values)
                scored[name] = {"n": int(finite.sum()), "mae": float(np.mean(abs(values[finite] - level / 100.))) if finite.any() else None}
            wrong_labels = [float(np.mean(abs(models[primary][on_date & (levels == alternative)] - level / 100.)))
                            for alternative in test_levels if alternative != level]
            scored["within_day_mispaired"] = {"n": int(alternate.sum()), "mae": float(np.mean(wrong_labels))}
            folds.append({"day": day, "level": level, "training": int(train.sum()), "test": int(test.sum()), "by_method": scored})
            for i in np.flatnonzero(test):
                rows.append({"day": day, "level": level, "vial": keys[i][2],
                             "predictions": {name: float(pred[i]) if np.isfinite(pred[i]) else None for name, pred in models.items()}})
    return rows, folds, primary


def fold_average(folds, method):
    values = [row["by_method"][method]["mae"] for row in folds if method in row["by_method"]]
    covered = [v for v in values if v is not None]
    return float(np.mean(covered)) if covered else None


def panel_summary(folds, dates):
    methods = list(dict.fromkeys(name for row in folds for name in row["by_method"]))
    return {"joint_macro_mae": {name: fold_average(folds, name) for name in methods},
            "by_day": {day: {name: fold_average([row for row in folds if row["day"] == day], name) for name in methods} for day in dates},
            "by_level": {str(level): {name: fold_average([row for row in folds if row["level"] == level], name) for name in methods}
                         for level in sorted({row["level"] for row in folds})},
            "leave_one_day_out": {day: {name: fold_average([row for row in folds if row["day"] != day], name) for name in methods}
                                  for day in dates}}


def gates(panel, primary):
    scores, days = panel["joint_macro_mae"], list(panel["by_day"].values())
    comparisons = {"absolute_error": scores[primary] <= .10, "above_no_rf": scores["no_rf"] - scores[primary] >= .03,
                   "above_mispaired": scores["within_day_mispaired"] - scores[primary] >= .03,
                   "at_least_two_days": sum(day[primary] < day["no_rf"] for day in days) >= 2}
    scalar = [key for key in ("notch_frequency", "point_amplitude") if key in scores]
    best = min(scalar, key=scores.get) if scalar else None
    full = best is not None and scores[best] - scores[primary] >= .02 and sum(day[primary] < day[best] for day in days) >= 2
    baseline = primary == "baseline_subtracted" and "wrong_baseline" in scores and all(
        scores[name] - scores[primary] >= .01 for name in ("raw_full", "wrong_baseline")) and sum(
            day[primary] < min(day["raw_full"], day["wrong_baseline"]) for day in days) >= 2
    return {"physical_checks": comparisons, "physical_passed": all(comparisons.values()),
            "stronger_than_scalar": full, "scalar_comparator": best, "baseline_gain_passed": baseline}


def score(out):
    preview = freeze(out)
    metadata, axis, raw, baselines = collect_sweeps(out, preview)
    keys, buckets, features = aggregate(metadata, raw, axis, baselines, order_ready=preview["order_control_ready"])
    days, levels = preview["days"], preview["tested_levels"]
    order_raw_verified = sum(row["order_fraction"] is not None for row in metadata)
    trial, folds, main = eval_folds(keys, features, days, levels, sweep_inputs=(metadata, raw, baselines, buckets))
    panel = panel_summary(folds, days)
    strict_days = [day for day in days if day not in preview["folder_filename_date_conflicts"]]
    strict_models = {name: values for name, values in features.items() if name in ("raw_full", main)}
    strict_trial, strict_folds, _ = eval_folds(keys, strict_models, strict_days, levels) if len(strict_days) >= 2 else ([], [], main)
    source.write(out / "trials.json", {"rows": trial, "folds": folds, "strict_date_rows": strict_trial, "strict_date_folds": strict_folds})
    baseline_db = np.stack(list(baselines.values())) if baselines else np.empty((0, len(axis)))
    np.savez_compressed(out / "magnitudes.npz", axis_hz=axis, members=[row["member"] for row in metadata],
                        raw_db=raw, baseline_sessions=list(baselines), baseline_db=baseline_db)
    result = {"primary_method": main, "scored_sweeps": len(metadata), "order_mapped_sweeps": order_raw_verified,
              "unique_day_vials": len(keys), "scored_trials": len(trial), "joint": panel,
              "strict_dates": panel_summary(strict_folds, strict_days) if strict_folds else None,
              "strict_date_trials": len(strict_trial), **gates(panel, main)}
    source.write(out / "results.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("freeze", "score"), required=True)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(OUT, create=True)
        print(json.dumps({"freeze_sha256": source.sha(OUT / "freeze.json")}))
    else:
        result = score(OUT)
        print(json.dumps({key: result[key] for key in ("primary_method", "physical_passed", "stronger_than_scalar", "baseline_gain_passed")}))


if __name__ == "__main__":
    main()
