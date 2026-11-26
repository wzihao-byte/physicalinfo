"""Test CaRaCTO-3D native bearings against frozen OptiTrack placement pairs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "44"
DRAWS = 10_000
SEED = 44021
COUNT_ANOMALIES = {10, 30}


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for data in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(data)
    return hasher.hexdigest()


def checked_inputs():
    for name, extension in (("protocol", "md"), ("freeze", "json")):
        if digest(OUT / f"{name}.{extension}") != (OUT / f"{name}.sha256").read_text(encoding="ascii").strip():
            raise ValueError(f"Frozen {name} changed.")
    freeze = json.loads((OUT / "freeze.json").read_text(encoding="utf-8"))
    for name, expected in freeze["workspace"].items():
        if digest(OUT.parents[2] / name) != expected:
            raise ValueError(f"Frozen source changed: {name}.")
    acquisition = json.loads((OUT / "acquisition.json").read_text(encoding="utf-8"))
    reference = json.loads((OUT / "reference_screen.json").read_text(encoding="utf-8"))
    if set(acquisition["members"]) != set(reference["positions"]) or len(reference["positions"]) != 40:
        raise ValueError("Published detections and frozen placements disagree.")
    for item in acquisition["members"].values():
        if digest(item["path"]) != item["sha256"]:
            raise ValueError("Published detection payload digest does not match.")
    return acquisition, reference


def read_detections(path):
    """Per placement, use the full detection list and the pinned author's sign."""
    with np.load(path, allow_pickle=False) as arrays:
        range_m = arrays["range_m"]
        raw_angle_rad = arrays["angle_rad"]
    if range_m.ndim != 1 or raw_angle_rad.shape != range_m.shape:
        raise ValueError("Risks ambiguous range/angle association in a detection burst.")
    valid = np.isfinite(range_m) & np.isfinite(raw_angle_rad)
    good, angle = range_m[valid].astype(float), raw_angle_rad[valid].astype(float)
    if len(good) < 3:
        return None
    return {
        "published_detections": int(len(valid)), "joint_finite_detections": len(good),
        "rf_range_m": float(good.mean()),
        "rf_azimuth_deg": float(-np.rad2deg(angle.mean())),
        "rf_azimuth_wrong_sign_deg": float(np.rad2deg(angle.mean())),
        "rf_azimuth_folded_deg": float(abs(np.rad2deg(angle.mean()))),
        "rf_range_median_m": float(np.median(good)),
        "rf_azimuth_median_deg": float(-np.rad2deg(np.median(angle))),
        "rf_within_position_range_sd_m": float(good.std()),
        "rf_within_position_angle_sd_deg": float(np.rad2deg(angle.std())),
    }


def read_all(acquisition, reference):
    rows = {}
    for slot, ref in sorted(reference["positions"].items(), key=lambda item: item[1]["position_index"]):
        rf = read_detections(acquisition["members"][slot]["path"])
        if rf is None:
            raise ValueError(f"Insufficient finite paired RF detections at placement {slot}.")
        rows[slot] = {"slot": slot, "placement": ref["position_index"], "range_m": ref["range_m"],
                      "azimuth_deg": ref["azimuth_deg"], "elevation_deg": ref["elevation_deg"],
                      "index_order": ref["position_index"], "camera_start_ms": ref["camera_start_ms"], **rf}
    return rows


def mean_interval(values):
    rng = np.random.default_rng(SEED)
    draws = rng.choice(values, size=(DRAWS, len(values)), replace=True).mean(axis=1)
    return {"estimate": float(values.mean()), "ci95": np.quantile(draws, [.025, .975]).tolist()}


def direction_summary(prediction, reference):
    aligned = np.sign(prediction) * np.sign(reference)
    score = (aligned > 0) + .5 * (aligned == 0)
    masks = (reference > 0, reference < 0)
    by_direction = [
        {"pairs": int(rows.sum()), "accuracy": float(score[rows].mean()) if rows.any() else None}
        for rows in masks
    ]
    balanced = np.mean([row["accuracy"] for row in by_direction]) if all(r["pairs"] for r in by_direction) else None
    return {"pooled": float(score.mean()), "balanced": float(balanced) if balanced is not None else None,
            "positive": by_direction[0], "negative": by_direction[1]}


def reference_baselines(positions, first, second, quantity):
    """Interpolate index/time labels, and predict bearing with only measured range."""
    remaining = [row for key, row in positions.items() if key not in (first, second)]
    y = np.asarray([row[quantity] for row in remaining])
    a, b = positions[first], positions[second]
    interpolated = []
    for field in ("index_order", "camera_start_ms"):
        stamps = np.asarray([row[field] for row in remaining])
        order = np.argsort(stamps, kind="stable")
        prediction = np.interp([a[field], b[field]], stamps[order], y[order])
        interpolated.append(float(prediction[1] - prediction[0]))
    range_delta = None
    if quantity == "azimuth_deg":
        x = np.asarray([row["rf_range_m"] for row in remaining])
        x = np.column_stack([np.ones(len(remaining)), x])
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        range_delta = float(beta[1] * (b["rf_range_m"] - a["rf_range_m"]))
    return *interpolated, range_delta


def pair_records(positions, specs, panel):
    rows = []
    for spec in specs:
        first, second = spec["first_slot"], spec["second_slot"]
        a, b = positions[first], positions[second]
        row = {"panel": panel, "first_slot": first, "second_slot": second,
               "first_position": a["placement"], "second_position": b["placement"],
               "delta_azimuth_deg": spec["delta_azimuth_deg"],
               "delta_range_m": spec["delta_range_m"], "delta_elevation_deg": spec["delta_elevation_deg"],
               "camera_start_gap_s": (b["camera_start_ms"] - a["camera_start_ms"]) / 1000}
        for field in ("rf_azimuth_deg", "rf_azimuth_wrong_sign_deg", "rf_azimuth_folded_deg",
                      "rf_range_m", "rf_range_median_m", "rf_azimuth_median_deg"):
            row[f"delta_{field}"] = b[field] - a[field]
        index, time, range_only = reference_baselines(positions, first, second, "azimuth_deg")
        row.update(index_only_azimuth_deg=index, time_only_azimuth_deg=time, range_only_azimuth_deg=range_only)
        row["index_only_range_m"], row["time_only_range_m"], _ = reference_baselines(
            positions, first, second, "range_m")
        row["azimuth_endpoint_mae_deg"] = (
            abs(a["rf_azimuth_deg"] - a["azimuth_deg"]) + abs(b["rf_azimuth_deg"] - b["azimuth_deg"])) / 2
        row["swapped_azimuth_endpoint_mae_deg"] = (
            abs(a["rf_azimuth_deg"] - b["azimuth_deg"]) + abs(b["rf_azimuth_deg"] - a["azimuth_deg"])) / 2
        rows.append(row)
    return rows


def score_change(rows, reference_key, main_key, comparison, rank_control=False):
    if len(rows) < 2:
        return {"pairs": len(rows)}
    truth = np.asarray([row[reference_key] for row in rows])
    pred = np.asarray([row[main_key] for row in rows])
    errors = abs(pred - truth)
    methods = {"zero": np.zeros_like(pred), **{name: np.asarray([row[key] for row in rows])
                                             for name, key in comparison.items()}}
    if rank_control:
        rank_amplitude = [np.median(np.delete(abs(truth), i)) for i in range(len(truth))]
        methods["rf_order_with_loo_constant_scale"] = np.sign(pred) * rank_amplitude
    baseline = {}
    for name, estimate in methods.items():
        loss = abs(estimate - truth)
        baseline[name] = {"mae": float(loss.mean()), "rf_gain": mean_interval(loss - errors),
                          "direction": direction_summary(estimate, truth)}
    return {
        "pairs": len(rows),
        "mae": mean_interval(errors),
        "direction": direction_summary(pred, truth),
        "unfitted_scale": float(pred @ truth / (truth @ truth)) if truth @ truth > 0 else None,
        "comparisons": baseline,
    }


def score_pairs(rows):
    angle = score_change(
        rows, "delta_azimuth_deg", "delta_rf_azimuth_deg",
        {"wrong_sign": "delta_rf_azimuth_wrong_sign_deg", "folded": "delta_rf_azimuth_folded_deg",
         "range_only": "range_only_azimuth_deg", "index_only": "index_only_azimuth_deg",
         "time_only": "time_only_azimuth_deg",
         "median_rf": "delta_rf_azimuth_median_deg"}, rank_control=True)
    ranging = score_change(
        rows, "delta_range_m", "delta_rf_range_m",
        {"index_only": "index_only_range_m", "time_only": "time_only_range_m",
         "median_rf": "delta_rf_range_median_m"})
    if len(rows) >= 2:
        gains = np.asarray([row["swapped_azimuth_endpoint_mae_deg"] - row["azimuth_endpoint_mae_deg"]
                            for row in rows])
        angle["gain_over_swapped_optical_endpoints_deg"] = mean_interval(gains)
        assignments = np.arange(1 << len(rows), dtype=np.uint32)
        excess = np.zeros(len(assignments))
        for index, gain in enumerate(gains):
            excess += ((assignments & (1 << index)) != 0) * gain
        angle["endpoint_swap_enumeration"] = {
            "assignments": len(assignments),
            "p_at_least_as_good_as_published_association": float((excess <= 1e-10).mean()),
        }
    return {"bearing": angle, "slant": ranging}


def absolute(rows):
    results = {}
    for tag, readout, truth, limit in (
            ("slant_m", "rf_range_m", "range_m", .60),
            ("bearing_deg", "rf_azimuth_deg", "azimuth_deg", 20.),
            ("bearing_wrong_sign_deg", "rf_azimuth_wrong_sign_deg", "azimuth_deg", 20.),
            ("slant_median_m", "rf_range_median_m", "range_m", .60),
            ("bearing_median_deg", "rf_azimuth_median_deg", "azimuth_deg", 20.)):
        errors = np.asarray([row[readout] - row[truth] for row in rows])
        results[tag] = {"mae": mean_interval(abs(errors)), "signed_bias": float(errors.mean()),
                        "fraction_within_nominal_resolution": float((abs(errors) <= limit).mean()),
                        "threshold": limit}
    return results


def assess(positions, reference):
    all_pairs, pair_scores, sensitivity = [], {}, {}
    for name in ("primary", "range_control", "elevation_sensitivity", "date_sensitivity"):
        rows = pair_records(positions, reference[name]["pairs"], name)
        all_pairs.extend(rows)
        pair_scores[name] = score_pairs(rows)
        sensitivity[name] = score_pairs([row for row in rows if not COUNT_ANOMALIES.intersection(
            (row["first_position"], row["second_position"]))])
    bearing = pair_scores["primary"]["bearing"]
    ranging = pair_scores["range_control"]["slant"]
    result = {"positions": len(positions), "paired": pair_scores, "exclude_count_anomalies": sensitivity,
              "absolute": absolute(list(positions.values()))}
    order_passed = bearing["pairs"] >= 10 and all((
        bearing["direction"]["balanced"] is not None and bearing["direction"]["balanced"] >= .85,
        min(bearing["direction"][key]["pairs"] for key in ("positive", "negative")) >= 3,
        bearing["comparisons"]["zero"]["rf_gain"]["ci95"][0] > 0.,
        bearing["comparisons"]["range_only"]["rf_gain"]["ci95"][0] > 0.,
        bearing["gain_over_swapped_optical_endpoints_deg"]["ci95"][0] > 0.,
        bearing["endpoint_swap_enumeration"]["p_at_least_as_good_as_published_association"] <= .05,
    ))
    quantitative = order_passed and all((
        bearing["mae"]["estimate"] <= 20.,
        .65 <= bearing["unfitted_scale"] <= 1.35,
        bearing["comparisons"]["rf_order_with_loo_constant_scale"]["rf_gain"]["estimate"] >= 2.,
        bearing["comparisons"]["rf_order_with_loo_constant_scale"]["rf_gain"]["ci95"][0] > 0.,
    ))
    range_passed = ranging["pairs"] >= 10 and all((
        ranging["mae"]["estimate"] <= .60,
        ranging["direction"]["pooled"] >= .85,
        ranging["comparisons"]["zero"]["rf_gain"]["ci95"][0] > 0.,
    ))
    result["bearing_order_passed"] = bool(order_passed)
    result["bearing_scale_beyond_order_passed"] = bool(quantitative)
    result["complementary_range_control_passed"] = bool(range_passed)
    return result, all_pairs


def write_csv(path, entries):
    rows = list(entries)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    options = parser.parse_args()
    acquisition, reference = checked_inputs()
    positions = read_all(acquisition, reference)
    result, pairs = assess(positions, reference)
    options.output.mkdir(parents=True, exist_ok=True)
    write_csv(options.output / "positions.csv", positions.values())
    write_csv(options.output / "pairs.csv", pairs)
    (options.output / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(
        {key: result[key] for key in ("bearing_order_passed", "bearing_scale_beyond_order_passed",
                                     "complementary_range_control_passed")} |
        {"primary_bearing": result["paired"]["primary"]["bearing"],
         "range_control": result["paired"]["range_control"]["slant"]},
        indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
