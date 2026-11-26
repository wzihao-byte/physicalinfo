"""Read range changes from frozen EdgeRadar pre-CFAR frequency spectra."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "43"
ORIGIN_HZ = 125_000.
SLOPE = 1e9 / 450e-6
METERS_PER_HZ = 3e8 / (2 * SLOPE)
SEARCH_M = (.20, 2.00)
NFFT = 256
SAMPLE_RATE_HZ = 522_000.
N_DRAW = 10_000
BOOT_SEED = 43101
SHUFFLE_SEED = 43113


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checked_inputs():
    for name, ext in (("protocol", "md"), ("freeze", "json")):
        expected = (OUT / f"{name}.sha256").read_text(encoding="ascii").strip()
        if digest(OUT / f"{name}.{ext}") != expected:
            raise ValueError(f"Changed frozen {name}.")
    freeze = json.loads((OUT / "freeze.json").read_text(encoding="utf-8"))
    for name, expected in freeze["workspace"].items():
        if digest(OUT.parents[2] / name) != expected:
            raise ValueError(f"Changed frozen file {name}.")
    acquisition = json.loads((OUT / "acquisition.json").read_text(encoding="utf-8"))
    for member in acquisition["members"].values():
        if digest(member["path"]) != member["sha256"]:
            raise ValueError("Cached RF no longer matches its publication digest.")
    return acquisition, json.loads((OUT / "reference_screen.json").read_text(encoding="utf-8"))


def spectrum(path):
    """Read only time, frequency and dBFS; the publisher range column is never parsed."""
    data = np.loadtxt(path, usecols=(0, 1, 2), delimiter=",", skiprows=1, ndmin=2)
    if not np.isfinite(data).all() or len(data) == 0:
        raise ValueError("Nonfinite or missing input spectrum.")
    time = data[:, 0]
    _, starts, sizes = np.unique(time, return_index=True, return_counts=True)
    if len(starts) < 8 or np.any(sizes != sizes[0]) or np.any(np.diff(time) < 0):
        raise ValueError("FFT rows no longer form complete chronological groups.")
    rows = data.reshape(len(starts), sizes[0], 3)
    grid = rows[0, :, 1]
    if len(grid) < 6 or not (np.diff(grid) > 0).all() or not np.array_equal(
            rows[:, :, 1], np.broadcast_to(grid, rows[:, :, 1].shape)):
        raise ValueError("Frequency grid is incomplete or inconsistent across timestamps.")
    pooled = np.median(10. ** (rows[:, :, 2] / 10.), axis=0)
    if np.any(~np.isfinite(pooled)) or np.min(pooled) <= 0:
        raise ValueError("Invalid median spectral power.")
    return grid, pooled, int(len(rows))


def peak(grid, weights, use, positive):
    """Pick the largest allowed bin and refine from adjacent bins, without reference range."""
    candidates = np.flatnonzero(use)
    k = candidates[np.argmax(weights[candidates])]
    height = float(weights[k])
    if positive and height <= 0:
        return None, None, height
    f = grid[k]
    if 0 < k < len(grid) - 1 and use[k - 1] and use[k + 1]:
        left, center, right = weights[k - 1:k + 2]
        curvature = left - 2 * center + right
        if curvature < 0:
            displacement = .5 * (left - right) / curvature
            f += np.clip(displacement, -.5, .5) * (grid[k + 1] - grid[k])
    return float(f), float(grid[k]), height


def spectra(acquisition):
    # No metadata containing physical ranges is used in the per-clip readout.
    grid = None
    power, counts = {}, {}
    for slot, member in sorted(acquisition["members"].items()):
        freq, power[slot], counts[slot] = spectrum(member["path"])
        if grid is None:
            grid = freq
        if not np.array_equal(freq, grid):
            raise ValueError("The retained clips do not have a common frequency grid.")
    spacing = float(np.median(np.diff(grid)))
    if not np.allclose(np.diff(grid), spacing, atol=1e-5, rtol=0):
        raise ValueError("The frequency grid is nonuniform.")
    ranges = (grid - ORIGIN_HZ) * METERS_PER_HZ
    use = (ranges >= SEARCH_M[0]) & (ranges <= SEARCH_M[1])
    if use.sum() < 8 or ranges[use].min() > .38 or ranges[use].max() < 1.74:
        raise ValueError("The fixed common search cannot cover the physical range span.")
    exact = abs(spacing - SAMPLE_RATE_HZ / (NFFT - 1)) <= 5.
    return grid, power, counts, use, spacing, exact


def readout(acquisition, grid, power, counts, use, exact):
    references = acquisition["references"]
    empty_slots = [slot for slot, row in sorted(references.items()) if row["is_empty"]]
    if len(empty_slots) != 7 or len({references[key]["session_id"] for key in empty_slots}) != 1:
        raise ValueError("Expected seven fixed clips from the one empty recording.")
    empty_day = references[empty_slots[0]]["day"]
    empty_power = np.stack([power[slot] for slot in empty_slots])
    template = np.median(empty_power, axis=0)
    recorded = {}
    for slot in power:
        ref = references[slot]
        f, bin_f, height = peak(grid, np.log(power[slot]), use, positive=False)
        to_distance = lambda frequency: None if frequency is None else (frequency - ORIGIN_HZ) * METERS_PER_HZ
        alt = (f + SAMPLE_RATE_HZ / 2) * (NFFT - 1) / NFFT - SAMPLE_RATE_HZ / 2
        difference_m, difference_height = None, None
        if ref["day"] == empty_day:
            background = template
            if ref["is_empty"]:
                others = [j for j, other in enumerate(empty_slots) if other != slot]
                background = np.median(empty_power[others], axis=0)
            peak_f, _, difference_height = peak(grid, power[slot] - background, use, positive=True)
            difference_m = to_distance(peak_f)
        recorded[slot] = {
            "clip_id": slot, "day": ref["day"], "session": ref["session_id"],
            "time": ref["publication_session_timestamp"], "range_band": ref["range_band"],
            "target_range_m": ref["target_range_m"], "empty": ref["is_empty"],
            "clip_index": ref["clip_index"], "fft_rows": counts[slot],
            "raw_frequency_hz": f, "raw_bin_frequency_hz": bin_f, "raw_range_m": to_distance(f),
            "raw_bin_range_m": to_distance(bin_f), "raw_exact_grid_m": to_distance(alt) if exact else None,
            "raw_peak_dbfs": float(height * 10 / np.log(10)),
            "subtracted_range_m": difference_m, "max_signed_linear_excess": difference_height,
        }
    return recorded


def intervals(values, strata):
    rng = np.random.default_rng(BOOT_SEED)
    draws = []
    for label in sorted(set(strata)):
        group = values[np.asarray([x == label for x in strata])]
        draws.append(rng.choice(group, size=(N_DRAW, len(group)), replace=True))
    if not draws:
        return {"estimate": None, "ci95": None}
    limits = np.quantile(np.concatenate(draws, axis=1).mean(axis=1), [.025, .975])
    return {"estimate": float(values.mean()), "ci95": limits.tolist()}


def direction_score(estimate, truth):
    product = estimate * truth
    return (product > 1e-12) + .5 * (abs(product) <= 1e-12)


def ordering_summary(delta, truth):
    metric = direction_score(delta, truth)
    directions = {}
    for keep, label in ((truth > 0, "increasing"), (truth < 0, "decreasing")):
        directions[label] = {"pairs": int(keep.sum()),
                             "accuracy": float(metric[keep].mean()) if keep.any() else None}
    positive, negative = (value["accuracy"] for value in directions.values())
    balanced = (positive + negative) / 2 if positive is not None and negative is not None else None
    return {"macro": balanced, "accuracy": float(metric.mean()) if len(metric) else None, **directions}


def shuffle_test(records, ids, left, right, truth, metric_key, within_band):
    estimate = np.asarray([records[key][metric_key] for key in ids], dtype=float)
    groups = defaultdict(list)
    for i, key in enumerate(ids):
        item = records[key]
        group = (item["day"], item["range_band"]) if within_band else (item["day"],)
        groups[group].append(i)
    rng = np.random.default_rng(SHUFFLE_SEED)
    shuffled = np.broadcast_to(estimate, (N_DRAW, len(estimate))).copy()
    for index in groups.values():
        # Permute spectra among same-day (or same-day-band) recording slots;
        # independent physical references and the frozen matching do not move.
        permutation = np.argsort(rng.random((N_DRAW, len(index))), axis=1)
        shuffled[:, index] = estimate[np.asarray(index)[permutation]]
    draws = abs(shuffled[:, right] - shuffled[:, left] - truth).mean(axis=1)
    observed = abs(estimate[right] - estimate[left] - truth).mean()
    return {"mean_mae_m": float(draws.mean()),
            "mae_quantiles_025_975_m": np.quantile(draws, [.025, .975]).tolist(),
            "p_at_least_as_good": float((1 + (draws <= observed + 1e-12).sum()) / (1 + N_DRAW))}


def timestamp_seconds(label):
    raw = label.split("-")[1]
    return int(raw[:2]) * 3600 + int(raw[2:4]) * 60 + int(raw[4:])


def time_proxy(records, earlier, later, within_band):
    a, b = records[earlier], records[later]
    rows = [row for slot, row in records.items()
            if not row["empty"] and row["day"] == a["day"] and slot not in (earlier, later)
            and (not within_band or row["range_band"] == a["range_band"])]
    samples = sorted((timestamp_seconds(row["time"]), row["target_range_m"]) for row in rows)
    if not samples:
        return 0.
    time, distances = zip(*samples)
    a_hat, b_hat = np.interp([timestamp_seconds(a["time"]), timestamp_seconds(b["time"])], time, distances)
    return float(b_hat - a_hat)


def pair_rows(records, pair_specs, within_band):
    rows = []
    for pair in pair_specs:
        left, right = pair["earlier_clip_id"], pair["later_clip_id"]
        first, last = records[left], records[right]
        row = {
            "earlier_clip_id": left, "later_clip_id": right, "day": first["day"],
            "earlier_band": first["range_band"], "later_band": last["range_band"],
            "earlier_true_m": first["target_range_m"], "later_true_m": last["target_range_m"],
            "time_gap_s": pair["time_gap_s"], "true_delta_m": pair["delta_m"],
            "time_only_interpolation_m": time_proxy(records, left, right, within_band),
        }
        for field in ("raw_range_m", "raw_bin_range_m", "raw_exact_grid_m", "subtracted_range_m"):
            before, after = first[field], last[field]
            row[field] = after - before if before is not None and after is not None else None
        rows.append(row)
    return rows


def score_panel(records, rows, key, within_band=False, with_shuffle=True):
    scored = [row for row in rows if row[key] is not None]
    if not scored:
        return {"matched_pairs": len(rows), "scored_pairs": 0}
    estimation = np.asarray([row[key] for row in scored])
    truth = np.asarray([row["true_delta_m"] for row in scored])
    temporal = np.asarray([row["time_only_interpolation_m"] for row in scored])
    strata = [(row["day"], bool(row["true_delta_m"] > 0)) for row in scored]
    # Error quantifies amplitude; the chronological controls cannot make a
    # directional claim rely on the number of upward transitions alone.
    residual = abs(estimation - truth)
    masked_gain = abs(truth) - residual
    setting_gains = defaultdict(list)
    for row, gain in zip(scored, masked_gain):
        setting_gains[(row["day"], *sorted((row["earlier_true_m"], row["later_true_m"])))].append(gain)
    setting_average = np.array([np.mean(group) for group in setting_gains.values()])
    output = {
        "matched_pairs": len(rows), "scored_pairs": len(scored),
        "delta_mae_m": intervals(residual, strata),
        "gain_over_rf_mask_m": intervals(masked_gain, strata),
        "equal_distance_setting_pair_gain_m": intervals(setting_average, ["all"] * len(setting_average)),
        "distinct_distance_setting_pairs": len(setting_gains),
        "zero_rf_mae_m": float(abs(truth).mean()),
        "unfitted_scale_from_paired_deltas": float(truth @ estimation / (truth @ truth)),
        "direction": ordering_summary(estimation, truth),
        "ordered_time_only_direction": ordering_summary(np.ones_like(truth), truth),
        "neighboring_time_baseline_delta_mae_m": float(abs(temporal - truth).mean()),
        "neighboring_time_baseline_direction": ordering_summary(temporal, truth),
    }
    if with_shuffle and len(scored) == len(rows):
        ids = sorted(slot for slot, row in records.items() if not row["empty"] and row[key] is not None)
        index = {slot: i for i, slot in enumerate(ids)}
        left = [index[row["earlier_clip_id"]] for row in scored]
        right = [index[row["later_clip_id"]] for row in scored]
        output["reference_shuffle"] = shuffle_test(records, ids, left, right, truth, key, within_band)
    return output


def absolute(records, key, empty=False):
    groups = defaultdict(list)
    for row in records.values():
        if row["empty"] != empty:
            continue
        for label in ("all", row["day"], row["range_band"]):
            groups[label].append(row)
    result = {}
    for label, rows in sorted(groups.items()):
        scored = [row for row in rows if row[key] is not None]
        item = {"total": len(rows), "scored": len(scored)}
        if scored and not empty:
            distance = np.asarray([row[key] for row in scored])
            errors = distance - np.asarray([row["target_range_m"] for row in scored])
            item.update(mae_m=float(abs(errors).mean()), bias_m=float(errors.mean()),
                        within_0_17_m=float((abs(errors) <= .17).mean()))
        elif scored:
            item["emitted_ranges_m"] = [row[key] for row in scored]
        result[label] = item
    return result


def repeatability(records):
    grouped = defaultdict(list)
    for row in records.values():
        if not row["empty"]:
            grouped[(row["day"], row["target_range_m"])].append(row["raw_range_m"])
    return [{"day": day, "target_range_m": target, "sessions": len(values),
             "raw_range_span_m": float(np.ptp(values)),
             "median_raw_range_m": float(np.median(values))}
            for (day, target), values in sorted(grouped.items()) if len(values) > 1]


def export_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def assess(recorded, screened):
    panels, details = {}, []
    for name in ("primary", "diagnostic", "within_band"):
        design = screened[name]
        rows = pair_rows(recorded, design["pairs"], within_band=name == "within_band")
        panels[name] = {}
        for field in ("raw_range_m", "raw_bin_range_m", "raw_exact_grid_m", "subtracted_range_m"):
            panels[name][field] = score_panel(
                recorded, rows, field, within_band=name == "within_band", with_shuffle=field == "raw_range_m")
        day = "0318"
        empty_day_rows = [row for row in rows if row["day"] == day]
        panels[name]["raw_range_m_same_day_as_empty"] = score_panel(recorded, empty_day_rows, "raw_range_m",
                                                                   with_shuffle=False)
        for date in sorted(set(row["day"] for row in rows)):
            dates = [row for row in rows if row["day"] == date]
            panels[name][date] = score_panel(recorded, dates, "raw_range_m", with_shuffle=False)
        details.extend({"panel": name, **row} for row in rows)
    result = {
        "relative_distance": panels,
        "absolute_raw": absolute(recorded, "raw_range_m"),
        "absolute_exact_fft_grid_diagnostic": absolute(recorded, "raw_exact_grid_m"),
        "absolute_empty_subtraction_day_only": absolute(recorded, "subtracted_range_m"),
        "empty_raw_emissions": absolute(recorded, "raw_range_m", empty=True)["all"],
        "empty_leave_one_out_emissions": absolute(recorded, "subtracted_range_m", empty=True)["all"],
        "same_day_same_reading_repeats": repeatability(recorded),
    }
    primary = panels["primary"]["raw_range_m"]
    fine = panels["within_band"]["raw_range_m"]
    overall = result["absolute_raw"]["all"]
    if primary["scored_pairs"] >= 20:
        primary_direction = primary["direction"]
        primary_scale = primary["unfitted_scale_from_paired_deltas"]
        result["same_day_coarse_range_change_passed"] = bool(all((
            all(panels["primary"].get(day, {}).get("scored_pairs", 0) >= 6 for day in ("0317", "0318")),
            primary["delta_mae_m"]["estimate"] <= .17,
            primary["gain_over_rf_mask_m"]["ci95"][0] > 0.,
            all(primary_direction[group]["pairs"] >= 6 for group in ("increasing", "decreasing")),
            primary_direction["macro"] is not None and primary_direction["macro"] >= .80,
            .80 <= primary_scale <= 1.20,
            primary["reference_shuffle"]["p_at_least_as_good"] <= .05,
        )))
    else:
        result["same_day_coarse_range_change_passed"] = False
    result["within_band_order_control_passed"] = bool(
        fine["scored_pairs"] >= 12
        and len({row["earlier_band"] for row in details if row["panel"] == "within_band"}) >= 4
        and all(fine["direction"][group]["pairs"] >= 6 for group in ("increasing", "decreasing"))
        and fine["direction"]["macro"] >= .70
        and fine["reference_shuffle"]["p_at_least_as_good"] <= .05
        and fine["gain_over_rf_mask_m"]["ci95"][0] > 0.
    )
    result["absolute_author_axis_passed"] = bool(
        overall["scored"] == 60 and overall["mae_m"] <= .17 and overall["within_0_17_m"] >= .75
    )
    return result, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    options = parser.parse_args()
    acquisition, screened = checked_inputs()
    grid, power, counts, use, spacing, exact = spectra(acquisition)
    recorded = readout(acquisition, grid, power, counts, use, exact)
    result, pairs = assess(recorded, screened)
    result["processing"] = {
        "author_origin_hz": ORIGIN_HZ, "fixed_chirp_slope_hz_per_s": SLOPE,
        "author_m_per_hz": METERS_PER_HZ, "search_m": list(SEARCH_M),
        "input_frequency_total_bins": len(grid), "input_frequency_min_max_hz": [float(grid[0]), float(grid[-1])],
        "actual_frequency_label_gap_hz": spacing, "exact_fft_grid_compatible": bool(exact),
        "in_search_bins": int(use.sum()), "min_max_rows_per_clip": [min(counts.values()), max(counts.values())],
        "paired_bootstrap_seed": BOOT_SEED, "permutation_seed": SHUFFLE_SEED, "draws": N_DRAW,
    }
    options.output.mkdir(parents=True, exist_ok=True)
    export_csv(options.output / "sessions.csv", list(recorded.values()))
    export_csv(options.output / "pairs.csv", pairs)
    write_json(options.output / "results.json", result)
    concise = {key: value for key, value in result.items() if key.endswith("_passed")}
    print(json.dumps({**concise, "primary": result["relative_distance"]["primary"]["raw_range_m"],
                      "within_band": result["relative_distance"]["within_band"]["raw_range_m"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
