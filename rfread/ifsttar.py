"""Freeze and score zero-invariant GPR depth readouts across three fill regions."""

import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .ifsttar_gpr_inventory import verify as verify_archive
from .ifsttar_moveout import bistatic_path_m, fit_moveout
from .ifsttar_ridges import extract_events


OUTPUT = Path("results/physical_cycles/50")
SOURCES = tuple(Path(f"rfread/ifsttar{suffix}.py") for suffix in ("", "_gpr_inventory", "_moveout", "_ridges"))
DEPTHS = {"limestone": (1.20, 1.70, 2.40), "gneiss14": (.90, 1.50, 2.10), "gneiss0": (1.15, 1.56, 2.20)}
APERTURES = {"wide": (.2, .5, .8, 1.1, 1.4, 1.7), "narrow": (.2, .3, .4, .5, .6, .7)}
VALIDATE_AT = (.9, 1.2, 1.5, 1.8)
SHUFFLE_SEEDS = (500771, 500772, 500773)
SHUFFLES = tuple(f"shuffle_{seed}" for seed in SHUFFLE_SEEDS)
CURVES = ("wide", "narrow", "wide_time_shift", "wide_zero_baseline", *SHUFFLES)
METHODS = (*CURVES, "apex", "reference_template")
MISSING_COST_M = .75
DEPTH_HIT_M = .25


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")


def frozen_inputs(out):
    paths = (*SOURCES, *(out / name for name in (
        "acquisition.json", "selection.md", "reference_protocol.md", "reference_readout.md", "protocol.md",
    )))
    return {path.as_posix(): digest(path) for path in paths}


def verify_freeze(out, allow_create=False):
    current = frozen_inputs(out)
    manifest = out / "freeze.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != current:
            raise ValueError("Frozen inputs differ from the recorded protocol and source files")
    elif allow_create:
        write_json(manifest, current)
    else:
        raise ValueError("Freeze the protocol and estimators before reading raw RF data")


def profile_arrays(archive, metadata):
    raw_member = archive.getinfo(metadata["raw_member"])
    if f"{raw_member.CRC:08x}" != metadata["raw_member_crc32"]:
        raise ValueError("Unexpected raw GPR archive member")
    field = metadata["fields"]
    nx, nt = int(field["LAST TRACE"]), int(field["SAMPLES"])
    if nx != metadata["traces_from_raw_extent"] or 2 * nx * nt != raw_member.file_size:
        raise ValueError("RD3 extent does not match the RAD clock and sample count")
    dx = float(field["DISTANCE INTERVAL"])
    dt = 1e3 / float(field["FREQUENCY"])
    b = float(field["ANTENNA SEPARATION"])
    if (float(field["DISTANCE FLAG"]) != 1 or field["SHORT FLAG"] != "1" or field["POSITIVE DIRECTION"] != "-1"
            or not np.isclose(nx * dx, float(field["STOP POSITION"]), atol=1e-6, rtol=0)
            or not np.isclose(nt * dt, float(field["TIMEWINDOW"]), atol=1e-6, rtol=0)
            or b != metadata["bistatic_baseline_m_from_article"]):
        raise ValueError("Unexpected MALÅ survey coordinates")
    amplitude = np.frombuffer(archive.read(raw_member), dtype="<i2").reshape(nx, nt)
    return np.arange(nx) * dx, np.arange(nt) * dt, amplitude, b


def finite_list(values):
    return [float(value) if np.isfinite(value) else None for value in values]


def event_record(event):
    return {
        "apex_m": float(event.apex_m), "apex_ns": float(event.apex_ns), "detection_score": float(event.detection_score),
        "requested_offsets_m": finite_list(event.requested_offsets_m), "actual_offsets_m": finite_list(event.offsets_m),
        "arrival_ns": finite_list(event.arrival_ns), "relative_strength": finite_list(event.strength),
    }


def load_events(out):
    receipt = json.loads((out / "acquisition.json").read_text(encoding="utf-8"))
    path = Path(receipt["archive_path"])
    if verify_archive(path) != receipt["archive_sha256"]:
        raise ValueError("Local raw archive does not match the pinned IFSTTAR data")
    profiles = []
    with ZipFile(path) as archive:
        for metadata in receipt["profiles"]:
            x, time, amplitude, baseline = profile_arrays(archive, metadata)
            events = extract_events(x, time, amplitude, baseline)
            profiles.append({"host": metadata["host"], "frequency_mhz": metadata["frequency_mhz"],
                             "bistatic_baseline_m": baseline, "trace_count": len(x), "sample_count": len(time),
                             "span_m": float(x[-1]), "events": [event_record(event) for event in events]})
    return profiles


def select_wing(event, radii):
    request = np.array(event["requested_offsets_m"])
    selected = np.isclose(np.abs(request[:, None]), radii).any(axis=1)
    x_raw, t_raw = [np.array(event[key], dtype=float)[selected] for key in ("actual_offsets_m", "arrival_ns")]
    valid = np.isfinite(x_raw) & np.isfinite(t_raw)
    return x_raw[valid], t_raw[valid]


def validation_rms(fit, event, shift=0.):
    x, t = select_wing(event, VALIDATE_AT)
    if len(t) < 6 or not (np.any(x < 0) and np.any(x > 0)):
        return None
    return float(np.sqrt(np.mean((fit.predict(x) - t - shift) ** 2)))


def opposite_wing(event, baseline):
    train_x, train_t = select_wing(event, APERTURES["wide"])
    verify_x, verify_t = select_wing(event, VALIDATE_AT)
    outputs = {}
    for side in (-1, 1):
        a, b = train_x * side > 0., verify_x * side < 0.
        if a.sum() == 6 and b.sum() >= 3:
            fit = fit_moveout(np.r_[0., train_x[a]], np.r_[event["apex_ns"], train_t[a]], baseline)
            outputs["left" if side < 0 else "right"] = {
                "depth_m": fit.depth_m, "velocity_at_bound": fit.velocity_at_bound,
                "depth_at_bound": fit.depth_at_bound, "profile_width_m": fit.profile_width_m,
                "opposite_validation_rms_ns": float(np.sqrt(np.mean((fit.predict(verify_x[b]) - verify_t[b]) ** 2))),
            }
    return outputs


def fit_candidate(event, baseline, method, profile_number, rank):
    widths = APERTURES["narrow" if method == "narrow" else "wide"]
    x, t = select_wing(event, widths)
    if len(t) != 2 * len(widths):
        return {"accepted": False, "reason": "insufficient_aperture", "wing_count": len(t)}
    if method in SHUFFLES:
        seed = SHUFFLE_SEEDS[SHUFFLES.index(method)]
        t = t[np.random.default_rng(np.random.SeedSequence([seed, profile_number, rank])).permutation(len(t))]
    shift = 3. if method == "wide_time_shift" else 0.
    fit = fit_moveout(np.r_[0., x], np.r_[event["apex_ns"], t] + shift,
                      0. if method == "wide_zero_baseline" else baseline)
    if fit.depth_at_bound or fit.velocity_at_bound:
        reason = "parameter_at_bound"
    elif fit.rms_ns > 1.8:
        reason = "high_fit_rms"
    elif fit.profile_width_m > 1.25:
        reason = "weak_depth_identification"
    else:
        reason = "passed"
    return {
        "accepted": reason == "passed", "reason": reason, "wing_count": len(t), "depth_m": fit.depth_m,
        "velocity_m_per_ns": fit.velocity_m_per_ns, "time_zero_ns": fit.t0_ns, "rms_ns": fit.rms_ns,
        "profile_width_m": fit.profile_width_m, "depth_at_bound": fit.depth_at_bound,
        "velocity_at_bound": fit.velocity_at_bound, "validation_rms_ns": validation_rms(fit, event, shift),
    }


def apex_training_fit(profile):
    independent_peaks = []
    for event in profile["events"]:
        arrival = event["apex_ns"]
        if all(abs(arrival - earlier) >= 3. for earlier in independent_peaks):
            independent_peaks.append(arrival)
        if len(independent_peaks) == 3:
            break
    if len(independent_peaks) != 3:
        return None
    depth = np.array(DEPTHS[profile["host"]])
    t = np.sort(independent_peaks)
    d = bistatic_path_m(np.zeros_like(depth), depth, profile["bistatic_baseline_m"])
    centered = d - d.mean()
    slope = float(np.clip(np.dot(centered, t - t.mean()) / np.dot(centered, centered), 1. / .20, 1. / .045))
    return {"host": profile["host"], "velocity_m_per_ns": 1. / slope, "time_zero_ns": float(t.mean() - slope * d.mean()),
            "calibration_times_ns": t.tolist()}


def apex_readout(event, profile, calibration):
    if not calibration:
        return {"accepted": False, "reason": "no_source_calibration"}
    speed = np.median([row["velocity_m_per_ns"] for row in calibration])
    zero = np.median([row["time_zero_ns"] for row in calibration])
    baseline = profile["bistatic_baseline_m"]
    half = speed * (event["apex_ns"] - zero) / 2
    if half <= baseline / 2:
        return {"accepted": False, "reason": "invalid_apex_distance"}
    depth = float(np.sqrt(half ** 2 - (baseline / 2) ** 2))
    if not .35 <= depth <= 3.40:
        return {"accepted": False, "reason": "depth_outside_window", "depth_m": depth}
    x, t = select_wing(event, VALIDATE_AT)
    error = None
    if len(t) >= 6 and np.any(x < 0) and np.any(x > 0):
        predicted = zero + bistatic_path_m(x, depth, baseline) / speed
        error = float(np.sqrt(np.mean((predicted - t) ** 2)))
    return {"accepted": True, "reason": "passed", "depth_m": depth, "validation_rms_ns": error}


def choose_groups(estimates):
    chosen = []
    for rank, value in enumerate(estimates, start=1):
        if value["accepted"] and all(abs(prior["depth_m"] - value["depth_m"]) >= .25 - 1e-12 for prior in chosen):
            chosen.append({"depth_m": value["depth_m"], "candidate_rank": rank,
                           "validation_rms_ns": value["validation_rms_ns"]})
        if len(chosen) == 3:
            break
    return chosen


def assign(chosen, truth):
    depths = [entry["depth_m"] for entry in chosen] + [None] * (3 - len(chosen))
    best = None
    for ii in permutations(range(3)):
        differences = [None if depths[j] is None else abs(depths[j] - true) for true, j in zip(truth, ii)]
        hits = sum(value is not None and value <= DEPTH_HIT_M + 1e-12 for value in differences)
        capped = sum(MISSING_COST_M if value is None else min(MISSING_COST_M, value) for value in differences)
        key = (capped, -hits, ii)
        if best is None or key < best[0]:
            best = key, differences
    (error, minus_hits, indices), differences = best
    return {
        "group_hits": -minus_hits, "penalty_mae_m": error / len(truth), "proposed_groups": chosen,
        "assigned_depth_m": [depths[j] for j in indices], "absolute_error_m": differences,
        "validation_rms_ns": [entry["validation_rms_ns"] for entry in chosen if entry["validation_rms_ns"] is not None],
    }


def median_or_none(values):
    return float(np.median(values)) if len(values) else None


def evaluate_profiles(profiles):
    for index, profile in enumerate(profiles):
        host, freq = profile["host"], profile["frequency_mhz"]
        others = [item for item in profiles if item["frequency_mhz"] == freq and item["host"] != host]
        calibration = [fit for item in others if (fit := apex_training_fit(item))]
        estimates = {}
        for method in CURVES:
            estimates[method] = [fit_candidate(event, profile["bistatic_baseline_m"], method, index, j)
                                 for j, event in enumerate(profile["events"])]
        estimates["apex"] = [apex_readout(event, profile, calibration) for event in profile["events"]]
        template = [{"depth_m": float(value), "candidate_rank": None, "validation_rms_ns": None}
                    for value in np.median([DEPTHS[item["host"]] for item in others], axis=0)]
        profile["apex_calibration_source_hosts"] = calibration
        profile["candidate_fits"] = estimates
        profile["one_wing_diagnostic"] = [opposite_wing(event, profile["bistatic_baseline_m"]) for event in profile["events"]]
        profile["reference_depths_m"] = DEPTHS[host]
        profile["scores"] = {method: assign(choose_groups(fits), DEPTHS[host]) for method, fits in estimates.items()}
        profile["scores"]["reference_template"] = assign(template, DEPTHS[host])
    return profiles


def summarize_frequency(profiles):
    methods = {}
    for method in METHODS:
        scores = [profile["scores"][method] for profile in profiles]
        residuals = [value for row in scores for value in row["validation_rms_ns"]]
        methods[method] = {
            "group_hits": sum(row["group_hits"] for row in scores), "reference_groups": 3 * len(profiles),
            "penalty_mae_m": float(np.mean([row["penalty_mae_m"] for row in scores])),
            "proposed_groups": sum(len(row["proposed_groups"]) for row in scores),
            "validation_count": len(residuals), "validation_rms_median_ns": median_or_none(residuals),
        }
    shift_checked, max_delta = 0, 0.
    common = []
    for profile in profiles:
        all_fits = profile["candidate_fits"]
        for wide, narrow, shifted in zip(all_fits["wide"], all_fits["narrow"], all_fits["wide_time_shift"]):
            if wide["accepted"] != shifted["accepted"]:
                raise ValueError("A constant instrument time shift changed an eligibility decision")
            if wide["accepted"]:
                delta = max(abs(wide["depth_m"] - shifted["depth_m"]),
                            abs(wide["velocity_m_per_ns"] - shifted["velocity_m_per_ns"]),
                            abs(wide["time_zero_ns"] + 3. - shifted["time_zero_ns"]))
                max_delta = max(max_delta, delta)
                shift_checked += 1
            if (wide["accepted"] and narrow["accepted"] and wide["validation_rms_ns"] is not None
                    and narrow["validation_rms_ns"] is not None):
                common.append(narrow["validation_rms_ns"] - wide["validation_rms_ns"])
    if max_delta > 2e-7:
        raise ValueError("The adopted method was not invariant to a constant time origin")
    return {
        "methods": methods, "within_rf_candidate_wide_wing_improvement_ns": {"n": len(common), "median": median_or_none(common)},
        "constant_3ns_origin_check": {"accepted_fits": shift_checked, "maximum_difference": max_delta},
        "shuffle_mean_penalty_mae_m": float(np.mean([methods[method]["penalty_mae_m"] for method in SHUFFLES])),
    }


def main_checks(primary):
    methods = primary["methods"]
    w = methods["wide"]
    mae = w["penalty_mae_m"]
    return {
        "recovers_six_of_nine_groups": w["group_hits"] >= 6,
        "penalty_mae_no_more_than_point_four_m": mae <= .40,
        "beats_narrow_by_twenty_percent": mae <= .8 * methods["narrow"]["penalty_mae_m"],
        "beats_apex_by_twenty_percent": mae <= .8 * methods["apex"]["penalty_mae_m"],
        "beats_reference_template": mae < methods["reference_template"]["penalty_mae_m"],
        "beats_shuffled_coordinates": mae < primary["shuffle_mean_penalty_mae_m"],
        "three_wing_predictions_within_two_ns": w["validation_count"] >= 3 and w["validation_rms_median_ns"] <= 2.,
    }


def run(out):
    verify_freeze(out)
    profiles = evaluate_profiles(load_events(out))
    frequencies = {str(f): summarize_frequency([profile for profile in profiles if profile["frequency_mhz"] == f])
                   for f in (500, 800)}
    checks = main_checks(frequencies["500"])
    write_json(out / "trials.json", profiles)
    write_json(out / "results.json", {"confirmed": all(checks.values()), "checks": checks, "frequencies": frequencies})
    print(json.dumps({"confirmed": all(checks.values()), "checks": checks}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("freeze", "score"), default="score")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.stage == "freeze":
        verify_freeze(args.out, allow_create=True)
    else:
        run(args.out)


if __name__ == "__main__":
    main()
