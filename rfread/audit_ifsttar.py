"""Audit IFSTTAR coordinates and report metrics independently of the RF scorer."""

import argparse
from decimal import Decimal
from hashlib import md5, sha256
from itertools import combinations, permutations
import json
from pathlib import Path
from statistics import median
from struct import Struct
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "physical_cycles" / "50"
ARCHIVE_BYTES = 200_679_334
ARCHIVE_MD5 = "5992698cdbb99464cd58b81b4715bb56"
# Dérobert and Pajewski (2018), Figures 9, 11 and 13a. The survey is of pipe tops.
# https://www.mdpi.com/2072-4292/10/4/530
SITE = {"limestone": (2, (1.20, 1.70, 2.40)), "gneiss14": (2, (.90, 1.50, 2.10)),
        "gneiss0": (1, (1.15, 1.56, 2.20))}
RAD_SPEC = {500: (499, .18), 800: (721, .14)}
WIDE = (.2, .5, .8, 1.1, 1.4, 1.7)
NARROW = (.2, .3, .4, .5, .6, .7)
HELD_WINGS = (.9, 1.2, 1.5, 1.8)
SEEDS = (500771, 500772, 500773)
SHUFFLES = tuple(f"shuffle_{seed}" for seed in SEEDS)
CURVES = ("wide", "narrow", "wide_time_shift", "wide_zero_baseline", *SHUFFLES)
METHODS = (*CURVES, "apex", "reference_template")
GRID = np.linspace(.35, 3.40, 306)
SLOWNESS_LIMITS = (5., 1. / .045)
TOLERANCE = 1e-9
GROUP_BOUNDARY_M = 1e-12


def expect(condition, context):
    if not condition:
        raise ValueError(context)


def compare(actual, reported, name):
    if isinstance(actual, dict):
        expect(isinstance(reported, dict) and actual.keys() == reported.keys(), f"{name}: field mismatch")
        for key, value in actual.items():
            compare(value, reported[key], f"{name}.{key}")
    elif isinstance(actual, (list, tuple)):
        expect(isinstance(reported, list) and len(actual) == len(reported), f"{name}: length mismatch")
        for index, (value, other) in enumerate(zip(actual, reported)):
            compare(value, other, f"{name}[{index}]")
    elif isinstance(actual, (float, np.floating)):
        expect(isinstance(reported, (int, float)) and abs(actual - reported) <= TOLERANCE,
               f"{name}: independently computed {actual}, reported {reported}")
    else:
        expect(actual == reported, f"{name}: independently computed {actual}, reported {reported}")


def read_json(path):
    return json.loads(path.read_bytes())


def verify_inputs(out):
    freeze = read_json(out / "freeze.json")
    paths = [ROOT / "rfread" / filename for filename in
             ("ifsttar.py", "ifsttar_gpr_inventory.py", "ifsttar_moveout.py", "ifsttar_ridges.py")]
    paths += [out / filename for filename in
              ("acquisition.json", "selection.md", "reference_protocol.md", "reference_readout.md", "protocol.md")]
    hashes = {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest() for path in paths}
    compare(hashes, freeze, "freeze")
    return sha256((out / "freeze.json").read_bytes()).hexdigest()


def archive_hashes(path):
    digest_md5, digest_sha = md5(usedforsecurity=False), sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest_md5.update(chunk)
            digest_sha.update(chunk)
    return digest_md5.hexdigest(), digest_sha.hexdigest()


def inspect_samples(payload, traces, samples):
    little, big = Struct(f"<{samples}h"), Struct(f">{samples}h")
    view = np.ndarray((traces, samples), buffer=payload, dtype="<i2")
    expect(little.size == 2 * samples and len(payload) == traces * little.size,
           "Data length is inconsistent with signed 16-bit samples")
    pairs = ((0, 1), (traces // 2, traces // 2 + 1), (traces - 2, traces - 1))
    checks = []
    for first, second in pairs:
        little_rows = [little.unpack_from(payload, row * little.size) for row in (first, second)]
        big_rows = [big.unpack_from(payload, row * big.size) for row in (first, second)]
        expect(np.array_equal(view[[first, second]], little_rows), "RD3 trace-major indexing changed")
        series = np.array(little_rows, dtype=np.int16)
        checks.append({"zero_based_trace_pair": [first, second],
                       "little_endian_int16_min": int(series.min()), "little_endian_int16_max": int(series.max()),
                       "adjacent_waveform_correlation_little": float(np.corrcoef(little_rows)[0, 1]),
                       "adjacent_waveform_correlation_big": float(np.corrcoef(big_rows)[0, 1])})
    return {"shape_trace_sample": [traces, samples], "layout": "trace-major signed 16-bit little endian",
            "crc_verified_on_extraction": True, "spot_checks": checks}


def archive_inventory(out):
    receipt = read_json(out / "acquisition.json")
    path = ROOT / receipt["archive_path"]
    expect(path.stat().st_size == receipt["archive_bytes"] == ARCHIVE_BYTES, "Official release size changed")
    digest_md5, digest_sha = archive_hashes(path)
    expect(digest_md5 == receipt["archive_md5"] == ARCHIVE_MD5
           and digest_sha == receipt["archive_sha256"], "Official release digest changed")
    inventory, sample_checks = {}, {}
    with ZipFile(path) as archive:
        for row in receipt["profiles"]:
            host, frequency = row["host"], row["frequency_mhz"]
            where = f"{host}/{frequency}"
            expect((host, frequency) not in inventory and row["line"] == SITE[host][0] and row["reversed"],
                   f"{where}: unexpected host, line or direction")
            head = archive.read(row["header_member"])
            expect(sha256(head).hexdigest() == row["header_sha256"], f"{where}: changed header")
            fields = dict(line.split(":", 1) for line in head.decode("ascii").splitlines() if ":" in line)
            fields = {key.strip(): value.strip() for key, value in fields.items()}
            compare(fields, row["fields"], f"{where}.RAD")
            nt, nx = int(fields["SAMPLES"]), int(fields["LAST TRACE"])
            baseline = float(fields["ANTENNA SEPARATION"])
            expect((nt, baseline) == RAD_SPEC[frequency]
                   and baseline == row["bistatic_baseline_m_from_article"], f"{where}: antenna parameters")
            raw = archive.getinfo(row["raw_member"])
            expect(raw.filename.lower().endswith("_rev.rd3")
                   and Path(raw.filename).with_suffix(".rad").as_posix().lower() == row["header_member"].lower()
                   and raw.file_size == 2 * nt * nx == row["raw_member_bytes"]
                   and f"{raw.CRC:08x}" == row["raw_member_crc32"]
                   and nx == row["traces_from_raw_extent"], f"{where}: RD3 member extent, role or CRC")
            dx = Decimal(fields["DISTANCE INTERVAL"])
            dt = Decimal(fields["TIMEWINDOW"]) / nt
            expect(dx > 0 and dt > 0 and Decimal(fields["START POSITION"]) == 0
                   and Decimal(fields["STOP POSITION"]) == nx * dx
                   and abs(dt * Decimal(fields["FREQUENCY"]) - 1000) < Decimal("0.000001")
                   and tuple(fields[key] for key in (
                       "DISTANCE FLAG", "TIME FLAG", "SHORT FLAG", "POSITIVE DIRECTION",
                       "PREPROCESSING", "ANTENNA ORIENTATION",
                   )) == ("1", "0", "1", "-1", "0", "NOT VALID FIELD"), f"{where}: unexpected axes")
            inventory[host, frequency] = {
                "line": row["line"], "traces": nx, "samples": nt, "bistatic_baseline_m": baseline,
                "step_m": float(dx), "step_ns": float(dt), "span_m": float((nx - 1) * dx),
                "stacks": int(fields["STACKS"]), "raw_crc32": row["raw_member_crc32"],
            }
            sample_checks[where] = inspect_samples(archive.read(raw), nx, nt)
    expect(len(inventory) == 6, "Expected all six profiles")
    return digest_sha, inventory, sample_checks


def path_length(x, depth, baseline):
    half = baseline / 2
    return np.sqrt(depth**2 + (x - half)**2) + np.sqrt(depth**2 + (x + half)**2)


def time_line(paths, time):
    # Regress using every pairwise difference. Constants, including an unknown t0,
    # cancel exactly in these differences before estimating the constrained slope.
    pairs = np.asarray(list(combinations(range(len(time)), 2)))
    change = paths[..., pairs[:, 1]] - paths[..., pairs[:, 0]]
    delta = time[pairs[:, 1]] - time[pairs[:, 0]]
    slope = np.clip((change * delta).sum(axis=-1) / np.square(change).sum(axis=-1), *SLOWNESS_LIMITS)
    intercept = np.mean(time - slope[..., None] * paths, axis=-1)
    return slope, intercept


def audit_event(event, geometry, name):
    requests = np.array(event["requested_offsets_m"], dtype=float)
    actual = np.array(event["actual_offsets_m"], dtype=float)
    time = np.array(event["arrival_ns"], dtype=float)
    strength = np.array(event["relative_strength"], dtype=float)
    expected = np.r_[np.arange(-19, 0), np.arange(1, 20)] / 10.
    expect(np.array_equal(requests, expected) and all(v.shape == requests.shape for v in (actual, time, strength)),
           f"{name}: offset layout changed")
    apex = event["apex_m"]
    step = geometry["step_m"]
    native_index = round(apex / step)
    expect(0 <= native_index < geometry["traces"] and abs(apex - step * native_index) <= TOLERANCE,
           f"{name}: apex is off the native distance axis")
    target = apex + requests
    inside = (0. <= target) & (target <= geometry["span_m"])
    observed = np.isfinite(time)
    expect(np.array_equal(inside, np.isfinite(actual))
           and np.all(abs(actual[inside] - requests[inside]) <= step / 2 + TOLERANCE)
           and np.allclose(actual[inside] / step, np.rint(actual[inside] / step), rtol=0., atol=TOLERANCE)
           and np.array_equal(observed, np.isfinite(strength)) and np.all(inside[observed])
           and np.all(strength[observed] > 0.)
           and np.all((time[observed] >= 0.) & (time[observed] <= 86. + geometry["step_ns"])),
           f"{name}: wing lies outside the native coordinates")
    expect(6. - geometry["step_ns"] <= event["apex_ns"] <= 68. + geometry["step_ns"],
           f"{name}: apex outside start time search")


def wing(event, radii):
    offsets = np.array(event["actual_offsets_m"], dtype=float)
    arrivals = np.array(event["arrival_ns"], dtype=float)
    pick = np.isin(np.abs(event["requested_offsets_m"]), radii) & np.isfinite(offsets) & np.isfinite(arrivals)
    return offsets[pick], arrivals[pick]


def held_residual(event, depth, baseline, slope, intercept, extra=0.):
    x, t = wing(event, HELD_WINGS)
    if len(t) < 6 or min(x) >= 0 or max(x) <= 0:
        return None
    residual = slope * path_length(x, depth, baseline) + intercept - (t + extra)
    return float(np.sqrt(np.mean(residual**2)))


def fit_line(x, time, baseline):
    paths = path_length(x, GRID[:, None], baseline)
    slopes, zeroes = time_line(paths, time)
    rms = np.sqrt(np.mean((slopes[:, None] * paths + zeroes[:, None] - time)**2, axis=1))
    best = int(np.argmin(rms))
    slope = slopes[best]
    supported = GRID[rms - rms[best] <= .25]
    return {"depth_m": GRID[best], "time_zero_ns": zeroes[best], "velocity_m_per_ns": 1. / slope,
            "rms_ns": rms[best], "profile_width_m": supported[-1] - supported[0],
            "depth_at_bound": best in (0, len(GRID) - 1), "velocity_at_bound": slope in SLOWNESS_LIMITS}


def verify_curve(event, baseline, method, profile_id, rank):
    radii = NARROW if method == "narrow" else WIDE
    x, time = wing(event, radii)
    count = len(time)
    if count < 2 * len(radii):
        return {"accepted": False, "reason": "insufficient_aperture", "wing_count": count}
    if method in SHUFFLES:
        rng = np.random.default_rng([int(method.rsplit("_", 1)[-1]), profile_id, rank])
        time = time[rng.permutation(count)]
    if method == "wide_zero_baseline":
        baseline = 0.
    extra = 3. if method == "wide_time_shift" else 0.
    x, time = np.r_[0., x], np.r_[event["apex_ns"], time] + extra
    fit = fit_line(x, time, baseline)
    reason = "passed"
    if fit["depth_at_bound"] or fit["velocity_at_bound"]:
        reason = "parameter_at_bound"
    elif fit["rms_ns"] > 1.8:
        reason = "high_fit_rms"
    elif fit["profile_width_m"] > 1.25 + TOLERANCE:
        reason = "weak_depth_identification"
    residual = held_residual(event, fit["depth_m"], baseline, 1. / fit["velocity_m_per_ns"],
                             fit["time_zero_ns"], extra)
    return {"accepted": reason == "passed", "reason": reason, "wing_count": count, **fit,
            "validation_rms_ns": residual}


def check_opposite_wings(event, baseline):
    train_x, train_time = wing(event, WIDE)
    check_x, check_time = wing(event, HELD_WINGS)
    sides = {}
    for name, direction in (("left", -1), ("right", 1)):
        train = np.flatnonzero(train_x * direction > 0.)
        check = np.flatnonzero(check_x * direction < 0.)
        if len(train) != 6 or len(check) < 3:
            continue
        fit = fit_line(np.r_[0., train_x[train]], np.r_[event["apex_ns"], train_time[train]], baseline)
        predicted = path_length(check_x[check], fit["depth_m"], baseline) / fit["velocity_m_per_ns"]
        err = fit["time_zero_ns"] + predicted - check_time[check]
        sides[name] = {key: fit[key] for key in ("depth_m", "velocity_at_bound", "depth_at_bound", "profile_width_m")}
        sides[name]["opposite_validation_rms_ns"] = float(np.sqrt(np.mean(err**2)))
    return sides


def apex_calibration(profile):
    peaks = []
    for event in profile["events"]:
        arrival = event["apex_ns"]
        if not any(abs(previous - arrival) < 3. for previous in peaks):
            peaks.append(arrival)
        if len(peaks) == 3:
            break
    if len(peaks) != 3:
        return None
    times = sorted(peaks)
    depth = np.array(SITE[profile["host"]][1])
    paths = path_length(0., depth, profile["bistatic_baseline_m"])
    slope, zero = time_line(paths, np.asarray(times))
    return {"host": profile["host"], "velocity_m_per_ns": 1. / slope, "time_zero_ns": zero,
            "calibration_times_ns": times}


def apex_estimate(event, baseline, calibration):
    if not calibration:
        return {"accepted": False, "reason": "no_source_calibration"}
    speed = median(c["velocity_m_per_ns"] for c in calibration)
    zero = median(c["time_zero_ns"] for c in calibration)
    two_way = speed * (event["apex_ns"] - zero)
    if two_way <= baseline:
        return {"accepted": False, "reason": "invalid_apex_distance"}
    depth = np.sqrt((two_way - baseline) * (two_way + baseline)) / 2.
    if not .35 <= depth <= 3.40:
        return {"accepted": False, "reason": "depth_outside_window", "depth_m": depth}
    return {"accepted": True, "reason": "passed", "depth_m": depth,
            "validation_rms_ns": held_residual(event, depth, baseline, 1. / speed, zero)}


def choose_groups(estimates):
    kept = []
    for rank, fit in enumerate(estimates, 1):
        if fit["accepted"] and all(abs(g["depth_m"] - fit["depth_m"]) >= .25 - GROUP_BOUNDARY_M for g in kept):
            kept.append({"depth_m": fit["depth_m"], "candidate_rank": rank,
                         "validation_rms_ns": fit["validation_rms_ns"]})
        if len(kept) == 3:
            break
    return kept


def match_groups(groups, truth):
    depths = [g["depth_m"] for g in groups] + [None] * (3 - len(groups))
    scores = []
    for ordering in permutations(depths):
        errors = [abs(z - true) if z is not None else None for z, true in zip(ordering, truth)]
        cost = sum(min(.75, error) if error is not None else .75 for error in errors)
        hits = sum(error is not None and error <= .25 + GROUP_BOUNDARY_M for error in errors)
        scores.append((cost, -hits, ordering, errors))
    cost, minus_hits, ordering, errors = min(scores, key=lambda item: item[:2])
    return {"group_hits": -minus_hits, "penalty_mae_m": cost / 3, "proposed_groups": groups,
            "assigned_depth_m": list(ordering), "absolute_error_m": errors,
            "validation_rms_ns": [g["validation_rms_ns"] for g in groups if g["validation_rms_ns"] is not None]}


def audit_trials(trials, inventory):
    seen = set()
    opposite_count = 0
    for profile_id, profile in enumerate(trials):
        host, frequency = profile["host"], profile["frequency_mhz"]
        where = f"{host}/{frequency}"
        geometry = inventory[host, frequency]
        expect((host, frequency) not in seen, f"{where}: duplicated trial profile")
        seen.add((host, frequency))
        for scored, measured in (("bistatic_baseline_m", "bistatic_baseline_m"), ("trace_count", "traces"),
                                 ("sample_count", "samples"), ("span_m", "span_m")):
            compare(geometry[measured], profile[scored], f"{where}.{scored}")
        truth = SITE[host][1]
        compare(truth, profile["reference_depths_m"], f"{where}.reference_depths_m")
        events = profile["events"]
        expect(len(events) <= 12, f"{where}: unexpected event budget")
        for rank, event in enumerate(events):
            audit_event(event, geometry, f"{where}.event[{rank}]")
        others = [item for item in trials if item["frequency_mhz"] == frequency and item["host"] != host]
        expect(len(others) == 2, f"{where}: expected two source hosts")
        training = [fit for fit in map(apex_calibration, others) if fit is not None]
        compare(training, profile["apex_calibration_source_hosts"], f"{where}.apex_calibration_source_hosts")
        baseline = geometry["bistatic_baseline_m"]
        fits = {method: [verify_curve(event, baseline, method, profile_id, rank)
                         for rank, event in enumerate(events)] for method in CURVES}
        fits["apex"] = [apex_estimate(event, baseline, training) for event in events]
        compare(fits, profile["candidate_fits"], f"{where}.candidate_fits")
        opposite = [check_opposite_wings(event, baseline) for event in events]
        compare(opposite, profile["one_wing_diagnostic"], f"{where}.one_wing_diagnostic")
        opposite_count += sum(len(side_fits) for side_fits in opposite)
        scores = {method: match_groups(choose_groups(estimates), truth) for method, estimates in fits.items()}
        template = [{"depth_m": median(z), "candidate_rank": None, "validation_rms_ns": None}
                    for z in zip(*(SITE[other["host"]][1] for other in others))]
        scores["reference_template"] = match_groups(template, truth)
        compare(scores, profile["scores"], f"{where}.scores")
    expect(seen == set(inventory), "Trial profile inventory changed")
    return opposite_count


def aggregate(profiles):
    totals = {}
    for method in METHODS:
        scores = [profile["scores"][method] for profile in profiles]
        wings = [value for score in scores for value in score["validation_rms_ns"]]
        totals[method] = {"group_hits": sum(score["group_hits"] for score in scores), "reference_groups": 9,
                          "penalty_mae_m": sum(score["penalty_mae_m"] for score in scores) / len(scores),
                          "proposed_groups": sum(len(score["proposed_groups"]) for score in scores),
                          "validation_count": len(wings), "validation_rms_median_ns": median(wings) if wings else None}
    gains, shifts = [], []
    for profile in profiles:
        methods = profile["candidate_fits"]
        for wide, narrow, shifted in zip(methods["wide"], methods["narrow"], methods["wide_time_shift"]):
            expect(wide["accepted"] == shifted["accepted"], "3 ns origin shift changed eligibility")
            if wide["accepted"]:
                shifts.append(max(abs(wide["depth_m"] - shifted["depth_m"]),
                                  abs(wide["velocity_m_per_ns"] - shifted["velocity_m_per_ns"]),
                                  abs(wide["time_zero_ns"] + 3. - shifted["time_zero_ns"])))
            if wide["accepted"] and narrow["accepted"]:
                before, after = narrow["validation_rms_ns"], wide["validation_rms_ns"]
                if before is not None and after is not None:
                    gains.append(before - after)
    expect(max(shifts, default=0.) <= TOLERANCE, "3 ns origin shift changed fitted depth or velocity")
    return {"methods": totals,
            "within_rf_candidate_wide_wing_improvement_ns": {"n": len(gains), "median": median(gains) if gains else None},
            "constant_3ns_origin_check": {"accepted_fits": len(shifts), "maximum_difference": max(shifts, default=0.)},
            "shuffle_mean_penalty_mae_m": sum(totals[key]["penalty_mae_m"] for key in SHUFFLES) / len(SHUFFLES)}


def test_gates(summary):
    m = summary["methods"]
    wide = m["wide"]
    error = wide["penalty_mae_m"]
    return {
        "recovers_six_of_nine_groups": wide["group_hits"] >= 6,
        "penalty_mae_no_more_than_point_four_m": error <= .40,
        "beats_narrow_by_twenty_percent": error <= .80 * m["narrow"]["penalty_mae_m"],
        "beats_apex_by_twenty_percent": error <= .80 * m["apex"]["penalty_mae_m"],
        "beats_reference_template": error < m["reference_template"]["penalty_mae_m"],
        "beats_shuffled_coordinates": error < summary["shuffle_mean_penalty_mae_m"],
        "three_wing_predictions_within_two_ns": wide["validation_count"] >= 3 and wide["validation_rms_median_ns"] <= 2.,
    }


def run(out):
    frozen = verify_inputs(out)
    archive_sha, inventory, sample_checks = archive_inventory(out)
    trials = read_json(out / "trials.json")
    opposite_count = audit_trials(trials, inventory)
    summaries = {str(f): aggregate([p for p in trials if p["frequency_mhz"] == f]) for f in (500, 800)}
    checks = test_gates(summaries["500"])
    outcome = {"confirmed": all(checks.values()), "checks": checks, "frequencies": summaries}
    compare(outcome, read_json(out / "results.json"), "results")
    return {
        "audit_passed": True, "freeze_sha256": frozen, "archive_sha256": archive_sha,
        "source": "IFSTTAR site figures 9, 11, 13a. https://www.mdpi.com/2072-4292/10/4/530",
        "profile_metadata": {f"{host}/{frequency}": row for (host, frequency), row in inventory.items()},
        "raw_format_checks": sample_checks,
        "events_checked": sum(len(profile["events"]) for profile in trials),
        "opposite_wing_fits_checked": opposite_count,
        "recomputed": outcome, "waveforms_decoded_for_format_only": True,
        "scope": "Verified RD3 layout with trace spot checks and reconstructed fits and controls from archived RF picks.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = run(args.out.resolve())
    path = args.out / "audit.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{path} {sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
