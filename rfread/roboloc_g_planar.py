"""Test whether changed radar viewing geometry recovers a weak planar velocity component."""

import argparse
import csv
import json

import numpy as np

from .operanet_observations import sha256_file
from .roboloc_g_motion import (CALIBRATION, GRID_S, SENSORS, assign_scans, calibration, file_path, finite_summary,
                               group_indices, load_reference, readout, reference_state, shift_estimates)
from .roboloc_g_scan import read_scan_csv
from .empty_scene_calibration import interval
from .widar_fixed_term import RESULTS

OUT = RESULTS / "40"
OLD = RESULTS / "39"
DEVICES = SENSORS | {"AOP": np.array([2.8416, 2.1599, .4390])}
HELD = ("random1", "random2", "zigzag1", "zigzag2")
CALIBRATION_TAKE = {"ISK0": CALIBRATION, "ISK1": CALIBRATION, "AOP": "zigzag4"}
PAIRS = np.array([[0, 1], [0, 2], [1, 2]])
PAIR_NAMES = ("ISK0_ISK1", "ISK0_AOP", "ISK1_AOP")
METHODS = ("best_pair", "isk_pair", "best_pair_shifted", "best_pair_swapped",
           "three", "three_shifted", "one", "masked")
CAP = .70


def metadata(path):
    return json.loads(path.read_text(encoding="utf-8")), sha256_file(path)


def write_json(name, data):
    path = OUT / (name+".json")
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return sha256_file(path)


def inputs():
    protocol = sha256_file(OUT / "protocol.md")
    if protocol != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol hash mismatch")
    gt, gt_sha = metadata(OLD / "reference_acquisition.json")
    isk, isk_sha = metadata(OLD / "rf_acquisition.json")
    aop, aop_sha = metadata(OUT / "aop_acquisition.json")
    refs = {}
    for take in sorted(set(HELD) | set(CALIBRATION_TAKE.values()) | {"zigzag3"}):
        name = f"GROUND_TRUTH/{take}_ground_truth_gantry.csv"
        original = gt["reference_files"]["GROUND_TRUTH.zip"]["members"][name]
        refs[take] = load_reference(file_path(original))
    provenance = {"protocol_sha256": protocol, "reference_acquisition_sha256": gt_sha,
                  "isk_acquisition_sha256": isk_sha, "aop_acquisition_sha256": aop_sha,
                  "range_gate_document_sha256": sha256_file(OLD / "range_diagnostic.md")}
    return refs, isk["members"] | aop["members"], provenance


def scan_path(members, take, sensor):
    return file_path(members[f"SENSORS_MEASUREMENTS_CSV/{sensor}/{take}/radar_scan.csv"])


def preview(ref):
    time = np.arange(int(np.floor(ref.time[-1]/GRID_S))+1)*GRID_S
    origin = DEVICES["AOP"]
    states = reference_state(ref, time, origin)
    p = states.feet+np.array([0., 0., .80])
    rays = p[:, None, :]-np.array(list(DEVICES.values()))[None, :, :]
    rays /= np.linalg.norm(rays, axis=2, keepdims=True)
    A = rays[:, :, :2]
    _, isk_s, isk_axes = np.linalg.svd(A[:, :2])
    weak = isk_axes[:, -1]
    flip = (weak[:, 1] < 0) | ((weak[:, 1] == 0) & (weak[:, 0] < 0))
    weak[flip] *= -1
    s_pair = np.stack([np.linalg.svd(A[:, pair], compute_uv=False)[:, -1] for pair in PAIRS], axis=1)
    choose = (s_pair >= s_pair.max(axis=1, keepdims=True)-1e-12).argmax(axis=1)
    best_s = s_pair[np.arange(len(time)), choose]
    triple_s = np.linalg.svd(A, compute_uv=False)[:, -1]
    velocity = states.velocity
    weak_speed = np.sum(velocity[:, :2]*weak, axis=1)
    motion = states.valid & (np.linalg.norm(velocity[:, :2], axis=1) >= .18) & (abs(velocity[:, 2]) <= .04)
    rescue = motion & (isk_s[:, -1] < .35) & (best_s >= .35)
    tri_rescue = motion & (isk_s[:, -1] < .35) & (triple_s >= .35)
    return {"time": time, "block": np.floor(time/5).astype(int), "ref_valid": states.valid, "position": p,
            "reference_velocity": velocity, "rays": rays, "weak": weak, "reference_weak": weak_speed,
            "isk_sigma_min": isk_s[:, -1], "best_pair_sigma_min": best_s, "three_sigma_min": triple_s,
            "pair": choose, "motion": motion, "weak_opportunity": rescue & (abs(weak_speed) >= .12),
            "fixed_well_conditioned": motion & (isk_s[:, -1] >= .35), "geometry_rescue": rescue,
            "triple_rescue": tri_rescue}


def freeze_preview(refs, previews):
    plan = {}
    for take in HELD:
        q = previews[take]
        groups = group_indices(np.repeat(take, len(q["time"])), q["block"], q["weak_opportunity"])
        main = np.flatnonzero(q["weak_opportunity"])
        plan[take] = {
            "rows_in_time_grid": len(q["time"]), "motion_opportunities": int(q["motion"].sum()),
            "fixed_well_conditioned": int(q["fixed_well_conditioned"].sum()),
            "best_pair_rescue": int(q["geometry_rescue"].sum()), "triple_rescue": int(q["triple_rescue"].sum()),
            "weak_opportunity_rows": main.tolist(), "opportunity_blocks_at_least_3": [key[1] for key in groups],
            "negative_positive": [int((q["reference_weak"][main]*sign > 0).sum()) for sign in (-1, 1)],
            "pair_opportunities": {name: int((q["pair"][main] == i).sum()) for i, name in enumerate(PAIR_NAMES)},
        }
    calibration = {}
    for sensor, take in CALIBRATION_TAKE.items():
        time = previews[take]["time"]
        check = reference_state(refs[take], time, DEVICES[sensor])
        calibration[sensor] = {"take": take, "absolute_reference_at_least_0p10_negative_positive": [
            int((check.valid & (sign*check.radial >= .10)).sum()) for sign in (-1, 1)]}
    return {"held": plan, "calibration_reference_only": calibration}


def calibrate(members, refs):
    output = {}
    for sensor, take in CALIBRATION_TAKE.items():
        scan = read_scan_csv(scan_path(members, take, sensor))
        origin = DEVICES[sensor]
        result = calibration(scan, refs[take], origin, by_range=True)
        _, state, values = readout(scan, refs[take], origin, result, False)
        prediction = values["estimate"]
        directions = {}
        for sign in (-1, 1):
            valid = state.valid & (sign*state.radial >= .10) & np.isfinite(prediction)
            hits = np.where(prediction[valid] == 0, .5, np.sign(prediction[valid]) == sign)
            directions[str(sign)] = {"scans": int(valid.sum()), "direction_accuracy": float(hits.mean()) if len(hits) else None}
        qualified = result["position_passed"] and all(
            info["scans"] >= 20 and info["direction_accuracy"] >= .70 for info in directions.values())
        output[sensor] = result | {"take": take, "per_direction": directions, "passed": bool(qualified),
                                   "scan_diagnostics": scan.diagnostics}
    return output


def observe_at_grid(scan, ref, q, origin, sign):
    times = (scan.time_ns-ref.epoch_ns)/1e9
    assigned = assign_scans(times, q["time"])
    expected = np.linalg.norm(q["position"]-origin, axis=1)
    data = {key: np.full(len(assigned), np.nan) for key in
            ("scan_s", "estimate", "sham", "gate_points", "sham_points", "expected_range_m")}
    for row in np.flatnonzero(assigned >= 0):
        i = assigned[row]
        data["scan_s"][row] = times[i]
        if not q["ref_valid"][row]:
            continue
        start, end = scan.offsets[i:i+2]
        native = scan.spherical[start:end]
        radius = native[:, 0]-expected[row]
        data["expected_range_m"][row] = expected[row]
        for prefix, center in (("estimate", 0), ("sham", 1.05)):
            points = (abs(radius-center) <= .30) & np.isfinite(native[:, 3])
            data["gate_points" if prefix == "estimate" else "sham_points"][row] = points.sum()
            if points.any():
                data[prefix][row] = sign*np.median(native[points, 3])
    return data


def velocity_fit(A, d, cap=CAP):
    u, s, vectors = np.linalg.svd(A, full_matrices=False)
    rotated = u.T@d
    coeff = np.divide(rotated, s, out=np.zeros_like(s), where=s > 1e-10)
    raw = vectors.T@coeff
    if np.linalg.norm(raw) <= cap:
        return raw, raw, False
    numerator = s*rotated
    high, low = np.linalg.norm(numerator)/cap, 0.
    for _ in range(64):
        middle = (low+high)/2
        coeff = numerator/(s*s+middle)
        if np.linalg.norm(coeff) > cap:
            low = middle
        else:
            high = middle
    return vectors.T@(numerator/(s*s+high)), raw, True


def check_or_write_screen(refs, prepared, provenance, reference_only):
    expected = provenance | freeze_preview(refs, prepared)
    if reference_only:
        write_json("reference_screen", expected)
        watched = expected["held"]
        print("Reference opportunity counts:", {take: len(item["weak_opportunity_rows"]) for take, item in watched.items()})
        return None
    archived, digest = metadata(OUT / "reference_screen.json")
    if archived != expected:
        raise ValueError("Position-only screening no longer agrees with the locked plan")
    return digest


def evaluate_take(members, take, ref, q, config):
    receivers, quality = {}, {}
    for name, origin in DEVICES.items():
        scan = read_scan_csv(scan_path(members, take, name))
        receivers[name] = observe_at_grid(scan, ref, q, origin, config[name]["doppler_sign"])
        quality[name] = scan.diagnostics
    raw = np.column_stack([receivers[key]["estimate"] for key in DEVICES])
    last = shift_estimates(raw[:, 2], q["time"])
    bogus = np.column_stack([raw[:, :2], last])
    wrong_gate = np.column_stack([raw[:, :2], receivers["AOP"]["sham"]])
    motion = q["motion"]
    common = np.isfinite(raw).all(axis=1) & np.isfinite(last)
    predictions = {key: np.full((len(raw), 2), np.nan) for key in (*METHODS, "best_pair_wrong_range")}
    uncapped = {key: np.full((len(raw), 2), np.nan) for key in ("best_pair", "isk_pair")}
    limited = {key: np.zeros(len(raw), dtype=bool) for key in METHODS}
    for i in np.flatnonzero(common & motion):
        A = q["rays"][i, :, :2]
        pair = PAIRS[q["pair"][i]]
        take_one = [int(np.argmax(np.linalg.norm(A, axis=1)))]
        cases = {"best_pair": (A[pair], raw[i, pair]), "isk_pair": (A[:2], raw[i, :2]),
                 "best_pair_shifted": (A[pair], bogus[i, pair]), "best_pair_swapped": (A[pair], raw[i, pair[::-1]]),
                 "three": (A, raw[i]), "three_shifted": (A, bogus[i]),
                 "one": (A[take_one], raw[i, take_one])}
        for method, (matrix, values) in cases.items():
            predictions[method][i], unbounded, limited[method][i] = velocity_fit(matrix, values)
            if method in uncapped:
                uncapped[method][i] = unbounded
        predictions["masked"][i] = 0
        if np.isfinite(wrong_gate[i, pair]).all():
            predictions["best_pair_wrong_range"][i] = velocity_fit(A[pair], wrong_gate[i, pair])[0]
    time = q["time"]
    ref_early = reference_state(ref, time-.03, DEVICES["AOP"])
    ref_late = reference_state(ref, time+.03, DEVICES["AOP"])
    timing_variation = np.maximum(
        np.linalg.norm(ref_early.velocity[:, :2]-q["reference_velocity"][:, :2], axis=1),
        np.linalg.norm(ref_late.velocity[:, :2]-q["reference_velocity"][:, :2], axis=1),
    )
    timing_variation[~(ref_early.valid & ref_late.valid)] = np.nan
    data = {"take": np.repeat(take, len(raw)), "time": time, "block": q["block"], "position": q["position"],
            "reference_velocity": q["reference_velocity"], "reference_weak": q["reference_weak"],
            "weak": q["weak"], "rays": q["rays"], "pair": q["pair"], "isk_sigma_min": q["isk_sigma_min"],
            "best_pair_sigma_min": q["best_pair_sigma_min"], "three_sigma_min": q["three_sigma_min"],
            "raw_radial": raw, "shifted_aop": last, "sham_aop": receivers["AOP"]["sham"],
            "scan_s": np.column_stack([receivers[key]["scan_s"] for key in DEVICES]),
            "gate_points": np.column_stack([receivers[key]["gate_points"] for key in DEVICES]),
            "timing_30ms_reference_change": timing_variation, "weak_opportunity": q["weak_opportunity"],
            "fixed_well_conditioned": q["fixed_well_conditioned"], "motion": motion,
            "common_observation": common}
    return data, predictions, uncapped, limited, quality


def joined(parts):
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def coverage(data, mask, joint):
    raw, clock = data["raw_radial"], data["scan_s"]
    kept = np.isfinite(raw)
    return {
        "opportunities": int(mask.sum()), "three_radial_observations": int((mask & kept.all(axis=1)).sum()),
        "three_plus_aop_shift": int((mask & joint).sum()),
        "per_device": {
            key: {"no_scan": int((mask & ~np.isfinite(clock[:, i])).sum()),
                  "in_scan_no_gate_return": int((mask & np.isfinite(clock[:, i]) & ~kept[:, i]).sum()),
                  "readout": int((mask & kept[:, i]).sum())}
            for i, key in enumerate(DEVICES)},
    }


def block_scores(groups, estimates, maximize=False):
    draws = np.random.default_rng(40017).integers(len(groups), size=(10000, len(groups)))
    block_data = {name: np.array([values[rows].mean() for rows in groups.values()])
                  for name, values in estimates.items()}
    direction = -1 if maximize else 1
    main = block_data["best_pair"]
    return {"score": {name: interval(values, draws) for name, values in block_data.items()},
            "best_pair_gain": {name: interval(direction*(values-main), draws)
                               for name, values in block_data.items() if name != "best_pair"}}


def score_panel(data, predictions, uncapped, limited, opportunity, calibrated):
    groups = group_indices(data["take"], data["block"], opportunity & data["common_observation"])
    frame = np.zeros(len(opportunity), dtype=bool)
    if groups:
        frame[np.concatenate(list(groups.values()))] = True
    result = coverage(data, opportunity, data["common_observation"]) | {
        "included": int(frame.sum()), "blocks": len(groups), "passed": False}
    if not groups:
        return result, frame
    v = data["reference_velocity"]
    weak_true = data["reference_weak"]
    weak = {name: np.sum(predictions[name]*data["weak"], axis=1) for name in METHODS}
    weak_loss = block_scores(groups, {name: abs(values-weak_true) for name, values in weak.items()})
    weak_sign = {name: np.where(values == 0, .5, np.sign(values) == np.sign(weak_true))
                 for name, values in weak.items()}
    weak_sign.update(constant_positive=weak_true > 0, constant_negative=weak_true < 0)
    directions = block_scores(groups, weak_sign, maximize=True)
    vector_loss = block_scores(groups, {name: np.linalg.norm(predictions[name]-v[:, :2], axis=1) for name in METHODS})
    observed_signs = [int((frame & (weak_true*sign >= .12)).sum()) for sign in (-1, 1)]
    by_take = {}
    for take in np.unique(data["take"][frame]):
        use = frame & (data["take"] == take)
        by_take[str(take)] = {"included": int(use.sum()), "weak_mae_mps": {
            name: float(abs(weak[name][use]-weak_true[use]).mean()) for name in ("best_pair", "isk_pair", "best_pair_shifted")}}
    enough = len(groups) >= 6 and result["included"] >= .30*result["opportunities"] and min(observed_signs) >= 20
    enough = enough and all(by_take.get(take, {}).get("included", 0) >= 20 for take in ("random1", "random2"))
    gain_controls = ("isk_pair", "best_pair_shifted", "one", "masked")
    passed = calibrated and enough and directions["score"]["best_pair"][1] > .5
    passed = passed and min(directions["best_pair_gain"][item][1] for item in ("constant_positive", "constant_negative")) > 0
    passed = passed and min(weak_loss["best_pair_gain"][item][1] for item in gain_controls) > 0
    passed = passed and vector_loss["score"]["best_pair"][0] <= .18 and vector_loss["best_pair_gain"]["isk_pair"][1] > 0
    comparable_sham = frame & np.isfinite(predictions["best_pair_wrong_range"]).all(axis=1)
    sham_weak = np.sum(predictions["best_pair_wrong_range"]*data["weak"], axis=1)
    sham_diag = {"shared": int(comparable_sham.sum())}
    if comparable_sham.any():
        sham_diag.update(correct_weak_mae_mps=float(abs(weak["best_pair"][comparable_sham]-weak_true[comparable_sham]).mean()),
                         wrong_weak_mae_mps=float(abs(sham_weak[comparable_sham]-weak_true[comparable_sham]).mean()))
    radial_truth = np.einsum("nsc,nc->ns", data["rays"], v)
    times = data["scan_s"][frame]
    result.update({
        "passed": bool(passed), "negative_positive": observed_signs, "by_take": by_take,
        "pairs": {name: int((frame & (data["pair"] == i)).sum()) for i, name in enumerate(PAIR_NAMES)},
        "weak_mae_mps": weak_loss, "weak_direction": directions, "vector_mae_mps": vector_loss,
        "coordinate_mae_mps": {axis: block_scores(groups, {name: abs(predictions[name][:, i]-v[:, i]) for name in METHODS})
                               for i, axis in enumerate(("x", "y"))},
        "cap_fraction": {name: float(values[frame].mean()) for name, values in limited.items()},
        "uncapped_vector_error_mps_p50_p90_max": {
            name: finite_summary(np.linalg.norm(values[frame]-v[frame, :2], axis=1)) for name, values in uncapped.items()},
        "observed_radial_mae_mps": {name: float(abs(data["raw_radial"][frame, i]-radial_truth[frame, i]).mean())
                                   for i, name in enumerate(DEVICES)},
        "vertical_reference_abs_mps": finite_summary(abs(v[frame, 2])),
        "matched_scans_max_pair_delay_ms": finite_summary(np.ptp(times, axis=1)*1000),
        "reference_30ms_shift_change_mps": finite_summary(data["timing_30ms_reference_change"][frame]),
        "range_sham_on_common_frames": sham_diag,
    })
    return result, frame


def write_windows(data, methods, uncapped, limited, selected, secondary):
    path = OUT / "windows.csv"
    values = {
        "time_s": data["time"], "block": data["block"], "pair_index": data["pair"],
        "motion": data["motion"].astype(int), "weak_opportunity": data["weak_opportunity"].astype(int),
        "primary_included": selected.astype(int), "secondary_included": secondary.astype(int),
        "observations_common": data["common_observation"].astype(int),
        "isk_sigma_min": data["isk_sigma_min"], "best_pair_sigma_min": data["best_pair_sigma_min"],
        "three_sigma_min": data["three_sigma_min"], "reference_weak": data["reference_weak"],
        "shifted_aop": data["shifted_aop"], "sham_aop": data["sham_aop"],
    }
    for name, key, labels in (("position", "position", "xyz"), ("reference_v", "reference_velocity", "xyz"),
                              ("weak", "weak", "xy"), ("radial", "raw_radial", DEVICES),
                              ("scan_s", "scan_s", DEVICES), ("gate_points", "gate_points", DEVICES)):
        values.update({f"{name}_{label}": data[key][:, i] for i, label in enumerate(labels)})
    for i, name in enumerate(DEVICES):
        values.update({f"ray_{name}_{axis}": data["rays"][:, i, j] for j, axis in enumerate("xyz")})
    for prefix, vectors in (("", methods), ("uncapped_", uncapped)):
        for name, xy in vectors.items():
            values.update({f"{prefix}{name}_{axis}": xy[:, i] for i, axis in enumerate("xy")})
    for name, constrained in limited.items():
        values[name+"_capped"] = constrained.astype(int)
    columns = list(values.values())
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["take", *values])
        for i, take in enumerate(data["take"]):
            writer.writerow([take, *(col[i] if np.isfinite(col[i]) else "" for col in columns)])
    return sha256_file(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-only", action="store_true",
                        help="Freeze the preselection without opening radar point values.")
    args = parser.parse_args()
    refs, members, provenance = inputs()
    prepared = {take: preview(ref) for take, ref in refs.items()}
    frozen = check_or_write_screen(refs, prepared, provenance, args.reference_only)
    if args.reference_only:
        return
    provenance["reference_screen_sha256"] = frozen
    calibration = calibrate(members, refs)
    passed = all(profile["passed"] for profile in calibration.values())
    provenance["calibration_sha256"] = write_json("calibration", provenance | {"all_passed": passed, "devices": calibration})
    results = [evaluate_take(members, take, refs[take], prepared[take], calibration) for take in HELD]
    data, methods, uncapped, limited = [joined(items) for items in zip(*(item[:4] for item in results))]
    primary, selected = score_panel(data, methods, uncapped, limited, data["weak_opportunity"], passed)
    secondary, conditioned = score_panel(data, methods, uncapped, limited, data["fixed_well_conditioned"], False)
    secondary.pop("passed")
    windows = write_windows(data, methods, uncapped, limited, selected, conditioned)
    write_json("results", provenance | {"calibration_passed": passed, "windows_sha256": windows,
                                        "weak_geometry_rescue": primary, "well_conditioned_diagnostic": secondary,
                                        "reader": {take: item[4] for take, item in zip(HELD, results)}})
    print("Calibration:", {name: item["passed"] for name, item in calibration.items()})
    print("Weak component:", primary["included"], "/", primary["opportunities"], "blocks", primary["blocks"],
          "passed", primary["passed"])
    if "weak_mae_mps" in primary:
        print("Weak-component MAE:", {key: round(value[0], 4) for key, value in primary["weak_mae_mps"]["score"].items()})


if __name__ == "__main__":
    main()
