"""Verify view-specific radial motion and tangent nulls in RoboLoc-G."""

import argparse
import csv
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from .empty_scene_calibration import interval
from .operanet_observations import sha256_file
from .roboloc_g_scan import read_scan_csv
from .widar_fixed_term import RESULTS

OUT = RESULTS / "39"
SENSORS = {"ISK0": np.array([-.3774, 2.5314, -.1500]), "ISK1": np.array([5.5383, 3.2907, -.1450])}
CALIBRATION = "circle"
HELD = ("random1", "random2", "zigzag1", "zigzag2", "zigzag3", "zigzag4")
STILL = "still"
RADIUS = .45
WINDOW = .15
GRID_S = .1


class Reference(NamedTuple):
    epoch_ns: int
    time: np.ndarray
    feet: np.ndarray
    gantry: np.ndarray
    conflicts: np.ndarray


class State(NamedTuple):
    valid: np.ndarray
    feet: np.ndarray
    velocity: np.ndarray
    radial: np.ndarray
    gantry_radial: np.ndarray


def sha_document(name):
    digest = sha256_file(OUT / (name+".md"))
    if digest != (OUT / (name+".sha256")).read_text(encoding="ascii").strip():
        raise ValueError(f"{name} hash mismatch")
    return digest


def write_json(name, content):
    path = OUT / (name+".json")
    path.write_text(json.dumps(content, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    return sha256_file(path)


def file_path(entry):
    path = Path(entry["path"])
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"Input hash mismatch: {path}")
    return path


def load_reference(path):
    with path.open(encoding="utf-8") as source:
        columns = next(csv.reader(source))
    fields = ("time", "Feet.X", "Feet.Y", "Feet.Z", "Grua.X", "Grua.Y", "Grua.Z")
    rows = np.loadtxt(path, delimiter=",", skiprows=1, usecols=[columns.index(key) for key in fields], ndmin=2)
    if (np.diff(rows[:, 0]) < 0).any() or not np.isfinite(rows).all():
        raise ValueError(f"Unusable reference clock: {path}")
    epoch_ns = int(round(rows[0, 0]*1e9))
    unique, first, reverse = np.unique(rows[:, 0], return_index=True, return_inverse=True)
    conflict = np.unique(reverse[(abs(rows[:, 1:]-rows[first[reverse], 1:]) > 1e-6).any(axis=1)])
    keep = ~np.isin(np.arange(len(unique)), conflict)
    return Reference(epoch_ns, unique[keep]-rows[0, 0], rows[first[keep], 1:4]/1000, rows[first[keep], 4:]/1000,
                     unique[conflict]-rows[0, 0])


def conflict_free(ref, left, right):
    return np.searchsorted(ref.conflicts, left, side="left") == np.searchsorted(ref.conflicts, right, side="right")


def sample(ref, where, maximum_gap):
    right = np.searchsorted(ref.time, where, side="right")
    upper = np.clip(right, 1, len(ref.time)-1)
    gap = ref.time[upper]-ref.time[upper-1]
    inside = (where >= ref.time[0]) & (where <= ref.time[-1]) & (gap <= maximum_gap)
    inside &= conflict_free(ref, ref.time[upper-1], ref.time[upper])
    foot = np.column_stack([np.interp(where, ref.time, ref.feet[:, axis]) for axis in range(3)])
    gantry = np.column_stack([np.interp(where, ref.time, ref.gantry[:, axis]) for axis in range(3)])
    return foot, gantry, inside


def projection(offset, velocity):
    return np.sum(offset*velocity, axis=-1)/np.linalg.norm(offset, axis=-1)


def reference_state(ref, where, origin, still=False):
    maximum_gap = np.inf if still else .25
    feet, gantry, inside = sample(ref, where, maximum_gap)
    before, _, inside_before = sample(ref, where-WINDOW, maximum_gap)
    after, _, inside_after = sample(ref, where+WINDOW, maximum_gap)
    valid = inside & inside_before & inside_after & conflict_free(ref, where-WINDOW, where+WINDOW)
    velocity = (after-before)/(2*WINDOW)
    center = feet+np.array([0, 0, .8])
    radial = projection(center-origin, velocity)
    gantry_radial = projection(gantry-origin, velocity)
    radial[~valid] = np.nan
    gantry_radial[~valid] = np.nan
    return State(valid, feet, velocity, radial, gantry_radial)


def local_points(spherical, angle_sign):
    rr, az, el = spherical[:, :3].T
    az = angle_sign*az
    horizontal = rr*np.cos(el)
    xyz = np.column_stack((horizontal*np.cos(az), horizontal*np.sin(az), rr*np.sin(el)))
    return Rotation.from_euler("y", 5, degrees=True).apply(xyz)


def frame_index(scans):
    return np.repeat(np.arange(len(scans.time_ns)), np.diff(scans.offsets))


def position_loss(local, yaw, origin, foot, scan_index, active):
    points = Rotation.from_euler("z", yaw, degrees=True).apply(local)+origin
    relative = points-foot[scan_index]
    gate = np.isfinite(relative).all(axis=1) & (relative[:, 2] >= .20) & (relative[:, 2] <= 1.35)
    nearest = np.full(len(foot), .75)
    np.minimum.at(nearest, scan_index[gate], np.linalg.norm(relative[gate, :2], axis=1))
    return float(nearest[active].mean()) if active.any() else np.nan


def geometry_fit(scans, ref, origin):
    times = (scans.time_ns-ref.epoch_ns)/1e9
    feet, _, valid = sample(ref, times, .25)
    active = np.flatnonzero(valid)
    nominal = float(np.rad2deg(np.arctan2(2.60-origin[1], 2.65-origin[0])))
    if not len(active):
        return {"yaw_degrees": nominal, "azimuth_sign": 1, "position_passed": False, "position_scan_count": 0}
    idx = frame_index(scans)
    candidates = []
    for sign in (1, -1):
        positions = local_points(scans.spherical, sign)
        for diff in range(-45, 46):
            yaw = nominal+diff
            loss = position_loss(positions, yaw, origin, feet, idx, valid)
            candidates.append((loss, abs(diff), int(sign < 0), diff, sign, yaw))
    loss, _, _, _, sign, yaw = min(candidates)
    displaced = np.roll(active, len(active)//2)
    paired = abs(times[active]-times[displaced]) >= 5
    current, other = active[paired], displaced[paired]
    use = np.isin(np.arange(len(times)), current)
    shuffled_foot = feet.copy()
    shuffled_foot[current] = feet[other]
    local = local_points(scans.spherical, sign)
    correct_loss = position_loss(local, yaw, origin, feet, idx, use)
    shuffle_loss = position_loss(local, yaw, origin, shuffled_foot, idx, use)
    passed = len(current) >= 30 and shuffle_loss-correct_loss >= .02
    return {
        "yaw_degrees": yaw, "nominal_yaw_degrees": nominal, "azimuth_sign": sign,
        "position_scan_count": len(active), "position_paired_count": len(current),
        "search_loss_m": loss, "position_loss_m": float(correct_loss) if np.isfinite(correct_loss) else None,
        "position_shifted_loss_m": float(shuffle_loss) if np.isfinite(shuffle_loss) else None,
        "best_position_loss_by_azimuth_sign_m": {str(s): min(row[0] for row in candidates if row[4] == s)
                                                for s in (1, -1)},
        "position_passed": bool(passed),
    }


def body_gate(delta):
    return (delta[:, 2] >= .20) & (delta[:, 2] <= 1.35) & (np.linalg.norm(delta[:, :2], axis=1) <= RADIUS)


def range_geometry(scans, ref, origin):
    time = (scans.time_ns-ref.epoch_ns)/1e9
    feet, _, valid = sample(ref, time, .25)
    expected = np.linalg.norm(feet+np.array([0, 0, .8])-origin, axis=1)
    indices = frame_index(scans)
    distance = scans.spherical[:, 0]
    good = np.isfinite(distance)

    def error(range_at_scan):
        nearest = np.full(len(time), .75)
        np.minimum.at(nearest, indices[good], abs(distance[good]-range_at_scan[indices[good]]))
        return nearest

    current = np.flatnonzero(valid)
    distant = np.roll(current, len(current)//2)
    paired = abs(time[distant]-time[current]) >= 5
    used = current[paired]
    wrong = expected.copy()
    wrong[used] = expected[distant[paired]]
    fixed_loss = float(error(expected)[used].mean()) if len(used) else None
    shuffle_loss = float(error(wrong)[used].mean()) if len(used) else None
    passed = len(used) >= 30 and shuffle_loss-fixed_loss >= .02
    return {"range_diagnostic": True, "yaw_degrees": None, "azimuth_sign": None, "position_scan_count": len(current),
            "position_paired_count": len(used), "position_loss_m": fixed_loss, "position_shifted_loss_m": shuffle_loss,
            "position_passed": bool(passed)}


def readout(scans, ref, origin, chosen, still):
    time = (scans.time_ns-ref.epoch_ns)/1e9
    state = reference_state(ref, time, origin, still)
    by_range = chosen.get("range_diagnostic", False)
    if by_range:
        expected = np.linalg.norm(state.feet+np.array([0, 0, .8])-origin, axis=1)
    else:
        local = local_points(scans.spherical, chosen["azimuth_sign"])
        rays = Rotation.from_euler("z", chosen["yaw_degrees"], degrees=True).apply(local)
        xyz = rays+origin
        lean = state.feet-origin
        left = np.column_stack((-lean[:, 1], lean[:, 0]))
        side = 1.05*left/np.linalg.norm(left, axis=1)[:, None]
    signed = scans.spherical[:, 3]*chosen.get("doppler_sign", 1)
    fields = {name: np.full(len(time), np.nan)
              for name in ("estimate", "sham", "ray_reference", "target_points", "sham_points")}
    for i in np.flatnonzero(state.valid):
        a, b = scans.offsets[i:i+2]
        signal = signed[a:b]
        valid = np.isfinite(signal)
        if by_range:
            delta = scans.spherical[a:b, 0]-expected[i]
            target = (abs(delta) <= .30) & valid
            sham = (abs(delta-1.05) <= .30) & valid
        else:
            points = xyz[a:b]-state.feet[i]
            target = body_gate(points) & valid
            points[:, :2] -= side[i]
            sham = body_gate(points) & valid
        fields["target_points"][i], fields["sham_points"][i] = target.sum(), sham.sum()
        if target.any():
            fields["estimate"][i] = np.median(signal[target])
            if not by_range:
                ray_offset = rays[a:b][target]
                fields["ray_reference"][i] = np.median(projection(ray_offset, state.velocity[i]))
        if sham.any():
            fields["sham"][i] = np.median(signal[sham])
    return time, state, fields


def calibration(scans, ref, origin, by_range=False):
    setup = range_geometry(scans, ref, origin) if by_range else geometry_fit(scans, ref, origin)
    _, state, field = readout(scans, ref, origin, setup, False)
    est = field["estimate"]
    use = state.valid & (abs(state.radial) >= .1) & np.isfinite(est)
    if use.any():
        correct = np.where(est[use] == 0, .5, np.sign(est[use]) == np.sign(state.radial[use]))
        agrees = float(correct.mean())
        sign = 1 if agrees >= .5 else -1
    else:
        agrees, sign = 0., 1
    signed_hit = agrees if sign == 1 else 1-agrees
    raw = scans.spherical[:, 3]
    vals, counts = np.unique(np.round(raw[np.isfinite(raw)], 6), return_counts=True)
    order = np.argsort(-counts, kind="stable")[:24]
    return setup | {"doppler_sign": sign, "doppler_calibration_scans": int(use.sum()),
                    "doppler_calibration_native_sign_hit": agrees, "doppler_calibration_selected_sign_hit": signed_hit,
                    "doppler_passed": bool(use.sum() >= 20 and signed_hit >= .70),
                    "common_native_doppler_mps_and_counts": [[float(vals[i]), int(counts[i])] for i in order]}


def assign_scans(time, grid):
    slot = np.rint(time/GRID_S).astype(int)
    inside = (slot >= 0) & (slot < len(grid))
    frame = np.flatnonzero(inside)
    offset = abs(time[frame]-grid[slot[frame]])
    frame = frame[offset <= .060]
    order = np.lexsort((time[frame], abs(time[frame]-grid[slot[frame]]), slot[frame]))
    frame = frame[order]
    _, first = np.unique(slot[frame], return_index=True)
    chosen = frame[first]
    assigned = np.full(len(grid), -1, dtype=int)
    assigned[slot[chosen]] = chosen
    return assigned


def shift_estimates(estimates, grid):
    good = np.flatnonzero(np.isfinite(estimates))
    other = np.roll(good, len(good)//2)
    keep = abs(grid[good]-grid[other]) >= 5
    shifted = np.full(len(grid), np.nan)
    shifted[good[keep]] = estimates[other[keep]]
    return shifted


def grid_data(scans, ref, grid, origin, config, still):
    time, at_scan, fields = readout(scans, ref, origin, config, still)
    on_grid = reference_state(ref, grid, origin, still)
    indices = assign_scans(time, grid)
    assigned = indices >= 0
    chosen = indices[assigned]
    result = {name: np.full(len(grid), np.nan)
              for name in ("scan_relative_s", "actual_reference", "scan_reference_valid", *fields)}
    result["scan_relative_s"][assigned] = time[chosen]
    result["actual_reference"][assigned] = at_scan.radial[chosen]
    result["scan_reference_valid"][assigned] = at_scan.valid[chosen]
    for name, values in fields.items():
        result[name][assigned] = values[chosen]
    result["time_shift"] = shift_estimates(result["estimate"], grid)
    result["reference"] = on_grid.radial
    result["gantry_reference"] = on_grid.gantry_radial
    result["total_planar_mps"] = np.linalg.norm(on_grid.velocity[:, :2], axis=1)
    result["vertical_mps"] = on_grid.velocity[:, 2]
    result["reference_valid"] = on_grid.valid
    return result


def group_indices(takes, blocks, mask):
    groups = {}
    for index in np.flatnonzero(mask):
        groups.setdefault((takes[index], int(blocks[index])), []).append(index)
    return {key: value for key, value in sorted(groups.items()) if len(value) >= 3}


def group_arrays(groups, values):
    return {name: np.array([value[indices].mean() for indices in groups.values()])
            for name, value in values.items()}


def paired_intervals(groups, statistics, primary):
    sample = np.random.default_rng(39017).integers(len(groups), size=(10000, len(groups)))
    metrics = group_arrays(groups, statistics)
    return ({"interval": {name: interval(values, sample) for name, values in metrics.items()},
             "primary_gain": {name: interval(values-metrics[primary], sample)
                              for name, values in metrics.items() if name != primary}})


def joint_sign(predicted, truth):
    matches = np.where(predicted == 0, .5, np.sign(predicted) == np.sign(truth))
    return np.prod(matches, axis=1)


def counting(takes, mask, signal, predictions):
    return {
        "opportunities": int(mask.sum()),
        "by_take": {str(take): int((mask & (takes == take)).sum()) for take in np.unique(takes[mask])},
        "per_radar": {
            sensor: {"no_scan": int((mask & ~np.isfinite(signal["scan_relative_s"][:, i])).sum()),
                     "scan_without_reference": int((mask & (signal["scan_reference_valid"][:, i] == 0)).sum()),
                     "scan_with_reference_but_no_return": int(
                         (mask & (signal["scan_reference_valid"][:, i] == 1) & ~np.isfinite(predictions[:, i])).sum()),
                     "readout_present": int((mask & np.isfinite(predictions[:, i])).sum())}
            for i, sensor in enumerate(SENSORS)
        },
        "both_readouts_present": int((mask & np.isfinite(predictions).all(axis=1)).sum()),
    }


def sufficient(groups, included, opportunities):
    families = {str(key[0]).rstrip("0123456789") for key in groups}
    return len(groups) >= 6 and len(families) >= 2 and included >= .30*opportunities


def gain_over_controls(groups, values, primary):
    """For metrics where larger is better, return the primary's paired advantage."""
    CIs = paired_intervals(groups, values, primary)
    for name, numbers in CIs["primary_gain"].items():
        CIs["primary_gain"][name] = [-numbers[0], -numbers[2], -numbers[1]]
    return CIs


def opposite_panel(takes, blocks, truth, estimates, shifted, shams, opportunity, joint, calibrated):
    groups = group_indices(takes, blocks, opportunity & joint)
    spatial = group_indices(takes, blocks, opportunity)
    result = {"geometry_opportunities": int(opportunity.sum()), "blocks": len(groups), "passed": False}
    actual_hits = joint_sign(estimates, truth)
    shams_hits = joint_sign(shams, truth)
    if spatial:
        result["spatial_all_opportunities"] = gain_over_controls(
            spatial, {"correct_gate": actual_hits, "displaced_gate": shams_hits}, "correct_gate")
        result["spatial_blocks"] = len(spatial)
        result["spatial_frames"] = sum(map(len, spatial.values()))
    if not groups:
        return result, np.zeros(len(takes), dtype=bool)
    included = np.concatenate(list(groups.values()))
    mask = np.isin(np.arange(len(takes)), included)
    n = len(included)
    controls = {"correct": estimates, "swapped": estimates[:, ::-1], "time_shifted": shifted, "masked": np.zeros_like(estimates)}
    shape = (len(estimates), 2)
    direction = {name: joint_sign(value, truth) for name, value in controls.items()} | {
        "constant_negative_positive": joint_sign(np.broadcast_to([-1, 1], shape), truth),
        "constant_positive_negative": joint_sign(np.broadcast_to([1, -1], shape), truth),
    }
    error = {name: abs(value-truth).mean(axis=1) for name, value in controls.items()}
    estimates_error = paired_intervals(groups, error, "correct")
    signs = gain_over_controls(groups, direction, "correct")
    directions = [int((truth[included, 0]*sign>0).sum()) for sign in (-1, 1)]
    good_space = "spatial_all_opportunities" in result and result["spatial_all_opportunities"]["primary_gain"]["displaced_gate"][1] > 0
    passed = calibrated and sufficient(groups, n, int(opportunity.sum())) and min(directions) >= 20 and good_space
    passed = passed and signs["interval"]["correct"][1] > .50 and min(
        signs["primary_gain"][name][1] for name in ("constant_negative_positive", "constant_positive_negative")) > 0
    passed = passed and min(numbers[1] for numbers in estimates_error["primary_gain"].values()) > 0
    result.update({"included": n, "included_by_take": {take: int((takes[included] == take).sum())
                                                      for take in np.unique(takes[included])},
                   "ordered_signs": directions, "mae_mps": estimates_error,
                   "joint_direction": signs, "passed": bool(passed)})
    return result, mask


def tangent_panel(takes, blocks, truth, estimates, shifted, opportunity, joint, calibrated):
    groups = group_indices(takes, blocks, opportunity & joint)
    needle = np.argmin(abs(truth), axis=1)
    index = np.arange(len(takes))

    def hit(prediction):
        small, large = prediction[index, needle], prediction[index, 1-needle]
        return (abs(small) <= .10) & (abs(large) >= .10) & (np.sign(large) == np.sign(truth[index, 1-needle]))

    actual_success = hit(estimates)
    initial = int(opportunity.sum())
    result = {"geometry_opportunities": initial, "blocks": len(groups), "passed": False,
              "wallclock_success": float(actual_success[opportunity].mean()) if initial else None}
    if not groups:
        return result, np.zeros(len(takes), dtype=bool), needle
    included = np.concatenate(list(groups.values()))
    counts = [int((needle[included] == i).sum()) for i in (0, 1)]
    stats = gain_over_controls(groups, {"correct": actual_success, "swapped": hit(estimates[:, ::-1]),
                                        "time_shifted": hit(shifted)}, "correct")
    passed = calibrated and sufficient(groups, len(included), initial) and min(counts) >= 20
    passed = passed and stats["interval"]["correct"][1] > .50 and stats["primary_gain"]["swapped"][1] > 0
    result.update({"included": len(included), "tangent_radar_counts": counts,
                   "tangent_abs_doppler_mps": float(np.mean(abs(estimates[included, needle[included]]))),
                   "other_abs_doppler_mps": float(np.mean(abs(estimates[included, 1-needle[included]]))),
                   "near_zero_fraction_conditional": float((abs(estimates[included, needle[included]]) <= .1).mean()),
                   "tangent_joint_success": stats, "passed": bool(passed)})
    return result, np.isin(index, included), needle


def finite_summary(values, quantiles=(.5, .9, 1.)):
    finite = values[np.isfinite(values)]
    return np.quantile(finite, quantiles).tolist() if len(finite) else None


def write_windows(takes, time, blocks, signal, category, name="windows"):
    path = OUT / (name+".csv")
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        labels = [f"{sensor}_{field}" for field in signal for sensor in SENSORS]
        writer.writerow(["take", "t_s", "block", *category, *labels])
        for i in range(len(time)):
            row = [time[i], blocks[i], *(int(values[i]) for values in category.values()),
                   *(value for col in signal.values() for value in col[i])]
            writer.writerow([takes[i], *(value if np.isfinite(value) else "" for value in row)])
    return sha256_file(path)


def present_still(mask, signal):
    data = {}
    for i, radar in enumerate(SENSORS):
        pred = signal["estimate"][:, i]
        use = mask & np.isfinite(pred)
        data[radar] = {"opportunities": int(mask.sum()), "with_scan": int((mask & np.isfinite(signal["scan_relative_s"][:, i])).sum()),
                       "with_readout": int(use.sum()), "exact_zero": int((use & (pred == 0)).sum()),
                       "near_zero": int((use & (abs(pred) <= .10)).sum()),
                       "absolute_doppler_mps": finite_summary(abs(pred[use]))}
    return data


def read_inputs():
    protocol = sha_document("protocol")
    addon = sha_document("controls_addendum")
    clock = sha_document("clock_addendum")
    ref_path, rf_path = OUT / "reference_acquisition.json", OUT / "rf_acquisition.json"
    reference = json.loads(ref_path.read_text(encoding="utf-8"))
    rf = json.loads(rf_path.read_text(encoding="utf-8"))
    refs, scan_paths = {}, {}
    for take in (CALIBRATION, *HELD, STILL):
        original = f"GROUND_TRUTH/{take}_ground_truth_gantry.csv"
        refs[take] = load_reference(file_path(reference["reference_files"]["GROUND_TRUTH.zip"]["members"][original]))
        files = {sensor: f"SENSORS_MEASUREMENTS_CSV/{sensor}/{take}/radar_scan.csv" for sensor in SENSORS}
        scan_paths[take] = {sensor: file_path(rf["members"][member]) for sensor, member in files.items()}
    return refs, scan_paths, {"protocol_sha256": protocol, "controls_addendum_sha256": addon, "clock_addendum_sha256": clock,
                              "reference_acquisition_sha256": sha256_file(ref_path), "rf_acquisition_sha256": sha256_file(rf_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--range-diagnostic", action="store_true")
    args = parser.parse_args()
    references, paths, provenance = read_inputs()
    prefix = "range_diagnostic_" if args.range_diagnostic else ""
    if args.range_diagnostic:
        provenance["range_diagnostic_sha256"] = sha_document("range_diagnostic")
    training = {sensor: read_scan_csv(path) for sensor, path in paths[CALIBRATION].items()}
    configurations = {sensor: calibration(training[sensor], references[CALIBRATION], origin, args.range_diagnostic)
                      for sensor, origin in SENSORS.items()}
    status = all(cfg["position_passed"] and cfg["doppler_passed"] for cfg in configurations.values())
    status &= len({cfg["doppler_sign"] for cfg in configurations.values()}) == 1
    info = {"passed": bool(status), "devices": configurations,
            "raw_input_diagnostics": {sensor: scans.diagnostics for sensor, scans in training.items()}}
    provenance["calibration_sha256"] = write_json(prefix+"calibration", info | provenance)

    clocks, dimensions, qa = [], [], {}
    for take in (*HELD, STILL):
        ref = references[take]
        if take == STILL and not np.allclose(ref.feet, ref.feet[0], rtol=0, atol=1e-6):
            raise ValueError("The prescribed stationary trial has distinct position endpoints")
        grid = np.arange(0, np.floor(ref.time[-1]/GRID_S)+1)*GRID_S
        clocks.append(grid)
        values, qa[take] = {}, {}
        for sensor, origin in SENSORS.items():
            scan = read_scan_csv(paths[take][sensor])
            values[sensor] = grid_data(scan, ref, grid, origin, configurations[sensor], take == STILL)
            qa[take][sensor] = scan.diagnostics
        first_sensor, second_sensor = SENSORS
        fields = {key: np.column_stack([values[first_sensor][key], values[second_sensor][key]])
                  for key in values[first_sensor]}
        dimensions.append((np.repeat(take, len(grid)), fields))
    takes = np.concatenate([take for take, _ in dimensions])
    time = np.concatenate(clocks)
    blocks = np.floor(time/5).astype(int)
    signal = {key: np.concatenate([item[key] for _, item in dimensions]) for key in dimensions[0][1]}
    truth, estimates, shifted = signal["reference"], signal["estimate"], signal["time_shift"]
    motion = (takes != STILL) & (signal["total_planar_mps"][:, 0] >= .18) & (abs(signal["vertical_mps"][:, 0]) <= .04)
    valid = np.isfinite(truth).all(axis=1)
    opposite = motion & valid & (np.prod(truth, axis=1) < 0) & (abs(truth) >= .10).all(axis=1)
    tangent = motion & valid & (abs(truth).min(axis=1) <= .04) & (abs(truth).max(axis=1) >= .12)
    joint = np.isfinite(estimates).all(axis=1) & np.isfinite(shifted).all(axis=1)
    tangent_result, tangent_kept, narrow = tangent_panel(takes, blocks, truth, estimates, shifted, tangent, joint, status)
    paired_result, paired_kept = opposite_panel(takes, blocks, truth, estimates, shifted, signal["sham"], opposite, joint, status)
    windows_sha = write_windows(takes, time, blocks, signal, {
        "opposite_opportunity": opposite, "opposite_included": paired_kept,
        "tangent_opportunity": tangent, "tangent_included": tangent_kept, "tangent_radar_index": np.where(tangent, narrow, -1)
    }, name=prefix+"windows")
    paired_difference = abs(signal["scan_relative_s"][:, 0]-signal["scan_relative_s"][:, 1])
    statistics = {
        **provenance, "windows_sha256": windows_sha, "calibration_passed": bool(status),
        "reference_clock_conflicts_relative_s": {take: ref.conflicts.tolist() for take, ref in references.items()},
        "clock_summary": {"matched_two_scans_dt_ms_p50_p90_max": finite_summary(paired_difference*1e3),
                          "ref_at_scan_minus_grid_abs_mps_p50_p90_max": finite_summary(abs(signal["actual_reference"]-truth))},
        "opposite_coverage": counting(takes, opposite, signal, estimates),
        "tangent_coverage": counting(takes, tangent, signal, estimates),
        "tangent_side_censoring": {
            sensor: counting(takes, tangent & (narrow == i), signal, estimates)["per_radar"][sensor] | {
                "observed_near_zero": int((tangent & (narrow == i) & (abs(estimates[:, i]) <= .10)).sum()),
                "observed_exact_zero": int((tangent & (narrow == i) & (estimates[:, i] == 0)).sum()),
                "observed_nonzero_above_0p1": int((tangent & (narrow == i) & (abs(estimates[:, i]) > .10)).sum()),
                "opportunities": int((tangent & (narrow == i)).sum())}
            for i, sensor in enumerate(SENSORS)},
        "opposite": paired_result, "tangent": tangent_result,
        "still": present_still((takes == STILL) & valid, signal),
        "opposite_diagnostic_gantry_vs_body_reference_abs_mps": finite_summary(abs(signal["gantry_reference"][opposite]-truth[opposite])),
        "tangent_diagnostic_ray_vs_actual_reference_abs_mps": finite_summary(abs(signal["ray_reference"][tangent]
                                                                                 -signal["actual_reference"][tangent])),
        "input_scan_quality": qa,
    }
    write_json(prefix+"results", statistics)
    print("calibration", status, {key: (cfg["yaw_degrees"], cfg["azimuth_sign"], cfg["doppler_sign"])
                                    for key, cfg in configurations.items()})
    for name in ("opposite", "tangent"):
        panel = statistics[name]
        print(name, "opportunities", panel["geometry_opportunities"], "blocks", panel["blocks"],
              "included", panel.get("included", 0), "passed", panel["passed"])


if __name__ == "__main__":
    main()
