"""Test handheld radar translation against Vicon, with reference-only registration."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .empty_scene_calibration import interval
from .operanet_observations import sha256_file
from .widar_fixed_term import RESULTS

OUT = RESULTS / "34"
METHODS = ("xy", "forward", "masked", "xy_shuffle", "xy_swap", "xy_ols", "xyz", "xyz_shuffle", "xyz_swap")
SIDE_AXIS, FORWARD_AXIS, VERTICAL_AXIS = 0, 1, 2
WINDOW_HALF_S = .15


class PoseTrack:
    """Unique timestamp, linear position, and spherical orientation interpolation."""

    def __init__(self, seconds, xyz, quaternion, max_gap):
        finite = np.isfinite(xyz).all(axis=1) & np.isfinite(quaternion).all(axis=1)
        finite &= np.linalg.norm(quaternion, axis=1) > 0
        raw_seconds, xyz, quat = seconds[finite], xyz[finite], quaternion[finite]
        unique, first, inverse = np.unique(raw_seconds, return_index=True, return_inverse=True)
        if len(unique) < 3:
            raise ValueError("Incomplete pose stream")
        same_position = np.linalg.norm(xyz - xyz[first][inverse], axis=1) <= 1e-8
        unit_quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
        same_orientation = abs(np.sum(unit_quat * unit_quat[first][inverse], axis=1)) >= 1 - 1e-10
        conflicting = np.unique(inverse[~(same_position & same_orientation)])
        keep = ~np.isin(np.arange(len(first)), conflicting)
        self.time = unique[keep]
        self.xyz = xyz[first[keep]]
        self.rotation = Rotation.from_quat(unit_quat[first[keep]])
        self.slerp = Slerp(self.time, self.rotation)
        self.max_gap = max_gap
        self.qa = {"raw": len(seconds), "unique_finite_times": len(unique), "valid_unique": int(keep.sum()),
                   "duplicate_finite_rows": len(raw_seconds) - len(unique),
                   "conflicting_duplicate_times": len(conflicting),
                   "first_s": float(self.time[0]), "last_s": float(self.time[-1]),
                   "median_dt_s": float(np.median(np.diff(self.time)))}

    def sample(self, time):
        right = np.searchsorted(self.time, time, side="right")
        bracket = np.clip(right, 1, len(self.time)-1)
        dt = self.time[bracket] - self.time[bracket-1]
        valid = (right > 0) & (right < len(self.time)) & (dt <= self.max_gap)
        inside = np.clip(time, self.time[0], self.time[-1])
        frac = (inside - self.time[bracket-1]) / dt
        pos = self.xyz[bracket-1] + frac[:, None] * (self.xyz[bracket] - self.xyz[bracket-1])
        return valid, pos, self.slerp(inside)


def fit_registration(vicon, lidar, origin):
    times = np.arange(origin+.20, origin+19.5, .20)
    ok_v, pos_v, rot_v = vicon.sample(times)
    ok_l, pos_l, rot_l = lidar.sample(times)
    next_v, _, rnext_v = vicon.sample(times+.50)
    next_l, _, rnext_l = lidar.sample(times+.50)
    local_v = (rot_v.inv() * rnext_v).as_rotvec()
    local_l = (rot_l.inv() * rnext_l).as_rotvec()
    moves = ok_v & ok_l & next_v & next_l
    moves &= (np.linalg.norm(local_v, axis=1) >= .03) & (np.linalg.norm(local_l, axis=1) >= .03)
    quality = {"rotation_pairs": int(moves.sum()), "fitted": False}
    r_identity, t_zero = Rotation.identity(), np.zeros(3)
    if moves.sum() < 20:
        return r_identity, t_zero, r_identity, quality
    singular = np.linalg.svd(local_l[moves], compute_uv=False)
    quality["relative_rotation_singular_ratio"] = float(singular[-1]/singular[0])
    if quality["relative_rotation_singular_ratio"] < .03:
        return r_identity, t_zero, r_identity, quality
    body, rms = Rotation.align_vectors(local_v[moves], local_l[moves])
    finite = ok_v & ok_l
    lio_to_vicon_world = (rot_v[finite] * body * rot_l[finite].inv()).mean()
    r = rot_v[finite].as_matrix()
    system = np.concatenate((r, np.broadcast_to(-np.eye(3), r.shape)), axis=2).reshape(-1, 6)
    target = (lio_to_vicon_world.apply(pos_l[finite]) - pos_v[finite]).ravel()
    estimate = np.linalg.lstsq(system, target, rcond=None)[0]
    lever = estimate[:3]
    quality |= {"relative_rotation_rss_rad": float(rms), "lever_design_condition": float(np.linalg.cond(system)),
                "lever_norm_m": float(np.linalg.norm(lever)),
                "base_to_vicon_marker_quat_xyzw": body.as_quat().tolist(),
                "base_origin_in_vicon_marker_m": lever.tolist(),
                "lio_world_to_vicon_world_quat_xyzw": lio_to_vicon_world.as_quat().tolist(),
                "lio_world_origin_in_vicon_world_m": estimate[3:].tolist()}
    quality["fitted"] = quality["lever_design_condition"] <= 100 and quality["lever_norm_m"] <= .50
    return body, lever, lio_to_vicon_world, quality


def velocity(track, center, radar_lever, body=Rotation.identity(), origin=np.zeros(3)):
    """Returned velocities are at the radar origin, expressed in rig axes."""
    mid_ok, _, mid = track.sample(center)
    left_ok, left_pos, left_rot = track.sample(center-WINDOW_HALF_S)
    right_ok, right_pos, right_rot = track.sample(center+WINDOW_HALF_S)
    local_lever = origin + body.apply(radar_lever)
    before = left_pos + left_rot.apply(local_lever)
    after = right_pos + right_rot.apply(local_lever)
    local = (mid * body).inv().apply((after-before)/(2*WINDOW_HALF_S))
    spin = (left_rot.inv()*right_rot).magnitude()/(2*WINDOW_HALF_S)
    valid = mid_ok & left_ok & right_ok
    local[~valid] = np.nan
    spin[~valid] = np.nan
    return local, spin


def reference(cache, times, epoch, radar_lever):
    offset = lambda stamp: (stamp.astype(np.int64)-epoch)/1e9
    mocap = PoseTrack(offset(cache["mocap_time_ns"]), cache["mocap_xyz"], cache["mocap_quat_xyzw"], .10)
    lio = PoseTrack(offset(cache["ground_truth_time_ns"]), cache["ground_truth_xyz"],
                    cache["ground_truth_quat_xyzw"], .25)
    origin = max(mocap.time[0], lio.time[0])
    end_source = origin+20
    body, lever, align, qa = fit_registration(mocap, lio, origin)
    test = times >= end_source
    mocap_v, spin = velocity(mocap, times, radar_lever, body, lever)
    lio_v, _ = velocity(lio, times, radar_lever)
    naive, _ = velocity(mocap, times, radar_lever)
    vro, _, vrot = mocap.sample(times)
    lro, _, lrot = lio.sample(times)
    comparable = test & vro & lro & np.isfinite(mocap_v).all(axis=1) & np.isfinite(lio_v).all(axis=1)
    delta = np.linalg.norm(mocap_v[comparable] - lio_v[comparable], axis=1)
    naive_delta = np.linalg.norm(naive[comparable] - lio_v[comparable], axis=1)
    angular = np.rad2deg(((vrot[comparable]*body).inv()*(align*lrot[comparable])).magnitude())
    qa.update(calibration_start_s=float(origin), calibration_end_s=float(end_source),
              test_reference_frames=int(comparable.sum()), mocap=mocap.qa, lidar_inertial=lio.qa,
              velocity_disagreement_p50_p90=(np.quantile(delta, [.5, .9]).tolist() if len(delta) else None),
              direct_assumption_disagreement_p50_p90=(np.quantile(naive_delta, [.5, .9]).tolist() if len(delta) else None),
              held_orientation_error_deg_p50_p90=(np.quantile(angular, [.5, .9]).tolist() if len(delta) else None))
    limits = qa["fitted"] and len(delta) >= 100
    qa["reference_passed"] = bool(limits and np.median(delta) <= .15 and np.quantile(delta, .9) <= .35
                                  and np.median(angular) <= 5 and np.quantile(angular, .9) <= 12)
    earlier, _ = velocity(mocap, times - .08, radar_lever, body, lever)
    later, _ = velocity(mocap, times + .08, radar_lever, body, lever)
    return mocap_v, spin, earlier, later, test, qa


def fit_motion(matrix, raw, iterations):
    weights = np.ones(len(raw))
    for i in range(iterations+1):
        root = np.sqrt(weights)
        beta = np.linalg.lstsq(matrix*root[:, None], raw*root, rcond=None)[0]
        if i < iterations:
            weights = .15/np.maximum(.15, abs(raw-matrix@beta))
    return beta


def estimates(cache, times, body_from_radar, test):
    point_offsets = cache["radar_offsets"]
    xyz = cache["radar_xyz"]
    doppler = cache["radar_doppler_mps"]
    results = {name: np.full((len(times), 3), np.nan) for name in METHODS}
    condition = np.full((len(times), 2), np.nan)
    counts = np.zeros(len(times), dtype=int)
    rng = np.random.default_rng(34019)
    for i in np.flatnonzero(test):
        sl = slice(point_offsets[i], point_offsets[i+1])
        point, rate = xyz[sl], doppler[sl]
        distance = np.linalg.norm(point, axis=1)
        use = (distance >= .35) & (distance <= 12) & np.isfinite(rate)
        counts[i] = use.sum()
        if counts[i] < 12:
            continue
        rays = body_from_radar.apply(point[use] / distance[use, None])
        raw = -rate[use].astype(float)
        permuted = rng.permutation(raw)
        for part, size, names in ((0, 2, ("xy", "xy_shuffle")), (1, 3, ("xyz", "xyz_shuffle"))):
            matrix = rays[:, :size]
            condition[i, part] = np.linalg.cond(matrix)
            if condition[i, part] > 25:
                continue
            for name, response in zip(names, (raw, permuted)):
                results[name][i, :size] = fit_motion(matrix, response, 6)
                results[name][i, size:] = 0
            if size == 2:
                results["xy_ols"][i] = [*fit_motion(matrix, raw, 0), 0.]
                results["forward"][i] = [0., fit_motion(matrix[:, FORWARD_AXIS:FORWARD_AXIS+1], raw, 6)[0], 0.]
                results["masked"][i] = 0
    for name in ("xy", "xyz"):
        good = np.flatnonzero(np.isfinite(results[name]).all(axis=1))
        displaced = np.roll(good, len(good)//2)
        keep = abs(times[good]-times[displaced]) >= 5
        results[name+"_swap"][good[keep]] = results[name][displaced[keep]]
    return results, counts, condition


def summary(ref, estimates_by_name, use, blocks, axis, absolute_gate):
    masks = use & np.isfinite(ref[:, axis])
    for val in estimates_by_name.values():
        masks &= np.isfinite(val[:, axis])
    groups = [mask for block in np.unique(blocks[masks])
              if (mask := masks & (blocks == block)).sum() >= 5]
    eligible_mask = np.any(groups, axis=0) if groups else np.zeros(len(ref), dtype=bool)
    signs = [int((eligible_mask & (sign*ref[:, axis] >= .15)).sum()) for sign in (-1, 1)]
    result = {"candidate_frames": int(masks.sum()), "eligible_frames": int(eligible_mask.sum()),
              "blocks": len(groups), "negative_positive": signs, "passed": False}
    if not groups:
        return result
    draws = np.random.default_rng(34091).integers(len(groups), size=(10000, len(groups)))
    error, hits = {}, {}
    for name, prediction in estimates_by_name.items():
        error[name] = np.array([abs(prediction[group, axis] - ref[group, axis]).mean() for group in groups])
        vote = np.where(prediction[:, axis] == 0, .5, np.sign(prediction[:, axis]) == np.sign(ref[:, axis]))
        hits[name] = np.array([vote[group].mean() for group in groups])
    primary = next(iter(estimates_by_name))
    improvement = {key: interval(values-error[primary], draws) for key, values in error.items() if key != primary}
    intervals = {key: interval(array, draws) for key, array in hits.items()}
    passed = absolute_gate and len(groups) >= 6 and min(signs) >= 20 and intervals[primary][1] > .50
    passed = passed and min(improvement[name][1] for name in improvement) > 0
    return result | {"mae_mps": {k: interval(v, draws) for k, v in error.items()}, "sign_hit": intervals,
                     "mae_gain_mps": improvement, "passed": bool(passed)}


def describe(ref, pred, select):
    select &= np.isfinite(ref).all(axis=1) & np.isfinite(pred).all(axis=1)
    return {"frames": int(select.sum()), "mae_xyz_mps": abs(ref[select]-pred[select]).mean(axis=0).tolist()
            if select.any() else None}


def write_windows(times, test, ref, ref_before, ref_after, spin, points, condition, predictions, blocks):
    path = OUT / "windows.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["t_s", "block", "heldout", "points", "condition_xy", "condition_xyz", "rotation_radps",
                         *(f"{name}_{axis}" for name in ("reference", "ref_minus80ms", "ref_plus80ms", *METHODS)
                           for axis in ("x", "y", "z"))])
        for i in range(len(times)):
            row = [times[i], blocks[i], int(test[i]), points[i], *condition[i], spin[i], *ref[i],
                   *ref_before[i], *ref_after[i], *(value for key in METHODS for value in predictions[key][i])]
            writer.writerow([v if np.isfinite(v) else "" for v in row])
    return sha256_file(path)


def check_document(name):
    digest = sha256_file(OUT / f"{name}.md")
    if digest != (OUT / f"{name}.sha256").read_text(encoding="ascii").strip():
        raise ValueError(f"{name} digest mismatch")
    return digest


def main():
    protocol = check_document("protocol")
    addendum = check_document("coordinate_addendum")
    acquisition = OUT / "acquisition.json"
    source = json.loads(acquisition.read_text(encoding="utf-8"))
    cache_info = source["cache"]
    path = Path(cache_info["path"])
    if sha256_file(path) != cache_info["sha256"]:
        raise ValueError("Acquired cache digest mismatch")
    with np.load(path) as loaded:
        cache = {name: loaded[name] for name in loaded.files}
    epoch = int(cache["radar_time_ns"].min())
    times = (cache["radar_time_ns"].astype(np.int64)-epoch)/1e9
    if (np.diff(times) <= 0).any() or set(cache["radar_frame"]) != {"base_radar_link"}:
        raise ValueError("Expected one sorted stream of base_radar_link scans")
    if not (np.all(cache["radar_pose_xyz"] == (0, 0, 0)) and np.all(cache["radar_pose_quat_xyzw"] == (0, 0, 0, 1))):
        raise ValueError("Native radar points must use the published static sensor frame")
    tf = (cache["tf_parent"] == "base") & (cache["tf_child"] == "base_radar_link")
    if not tf.any():
        raise ValueError("Published radar-to-rig transform missing")
    radar_lever = cache["tf_xyz"][tf][0]
    body_from_radar = Rotation.from_quat(cache["tf_quat_xyzw"][tf][0])
    np.testing.assert_allclose(cache["tf_xyz"][tf] - radar_lever, 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose((body_from_radar.inv() * Rotation.from_quat(cache["tf_quat_xyzw"][tf])).magnitude(),
                               0, rtol=0, atol=1e-12)
    ref, spin, ref_before, ref_after, test, qa = reference(cache, times, epoch, radar_lever)
    check_path = OUT / "reference_calibration.json"
    check_path.write_text(json.dumps(qa, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    predictions, points, rank = estimates(cache, times, body_from_radar, test)
    blocks = np.floor(times/5).astype(int)
    lateral = test & (abs(ref[:, SIDE_AXIS]) >= .15) & (abs(ref[:, VERTICAL_AXIS]) <= .15)
    vertical = test & (abs(ref[:, VERTICAL_AXIS]) >= .15)
    main = summary(ref, {k: predictions[k] for k in ("xy", "forward", "masked", "xy_shuffle", "xy_swap")},
                   lateral, blocks, SIDE_AXIS, qa["reference_passed"])
    vert = summary(ref, {k: predictions[k] for k in ("xyz", "masked", "xyz_shuffle", "xyz_swap")},
                   vertical, blocks, VERTICAL_AXIS, qa["reference_passed"])
    overlap = lateral & np.isfinite(predictions["xyz"]).all(axis=1)
    omega_low, omega_high = (test & (spin < .15), test & (spin >= .15))
    speed_ref = np.linalg.norm(ref, axis=1)
    speed = np.linalg.norm(predictions["xyz"], axis=1)
    good = omega_low & np.isfinite(speed_ref) & np.isfinite(speed)
    result = {
        "protocol_sha256": protocol, "coordinate_addendum_sha256": addendum,
        "cache_sha256": cache_info["sha256"], "acquisition_sha256": sha256_file(acquisition),
        "reference_calibration_sha256": sha256_file(check_path),
        "windows_sha256": write_windows(times, test, ref, ref_before, ref_after, spin, points, rank, predictions, blocks),
        "radar_frames": len(times), "test_frames": int(test.sum()),
        "mount_xyz_m": radar_lever.tolist(), "mount_quaternion_xyzw": body_from_radar.as_quat().tolist(),
        "coverage": {"at_least_12_points": int((test & (points >= 12)).sum()),
                     "good_horizontal_condition": int((rank[:, 0] <= 25).sum()),
                     "good_spatial_condition": int((rank[:, 1] <= 25).sum())},
        "lateral": main, "vertical": vert,
        "rank_shared_xy_error_xyz": {k: describe(ref, predictions[k], overlap.copy()) for k in ("xy", "xyz", "xy_ols")},
        "rotation_strata": {k: describe(ref, predictions["xy"], mask.copy())
                            for k, mask in (("low", omega_low), ("high", omega_high))},
        "low_rotation_speed_magnitude": {"frames": int(good.sum()),
                                         "xyz_mae_mps": float(abs(speed[good]-speed_ref[good]).mean()) if good.any() else None,
                                         "zero_mae_mps": float(speed_ref[good].mean()) if good.any() else None},
        "timing_80ms_diagnostic_xy": {name: describe(alternate, predictions["xy"], lateral.copy())
                                     for name, alternate in (("minus", ref_before), ("nominal", ref), ("plus", ref_after))},
    }
    (OUT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("reference", qa["reference_passed"], qa["velocity_disagreement_p50_p90"],
          qa["held_orientation_error_deg_p50_p90"])
    for name, panel in (("lateral", main), ("vertical", vert)):
        print(name, panel["passed"], panel["eligible_frames"], panel.get("mae_mps"))


if __name__ == "__main__":
    main()
