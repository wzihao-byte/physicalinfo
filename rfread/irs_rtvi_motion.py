"""Verify signed hand-held radar elevation velocity with optical-inertial poses."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .coloradar_motion import PoseTrack, describe, fit_motion, summary, velocity
from .operanet_observations import sha256_file
from .widar_fixed_term import RESULTS

OUT = RESULTS / "36"
METHODS = ("xyz", "xy", "masked", "elevation_shuffle", "doppler_shuffle", "time_swap")
WEB_LEVER = np.array([.06, .04, -.04])
WEB_QUAT_XYZW = np.array([.699462156, .714611909, .007341567, .005349194])


def values_summary(values):
    finite = values[np.isfinite(values)]
    return np.quantile(finite, [.5, .9, 1]).tolist() if len(finite) else None


def clock_check(cache):
    scan = cache["radar_header_ns"].astype(np.int64)
    trigger = cache["trigger_header_ns"].astype(np.int64)
    record = cache["radar_record_ns"].astype(np.int64)
    if len(scan) < 2 or not len(trigger) or (np.diff(scan) <= 0).any() or (np.diff(trigger) <= 0).any():
        raise ValueError("Expected separately monotonic and nonempty radar scan and trigger timestamps")
    right = np.searchsorted(trigger, scan)
    above = np.minimum(right, len(trigger)-1)
    below = np.maximum(right-1, 0)
    nearest = np.where(abs(trigger[below]-scan) <= abs(trigger[above]-scan), below, above)
    delta = trigger[nearest]-scan
    near = abs(delta) <= 2_000_000
    candidates = np.bincount(nearest[near], minlength=len(trigger))
    valid = near & (candidates[nearest] == 1)
    info = {
        "scan_messages": len(scan), "trigger_messages": len(trigger), "one_to_one_within_2ms": int(valid.sum()),
        "exact_trigger_header": int((valid & (delta == 0)).sum()),
        "fraction_synchronized": float(valid.mean()), "clock_passed": bool(valid.mean() >= .90),
        "scan_frame_id": np.unique(cache["radar_frame_id"]).tolist(),
        "trigger_frame_id": np.unique(cache["trigger_frame_id"]).tolist(),
        "scan_sample_interval_ms": values_summary(np.diff(scan)/1e6),
        "abs_scan_record_minus_header_ms": values_summary(abs(record-scan)/1e6),
        "abs_trigger_minus_scan_ms": values_summary(abs(delta)/1e6),
    }
    return scan, valid, info


def reference_for_mount(track, times, lever, imu_from_radar):
    radar_v, spin = velocity(track, times, np.zeros(3), imu_from_radar, lever)
    _, _, imu_to_world = track.sample(times)
    radar_to_world = imu_to_world*imu_from_radar
    return radar_v, spin, radar_to_world, radar_to_world.apply(radar_v)


def receive_reference(cache, scan, timed, clock):
    epoch = scan[0]
    times = (scan-epoch)/1e9
    gt_time = (cache["gt_time_ns"].astype(np.int64)-epoch)/1e9
    gt_velocity = cache["gt_velocity_xyz"]
    quat = cache["gt_quaternion_wxyz"][:, [1, 2, 3, 0]]
    track = PoseTrack(gt_time, cache["gt_position_xyz"], quat, .10)
    mount_quat = np.asarray(cache["radar_to_imu_quaternion_xyzw"], dtype=float)
    lever = cache["radar_to_imu_translation_xyz"]
    if abs(np.linalg.norm(mount_quat)-1) > .005 or not np.isfinite(lever).all():
        raise ValueError("Radar transform does not match an archived rigid transform")
    mount = Rotation.from_quat(mount_quat)
    ref, spin, radar_to_world, world = reference_for_mount(track, times, lever, mount)
    imu_speed, _ = velocity(track, times, np.zeros(3))
    _, _, imu_to_world = track.sample(times)
    derived = imu_to_world.apply(imu_speed)
    gt_order = np.argsort(gt_time, kind="stable")
    published = np.column_stack([np.interp(times, gt_time[gt_order], gt_velocity[gt_order, column])
                                 for column in range(3)])
    paired = timed & np.isfinite(derived).all(axis=1) & np.isfinite(published).all(axis=1)
    velocity_gap = values_summary(np.linalg.norm(derived[paired]-published[paired], axis=1))
    gt_passed = bool(paired.sum() >= 100 and velocity_gap[0] <= .15 and velocity_gap[1] <= .35)
    tilt_cosine = radar_to_world.as_matrix()[:, 2, 2]
    tilt_to_vertical = np.rad2deg(np.arccos(np.clip(abs(tilt_cosine), 0., 1.)))
    alternative_mount = Rotation.from_quat(WEB_QUAT_XYZW)
    alternatives = {
        "minus50ms": reference_for_mount(track, times-.05, lever, mount)[0],
        "plus50ms": reference_for_mount(track, times+.05, lever, mount)[0],
        "website_mount": reference_for_mount(track, times, WEB_LEVER, alternative_mount)[0],
    }
    alt_difference = abs(ref[:, 2]-alternatives["website_mount"][:, 2])
    good = timed & np.isfinite(ref).all(axis=1)
    info = clock | {
        "archive_mount_translation_m": lever.tolist(),
        "archive_mount_quat_xyzw": mount.as_quat().tolist(),
        "archive_mount_translation_norm_m": float(np.linalg.norm(lever)),
        "archive_mount_matrix_det": float(np.linalg.det(mount.as_matrix())),
        "website_mount_lever_difference_m": float(np.linalg.norm(lever-WEB_LEVER)),
        "website_mount_angle_difference_degrees": float(np.rad2deg((mount.inv()*alternative_mount).magnitude())),
        "website_mount_abs_reference_z_change_mps": values_summary(alt_difference[good]),
        "gt": track.qa, "published_vs_derived_velocity_mps": velocity_gap, "paired_imu_reference": int(paired.sum()),
        "gt_passed": gt_passed, "reference_passed": bool(gt_passed and clock["clock_passed"]),
        "timed_frames_with_reference": int(good.sum()),
        "reference_radar_z_negative_positive": [int((good & (sgn*ref[:, 2] >= .15)).sum()) for sgn in (-1, 1)],
        "tilt_to_world_vertical_line_degrees": values_summary(tilt_to_vertical[good]),
    }
    return times, ref, world, radar_to_world, spin, tilt_to_vertical, alternatives, info


def elevation_control(rays, rng):
    xy, z = rays[:, :2], rays[:, 2]
    basis, _ = np.linalg.qr(xy, mode="reduced")
    projection = basis@(basis.T@z)
    residual = z-projection
    residual_norm = np.linalg.norm(residual)
    for _ in range(3):
        mixed = rng.permutation(residual)
        mixed -= basis@(basis.T@mixed)
        length = np.linalg.norm(mixed)
        if length <= 1e-12:
            continue
        mixed *= residual_norm/length
        if np.linalg.norm(mixed-residual) > 1e-10:
            return np.column_stack((xy, projection+mixed)), residual_norm/np.sqrt(len(z))
    return None, residual_norm/np.sqrt(len(z))


def estimates(cache, times, timed):
    offsets = cache["radar_offsets"]
    xyz = cache["radar_xyz"]
    doppler = cache["radar_doppler"]
    predictions = {name: np.full((len(times), 3), np.nan) for name in METHODS}
    counts = np.zeros(len(times), dtype=int)
    condition = np.full(len(times), np.nan)
    elevation_rms = np.full(len(times), np.nan)
    gram_difference = np.full(len(times), np.nan)
    doppler_rng = np.random.default_rng(36019)
    elevation_rng = np.random.default_rng(36021)
    for i in np.flatnonzero(timed):
        frame = slice(offsets[i], offsets[i+1])
        points = xyz[frame].astype(float)
        response = -doppler[frame].astype(float)
        distance = np.linalg.norm(points, axis=1)
        keep = (distance >= .35) & (distance <= 12) & np.isfinite(response)
        counts[i] = keep.sum()
        if counts[i] < 12:
            continue
        rays = points[keep]/distance[keep, None]
        response = response[keep]
        condition[i] = np.linalg.cond(rays)
        if condition[i] > 25:
            continue
        predictions["xyz"][i] = fit_motion(rays, response, 6)
        predictions["xy"][i] = [*fit_motion(rays[:, :2], response, 6), 0.]
        predictions["masked"][i] = 0
        predictions["doppler_shuffle"][i] = fit_motion(rays, doppler_rng.permutation(response), 6)
        shuffled, elevation_rms[i] = elevation_control(rays, elevation_rng)
        if shuffled is not None:
            gram_difference[i] = abs((shuffled.T@shuffled)-(rays.T@rays)).max()
            predictions["elevation_shuffle"][i] = fit_motion(shuffled, response, 6)
    fitted = np.flatnonzero(np.isfinite(predictions["xyz"]).all(axis=1))
    shifted = np.roll(fitted, len(fitted)//2)
    joint = abs(times[fitted]-times[shifted]) >= 5
    predictions["time_swap"][fitted[joint]] = predictions["xyz"][shifted[joint]]
    return predictions, counts, condition, elevation_rms, gram_difference


def write_windows(times, timed, blocks, ref, world, spin, tilt, predictions, points, condition, leverage, gram):
    path = OUT / "windows.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["t_s", "block", "sync", "points", "condition_xyz", "elevation_residual_rms", "gram_max_abs_diff",
                         "rotation_radps", "tilt_to_vertical_line_deg",
                         *(f"{name}_{component}" for name in ("reference", "world_reference", *METHODS)
                           for component in ("x", "y", "z"))])
        for i in range(len(times)):
            row = [times[i], blocks[i], int(timed[i]), points[i], condition[i], leverage[i], gram[i],
                   spin[i], tilt[i], *ref[i], *world[i], *(v for name in METHODS for v in predictions[name][i])]
            writer.writerow([v if np.isfinite(v) else "" for v in row])
    return sha256_file(path)


def write_json(name, data):
    path = OUT / (name+".json")
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return sha256_file(path)


def protocol_hash():
    digest = sha256_file(OUT / "protocol.md")
    if digest != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol hash mismatch")
    return digest


def masks_for_motion(ref, world, tilt, timed):
    vertical = timed & (abs(ref[:, 2]) >= .15)
    lateral = timed & (abs(ref[:, 0]) >= .15) & (abs(ref[:, 2]) <= .15)
    world_vertical = timed & (abs(world[:, 2]) >= .15) & (tilt <= 25)
    return vertical, lateral, world_vertical


def score(cache, times, timed, ref, world, rotations, spin, tilt, alternatives, qa, provenance):
    predictions, points, condition, elevation_rms, gram = estimates(cache, times, timed)
    blocks = np.floor(times/5).astype(int)
    vertical, lateral, world_vertical = masks_for_motion(ref, world, tilt, timed)
    passed = qa["reference_passed"]
    local_z = summary(ref, predictions, vertical, blocks, 2, passed)
    lateral_methods = {name: predictions[name] for name in ("xyz", "masked", "doppler_shuffle", "time_swap")}
    local_x = summary(ref, lateral_methods, lateral, blocks, 0, passed)
    transformed = {name: rotations.apply(v) for name, v in predictions.items()}
    world_z = summary(world, transformed, world_vertical, blocks, 2, passed and local_z["passed"])
    sensitivity = {"nominal": describe(ref, predictions["xyz"], vertical.copy())}
    sensitivity.update({name: describe(alt, predictions["xyz"], vertical.copy()) for name, alt in alternatives.items()})
    groups_by_spin = {name: describe(ref, predictions["xyz"], vertical & mask)
                      for name, mask in (("below_0p3", spin < .30), ("at_least_0p3", spin >= .30))}
    world_ground_leak = np.linalg.norm(predictions["xy"][:, :2], axis=1)*np.sin(np.deg2rad(tilt))
    info = {
        **provenance,
        "windows_sha256": write_windows(times, timed, blocks, ref, world, spin, tilt, predictions, points,
                                        condition, elevation_rms, gram),
        "coverage": {"qualifying_points": int((points >= 12).sum()), "condition_at_most_25": int((condition <= 25).sum()),
                     "reference_motion_opportunities": int(vertical.sum()),
                     "points_count_among_synchronized": values_summary(points[timed]),
                     "condition_after_point_gate": values_summary(condition),
                     "elevation_residual_rms": values_summary(elevation_rms),
                     "elevation_sham_gram_difference": values_summary(gram)},
        "radar_z": local_z, "radar_x": local_x, "near_level_world_z": world_z,
        "near_level_world_horizontal_leakage_bound_mps": values_summary(world_ground_leak[world_vertical]),
        "vertical_sensitivity_full_xyz_error": sensitivity, "vertical_rotation_strata_xyz_error": groups_by_spin,
    }
    write_json("results", info)
    for name, panel in (("radar z", local_z), ("radar x", local_x), ("near-level world z", world_z)):
        print(name, panel["passed"], panel["eligible_frames"], panel.get("mae_mps"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    protocol = protocol_hash()
    acquisition_path = OUT / "acquisition.json"
    source = json.loads(acquisition_path.read_text(encoding="utf-8"))
    cache_info = source["cache"]
    path = Path(cache_info["path"])
    if sha256_file(path) != cache_info["sha256"]:
        raise ValueError("Acquired cache digest mismatch")
    with np.load(path, allow_pickle=False) as loaded:
        cache = {name: loaded[name] for name in loaded.files
                 if not args.reference_only or name not in ("radar_xyz", "radar_doppler", "radar_snr_db", "radar_noise_db")}
    scan, timed, clock = clock_check(cache)
    times, ref, world, rotations, spin, tilt, alternatives, qa = receive_reference(cache, scan, timed, clock)
    provenance = {"protocol_sha256": protocol, "acquisition_sha256": sha256_file(acquisition_path),
                  "cache_sha256": cache_info["sha256"]}
    reference_sha = write_json("reference_checks", provenance | qa)
    print("clock:", qa["one_to_one_within_2ms"], "reference:", qa["reference_passed"],
          qa["published_vs_derived_velocity_mps"], "sign coverage:", qa["reference_radar_z_negative_positive"])
    if not args.reference_only:
        score(cache, times, timed, ref, world, rotations, spin, tilt, alternatives, qa,
              provenance | {"reference_checks_sha256": reference_sha})


if __name__ == "__main__":
    main()
