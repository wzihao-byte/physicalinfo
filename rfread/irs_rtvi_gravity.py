"""Test whether radar geometry can supply a world-up direction for Doppler velocity."""

import argparse
import csv
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from .coloradar_motion import summary
from .empty_scene_calibration import interval
from .irs_rtvi_motion import clock_check, estimates, receive_reference, values_summary
from .operanet_observations import sha256_file
from .widar_fixed_term import RESULTS

OUT = RESULTS / "37"
UP = np.array([0., 0., 1.])
MIN_UP_Z = np.cos(np.deg2rad(55))
SEPARATE_PLANES_DOT = np.cos(np.deg2rad(25))
REASONS = ("accepted", "too_few_points", "no_supported_candidate", "failed_refinement", "competing_plane")


class Plane(NamedTuple):
    normal: np.ndarray
    height: float
    inliers: np.ndarray
    rms: float
    spread: float


def point_support_required(size):
    return max(6, int(np.ceil(.20*size)))


def plausible(normal, height):
    return (height >= .25) & (height <= 2.50) & (normal[..., 2] >= MIN_UP_Z)


def oriented(normal, anchor):
    height = -np.sum(normal*anchor, axis=-1)
    sign = np.where(height < 0, -1, 1)
    return normal*sign[..., None], abs(height)


@lru_cache(maxsize=64)
def triplets(size):
    return np.asarray(list(combinations(range(size), 3)), dtype=np.int32)


def evaluate_plane(points, normal, height, distances, required):
    mask = distances <= .12
    inliers = points[mask]
    if len(inliers) < required:
        return None
    rms = np.sqrt(np.mean(distances[mask]**2))
    if rms > .10:
        return None
    spread = np.linalg.svd(inliers-inliers.mean(axis=0), compute_uv=False)[1]/np.sqrt(len(inliers))
    if spread < .25:
        return None
    return Plane(normal, float(height), np.flatnonzero(mask), float(rms), float(spread))


def propose_floor(points, frame_index):
    if len(points) < 12:
        return None, 1
    indices = triplets(len(points))
    if len(indices) > 512:
        rng = np.random.default_rng([37019, frame_index])
        indices = indices[np.sort(rng.choice(len(indices), 512, replace=False))]
    a, b, c = np.moveaxis(points[indices], 1, 0)
    normals = np.cross(b-a, c-a)
    length = np.linalg.norm(normals, axis=1)
    good = length >= .03
    normals, height = oriented(normals[good]/length[good, None], a[good])
    good = plausible(normals, height)
    distances = abs(normals[good]@points.T + height[good, None])
    inliers = distances <= .12
    counts = inliers.sum(axis=1)
    required = point_support_required(len(points))
    valid = np.flatnonzero(counts >= required)
    if not len(valid):
        return None, 2
    mean_squared = np.sum((distances[valid]*inliers[valid])**2, axis=1)/counts[valid]
    order = valid[np.lexsort((valid, mean_squared, -counts[valid]))]
    seen, refined = set(), []
    for i in order:
        key = np.packbits(inliers[i]).tobytes()
        if key in seen:
            continue
        seen.add(key)
        subset = points[inliers[i]]
        centroid = subset.mean(axis=0)
        normal = np.linalg.svd(subset-centroid, full_matrices=False)[2][-1]
        normal, h = oriented(normal, centroid)
        if plausible(normal, h):
            candidate = evaluate_plane(points, normal, h, abs(points@normal+h), required)
            if candidate is not None:
                refined.append(candidate)
        if len(seen) >= 24:
            break
    if not refined:
        return None, 3
    refined.sort(key=lambda plane: (-len(plane.inliers), plane.rms))
    best = refined[0]
    if any(best.normal@other.normal <= SEPARATE_PLANES_DOT and len(other.inliers) >= len(best.inliers)-1
           for other in refined[1:]):
        return None, 4
    return best, 0


def check_horizontal_support(points, world_up):
    """Evaluate whether an externally vertical direction has planar RF support."""
    if len(points) < 12 or not np.isfinite(world_up).all():
        return None
    down = -(points@world_up)
    required = point_support_required(len(points))
    heights = np.unique(down[(down >= .25) & (down <= 2.50)])
    candidates = [evaluate_plane(points, world_up, height, abs(down-height), required) for height in heights]
    return min((plane for plane in candidates if plane is not None),
               key=lambda plane: (-len(plane.inliers), plane.rms), default=None)


def radar_world_origins(cache, times, by_radar, epoch):
    gt_time = (cache["gt_time_ns"].astype(np.int64)-epoch)/1e9
    position = np.column_stack([np.interp(times, gt_time, cache["gt_position_xyz"][:, col]) for col in range(3)])
    mount = Rotation.from_quat(cache["radar_to_imu_quaternion_xyzw"])
    world_from_imu = by_radar*mount.inv()
    return position+world_from_imu.apply(cache["radar_to_imu_translation_xyz"])


def geometry(cache, timed, reference_ok, by_radar, origins, true_up, plane_axes=np.ones(3)):
    columns = ("points", "status", "support", "height", "rms", "spread", "world_inlier_z_median", "world_inlier_z_span",
               "horizontal_support", "horizontal_height")
    data = {name: np.full(len(timed), np.nan) for name in columns}
    normals = np.full((len(timed), 3), np.nan)
    for i in np.flatnonzero(timed):
        a, b = cache["radar_offsets"][i:i+2]
        pts = cache["radar_xyz"][a:b].astype(float)
        distance = np.linalg.norm(pts, axis=1)
        pts = pts[(distance >= .35) & (distance <= 12)]
        data["points"][i] = len(pts)
        plane, status = propose_floor(pts*plane_axes, i)
        data["status"][i] = status
        if plane is not None:
            normals[i] = plane.normal*plane_axes
            for name, value in zip(("support", "height", "rms", "spread"),
                                   (len(plane.inliers), plane.height, plane.rms, plane.spread)):
                data[name][i] = value
            if reference_ok[i]:
                z = by_radar[i].apply(pts[plane.inliers])[:, 2] + origins[i, 2]
                data["world_inlier_z_median"][i] = np.median(z)
                data["world_inlier_z_span"][i] = np.ptp(z)
        horizontal = check_horizontal_support(pts, true_up[i]) if reference_ok[i] else None
        if horizontal is not None:
            data["horizontal_support"][i] = len(horizontal.inliers)
            data["horizontal_height"][i] = horizontal.height
    return normals, data


def time_swap(normals, times):
    matched = np.flatnonzero(np.isfinite(normals).all(axis=1))
    shifted = np.roll(matched, len(matched)//2)
    keep = abs(times[matched]-times[shifted]) >= 5
    swap = np.full_like(normals, np.nan)
    swap[matched[keep]] = normals[shifted[keep]]
    return swap


def angle(first, second):
    return np.rad2deg(np.arccos(np.clip(np.sum(first*second, axis=1), -1, 1)))


def ready_blocks(opportunities, common, blocks):
    keep = opportunities & common
    groups = [rows for b in np.unique(blocks[keep]) if len(rows := np.flatnonzero(keep & (blocks == b))) >= 5]
    accepted = np.zeros(len(opportunities), dtype=bool)
    if groups:
        accepted[np.concatenate(groups)] = True
    initial = int(opportunities.sum())
    info = {"opportunities": initial, "common_before_block_gate": int(keep.sum()),
            "included": int(accepted.sum()), "blocks": len(groups),
            "coverage_fraction": float(accepted.sum()/initial) if initial else 0., "passed": False}
    return groups, accepted, info


def block_summary(variables, groups, controls):
    draws = np.random.default_rng(37011).integers(len(groups), size=(10000, len(groups)))
    values = {name: np.array([col[indices].mean() for indices in groups]) for name, col in variables.items()}
    difference = {name: interval(values[name]-values["plane"], draws) for name in controls}
    return {name: interval(col, draws) for name, col in values.items()}, difference


def angle_panel(errors, opportunities, blocks, valid_reference):
    shared = np.isfinite(errors["plane"]) & np.isfinite(errors["shifted"])
    groups, accepted, info = ready_blocks(opportunities, shared, blocks)
    if groups:
        values, improvement = block_summary(errors, groups, ("fixed", "shifted"))
        passed = valid_reference and len(groups) >= 6 and info["coverage_fraction"] >= .30
        passed = passed and values["plane"][0] <= 15 and min(gain[1] for gain in improvement.values()) > 0
        info.update(mae_degrees=values, angle_gain_degrees=improvement, passed=bool(passed))
    return info, accepted


def speed_panel(values, reference, opportunities, blocks, valid_reference):
    shared = np.logical_and.reduce([np.isfinite(v) for v in values.values()])
    groups, accepted, info = ready_blocks(opportunities, shared, blocks)
    signs = [int((accepted & (reference*sign >= .15)).sum()) for sign in (-1, 1)]
    info["negative_positive"] = signs
    if groups:
        errors = {key: abs(val-reference) for key, val in values.items()}
        mae, improvement = block_summary(errors, groups, ("fixed", "shifted", "masked"))
        hits = {key: np.where(val == 0, .5, np.sign(val) == np.sign(reference)) for key, val in values.items()}
        sign_scores, _ = block_summary(hits, groups, ())
        passed = valid_reference and len(groups) >= 6 and info["coverage_fraction"] >= .30 and min(signs) >= 20
        passed = passed and sign_scores["plane"][1] > .50 and min(gain[1] for gain in improvement.values()) > 0
        info.update(mae_mps=mae, mae_gain_mps=improvement, sign_hit=sign_scores, passed=bool(passed))
    return info, accepted


def coverage(qualified, geometry_data):
    statuses = {reason: int((qualified & (geometry_data["status"] == index)).sum())
                for index, reason in enumerate(REASONS)}
    horizontal = np.isfinite(geometry_data["horizontal_support"])
    return {"frames": int(qualified.sum()), **statuses, "externally_horizontal_support": int((qualified & horizontal).sum()),
            "accepted_with_externally_horizontal_support": int((qualified & horizontal & (geometry_data["status"] == 0)).sum())}


def write_windows(time, blocks, categorical, vectors, scalar):
    path = OUT / "windows.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s", "block", *categorical, *scalar,
                         *(f"{key}_{axis}" for key in vectors for axis in ("x", "y", "z"))])
        for i in range(len(time)):
            row = [time[i], blocks[i], *(int(values[i]) for values in categorical.values()),
                   *(values[i] for values in scalar.values()), *(v for values in vectors.values() for v in values[i])]
            writer.writerow([v if np.isfinite(v) else "" for v in row])
    return sha256_file(path)


def write_json(name, data):
    path = OUT / (name + ".json")
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return sha256_file(path)


def read_cache():
    protocol_sha = sha256_file(OUT / "protocol.md")
    if protocol_sha != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol hash mismatch")
    audit = OUT / "acquisition.json"
    source = json.loads(audit.read_text(encoding="utf-8"))
    if source["sequence"] != "mocap_dark_fast":
        raise ValueError("Expected the frozen held sequence mocap_dark_fast")
    cache_path = Path(source["cache"]["path"])
    cache_sha = sha256_file(cache_path)
    if cache_sha != source["cache"]["sha256"]:
        raise ValueError("Acquired cache digest mismatch")
    with np.load(cache_path, allow_pickle=False) as loaded:
        cache = {key: loaded[key] for key in loaded.files}
    return cache, {"protocol_sha256": protocol_sha, "acquisition_sha256": sha256_file(audit), "cache_sha256": cache_sha}


def reversed_cone(cache, scan, timed, clock, provenance):
    time, _, world, rotations, _, _, _, qa = receive_reference(cache, scan, timed, clock)
    reference_ok = timed & np.isfinite(world).all(axis=1)
    true_up = rotations.inv().apply(np.tile(UP, (len(time), 1)))
    true_up[~reference_ok] = np.nan
    origins = radar_world_origins(cache, time, rotations, scan[0])
    # Rotate the coordinate representation by 180 degrees about x for the plane search only.
    normal, geom = geometry(cache, timed, reference_ok, rotations, origins, true_up, np.array([1., -1., -1.]))
    shifted = time_swap(normal, time)
    fixed = np.tile(-UP, (len(time), 1))
    estimates_by_axis, _, _, _, _ = estimates(cache, time, timed)
    raw_velocity = estimates_by_axis["xyz"]
    vectors = {"plane": normal, "fixed": fixed, "shifted": shifted}
    angles = {name: angle(axis, true_up) for name, axis in vectors.items()}
    speeds = {name: np.sum(raw_velocity*axis, axis=1)
              for name, axis in (vectors | {"reference_attitude": true_up}).items()}
    speeds["masked"] = np.zeros(len(time))
    blocks = np.floor(time/5).astype(int)
    motion = reference_ok & np.isfinite(raw_velocity).all(axis=1) & (abs(world[:, 2]) >= .15)
    tilt = angles["fixed"] >= 20
    results = {}
    for name, mask in (("all_tilts", reference_ok), ("tilt_from_minus_z_at_least_20", tilt)):
        a = angle_panel(angles, reference_ok & mask, blocks, False)[0]
        s = speed_panel(speeds, world[:, 2], motion & mask, blocks, False)[0]
        a.pop("passed")
        s.pop("passed")
        results[name] = {"angles": a, "speed": s}
    write_json("mount_diagnostic", provenance | {
        "diagnostic_plan_sha256": sha256_file(OUT / "mount_diagnostic.md"),
        "reference_passed": qa["reference_passed"], "quality": coverage(reference_ok, geom), **results,
    })
    print("Post-hoc reversed prior:", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reversed-cone-diagnostic", action="store_true")
    args = parser.parse_args()
    cache, provenance = read_cache()
    scan, timed, clock = clock_check(cache)
    if args.reversed_cone_diagnostic:
        reversed_cone(cache, scan, timed, clock, provenance)
        return
    time, ref_radar, ref_world, rotations, _, _, _, qa = receive_reference(cache, scan, timed, clock)
    provenance["reference_checks_sha256"] = write_json("reference_checks", provenance | qa)
    reference_ok = timed & np.isfinite(ref_world).all(axis=1)
    true_up = rotations.inv().apply(np.tile(UP, (len(time), 1)))
    true_up[~reference_ok] = np.nan
    origins = radar_world_origins(cache, time, rotations, scan[0])
    normals, geom = geometry(cache, timed, reference_ok, rotations, origins, true_up)
    shifted_up = time_swap(normals, time)
    fixed = np.tile(UP, (len(time), 1))
    tilt = angle(fixed, true_up)
    angles = {"plane": angle(normals, true_up), "fixed": tilt, "shifted": angle(shifted_up, true_up)}
    velocity, points, condition, _, _ = estimates(cache, time, timed)
    rf_motion = velocity["xyz"]
    speeds = {name: np.sum(normal*rf_motion, axis=1)
              for name, normal in (("plane", normals), ("fixed", fixed), ("shifted", shifted_up), ("reference_attitude", true_up))}
    speeds["masked"] = np.zeros(len(time))
    tilt_opportunity = reference_ok & (tilt >= 20)
    world_motion = reference_ok & (abs(ref_world[:, 2]) >= .15) & np.isfinite(rf_motion).all(axis=1)
    speed_opportunity = tilt_opportunity & world_motion
    blocks = np.floor(time/5).astype(int)
    a, angle_included = angle_panel(angles, tilt_opportunity, blocks, qa["reference_passed"])
    s, speed_included = speed_panel(speeds, ref_world[:, 2], speed_opportunity, blocks, qa["reference_passed"])
    replication = {name: velocity[name] for name in ("xyz", "masked", "doppler_shuffle", "time_swap")}
    radar_axis = summary(ref_radar, replication, timed & (abs(ref_radar[:, 2]) >= .15), blocks, 2, qa["reference_passed"])
    covered_world = reference_ok & np.isfinite(geom["world_inlier_z_median"])
    n_above = reference_ok & (tilt > 55)
    world_zs = geom["world_inlier_z_median"][covered_world]
    vectors = {"world_up_radar": true_up, "fitted_up": normals, "shifted_up": shifted_up,
               "reference_radar_v": ref_radar, "reference_world_v": ref_world, "fitted_radar_v": rf_motion,
               "shuffled_radar_v": velocity["doppler_shuffle"], "shifted_radar_v": velocity["time_swap"]}
    masks = {"sync": timed, "reference_ok": reference_ok, "angle_opportunity": tilt_opportunity,
             "speed_opportunity": speed_opportunity, "angle_included": angle_included, "speed_included": speed_included}
    scalar = geom | {"motion_points": points, "motion_condition": condition} | {
        f"angle_{key}_deg": col for key, col in angles.items()} | {f"v_world_z_{key}_mps": col for key, col in speeds.items()}
    report = provenance | {
        "world_vertical_claim_passed": bool(a["passed"] and s["passed"]),
        "windows_sha256": write_windows(time, blocks, masks, vectors, scalar),
        "quality": {"timed": coverage(timed, geom), "reference": coverage(reference_ok, geom),
                    "tilt_opportunity": coverage(tilt_opportunity, geom), "speed_opportunity": coverage(speed_opportunity, geom),
                    "tilt_over_55": coverage(n_above, geom), "all_tilt_motion": coverage(world_motion, geom),
                    "rf_velocity_valid_synchronized": int((timed & np.isfinite(rf_motion).all(axis=1)).sum()),
                    "tilt_to_world_up_deg": values_summary(tilt[reference_ok]),
                    "independent_world_z_sign_opportunities": [int((speed_opportunity & (ref_world[:, 2]*sign >= .15)).sum())
                                                               for sign in (-1, 1)],
                    "selected_plane_world_z_q10_q50_q90_m": np.quantile(world_zs, [.1, .5, .9]).tolist() if len(world_zs) else None,
                    "selected_inlier_z_span_m": values_summary(geom["world_inlier_z_span"][covered_world]),
                    "status_codes": dict(enumerate(REASONS))},
        "angle_tilted": a, "speed_tilted": s, "radar_axis_z_replication": radar_axis,
        "diagnostic_all_tilts_angle": angle_panel(angles, reference_ok, blocks, False)[0],
        "diagnostic_all_tilts_speed": speed_panel(speeds, ref_world[:, 2], world_motion, blocks, False)[0],
    }
    write_json("results", report)
    print("reference:", qa["reference_passed"], "plane coverage on tilt:", report["quality"]["tilt_opportunity"])
    for key in ("angle_tilted", "speed_tilted", "radar_axis_z_replication"):
        print(key, report[key])


if __name__ == "__main__":
    main()
