"""Screen laser-only surface opportunities before evaluating ColoRadar point clouds."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .coloradar_acquire import file_sha256
from .coloradar_motion import PoseTrack
from .widar_fixed_term import RESULTS

OUT = RESULTS / "41"
CACHE = Path("D:/datasets/ColoRadar/round41")
SENSORS = ("single", "cascade")
FRAMES = {"single": "base_radar_link", "cascade": "cascade_link", "lidar": "os1_lidar"}
HALF_THICKNESS = .18
PATCH_RADIUS = .33
CONTROL_OFFSET = .45
PATCH_STEP = .70
AZIMUTH_LIMIT = 50.
ELEVATION_LIMIT = 22.5
RANGE_LIMITS = (1.5, 8.)
NS_PER_S = 1_000_000_000


@dataclass
class Plane:
    normal: np.ndarray
    height: float
    support: np.ndarray


def closest(source, target):
    """Return nearest sorted timestamp indices, earlier on ties."""
    upper = np.clip(np.searchsorted(source, target), 1, len(source) - 1)
    earlier = target - source[upper - 1] <= source[upper] - target
    return upper - earlier


def triads(laser_time, single_time, cascade_time):
    laser_index = closest(laser_time, cascade_time)
    single_index = closest(single_time, cascade_time)
    stamp = np.column_stack([laser_time[laser_index], single_time[single_index], cascade_time])
    keep = np.ptp(stamp, axis=1) <= 40_000_000
    for index in (laser_index, single_index):
        if len(np.unique(index[keep])) != keep.sum():
            raise ValueError("A common-scan timestamp match reuses a scan.")
    return stamp[keep], np.column_stack([laser_index, single_index, np.arange(len(cascade_time))])[keep]


def fixed_extrinsics(laser):
    extrinsics = {}
    for name, child in FRAMES.items():
        use = (laser["tf_parent"] == "base") & (laser["tf_child"] == child)
        xyz = np.unique(laser["tf_xyz"][use], axis=0)
        quat = np.unique(laser["tf_quat_xyzw"][use], axis=0)
        if len(xyz) != 1 or len(quat) != 1:
            raise ValueError(f"Missing or changing calibrated transform for {child}.")
        extrinsics[name] = (xyz[0], Rotation.from_quat(quat[0]))
    return extrinsics


def pose_tracks(laser, epoch, calibration):
    def track(prefix, gap):
        times = (laser[f"{prefix}_time_ns"].astype(np.int64) - epoch) / NS_PER_S
        return PoseTrack(times, laser[f"{prefix}_xyz"], laser[f"{prefix}_quat_xyzw"], gap)

    optical = track("mocap", .10)
    lio = track("ground_truth", .25)
    body = Rotation.from_quat(calibration["base_to_vicon_marker_quat_xyzw"])
    lever = np.asarray(calibration["base_origin_in_vicon_marker_m"])
    aligned_lio = Rotation.from_quat(calibration["lio_world_to_vicon_world_quat_xyzw"])
    return optical, lio, body, lever, aligned_lio


def get_laser(cloud, offsets, index, extrinsic, position, rotation, max_range):
    point = cloud[offsets[index]:offsets[index + 1]].astype(float)
    valid = np.isfinite(point).all(axis=1)
    radius = np.linalg.norm(point, axis=1)
    valid &= (radius >= .35) & (radius <= max_range)
    lever, mount = extrinsic
    return rotation.apply(mount.apply(point[valid]) + lever) + position


def subsample_voxels(points, step):
    cell = np.floor(points / step).astype(np.int64) + 1024
    if np.any((cell < 0) | (cell >= 2048)):
        raise ValueError("Laser points exceed the voxel index range.")
    code = (cell[:, 0] << 22) | (cell[:, 1] << 11) | cell[:, 2]
    _, first = np.unique(code, return_index=True)
    return points[first]


def refine_plane(point, initial_normal, initial_height, floor):
    normal, height = initial_normal, initial_height
    for width in (.15, .095):
        support = point[np.abs(np.einsum("ij,j->i", point, normal) - height) <= width]
        if len(support) < 60:
            return None
        center = support.mean(axis=0)
        scatter = (support - center).T @ (support - center)
        values, vectors = np.linalg.eigh(scatter)
        if np.sqrt(values[1] / len(support)) < .28:
            return None
        normal = vectors[:, 0] * np.sign(vectors[:, 0] @ initial_normal)
        height = normal @ center
    normal_z = normal[2] if floor else abs(normal[2])
    if (floor and normal_z < np.cos(np.deg2rad(6))) or (
            not floor and normal_z > np.sin(np.deg2rad(7))):
        return None
    if floor and not (-2.2 <= height <= -.45):
        return None
    if not floor and np.ptp(np.quantile(support[:, 2], [.1, .9])) < .65:
        return None
    keep = np.abs(np.einsum("ij,j->i", point, normal) - height) <= .095
    return Plane(normal, float(height), point[keep])


def floor_plane(point, local_height=None):
    edge = np.arange(-2.24, -.39, .08)
    histogram, _ = np.histogram(point[:, 2], bins=edge)
    wide = np.convolve(histogram, np.ones(3, dtype=int), mode="same")
    if local_height is not None:
        wide[abs((edge[:-1] + edge[1:]) / 2 - local_height) > .19] = 0
    center = int(np.argmax(wide))
    if wide[center] < 60:
        return None
    height = (edge[center] + edge[center + 1]) / 2
    return refine_plane(point, np.array([0., 0., 1.]), height, floor=True)


def independent_floor_level(laser_time, epoch, optical, body, lever, cloud, offsets, lidar_mount):
    """Find the room's low horizontal reference during the settled endpoint."""
    target = laser_time[-1] - (np.arange(5, 0, -1, dtype=np.int64) * NS_PER_S)
    indices = np.unique(closest(laser_time, target))
    seconds = (laser_time[indices] - epoch) / NS_PER_S
    valid, marker_pos, marker_rot = optical.sample(seconds)
    position = marker_pos + marker_rot.apply(lever)
    if valid.sum() < 4 or np.max(np.ptp(position[valid], axis=0)) > .07:
        raise ValueError("The final laser sweeps do not have a stable optical origin.")
    estimates = []
    for row in np.flatnonzero(valid):
        rig_rot = marker_rot[row] * body
        point = subsample_voxels(get_laser(cloud, offsets, indices[row], lidar_mount,
                                          np.zeros(3), rig_rot, max_range=12.), .065)
        plane = floor_plane(point)
        if plane is not None:
            estimates.append(float(position[row, 2] + plane.height / plane.normal[2]))
    if len(estimates) < 4 or np.ptp(estimates) > .14:
        raise ValueError("The endpoint laser sweeps do not identify a stable floor level.")
    return float(np.median(estimates)), estimates


def wall_plane(point, forward):
    # An optical return from a level-facing vertical plane. The yaw scan searches
    # wall normals. Distinct height and lateral support are required before use.
    forward_mask = np.einsum("ij,j->i", point, forward) > .6
    point = point[forward_mask]
    if len(point) < 60:
        return None
    angles = np.deg2rad(np.arange(-180, 180, 5))
    directions = np.column_stack([np.cos(angles), np.sin(angles)])
    candidates = []
    edge = np.arange(1., 8.01, .12)
    for theta, direction in enumerate(directions):
        distance = np.einsum("ij,j->i", point[:, :2], direction)
        histogram, _ = np.histogram(distance, bins=edge)
        weighted = np.convolve(histogram, [1, 2, 1], mode="same")
        peak = int(np.argmax(weighted))
        if weighted[peak] >= 120:
            candidates.append((-weighted[peak], theta, peak))
    for _, theta, peak in sorted(candidates)[:8]:
        normal = -np.r_[directions[theta], 0.]
        plane = refine_plane(point, normal, -(edge[peak] + edge[peak + 1]) / 2, floor=False)
        if plane is not None:
            return plane
    return None


def tile_centers(plane, floor):
    other = np.array([1., 0., 0.]) if floor else np.array([0., 0., 1.])
    horizontal = np.cross(plane.normal, other)
    horizontal /= np.linalg.norm(horizontal)
    tangent = np.array([horizontal, np.cross(plane.normal, horizontal)])
    cell = np.floor(plane.support @ tangent.T / PATCH_STEP + .5).astype(int)
    cells, counts = np.unique(cell, axis=0, return_counts=True)
    centers = cells[counts >= 7] * PATCH_STEP @ tangent + plane.height * plane.normal
    return centers, tangent


def matched_controls(centers, normal, radar_mid):
    """Translate into illuminated free space while keeping center range fixed."""
    ray = centers - radar_mid
    axial = ray @ normal
    lateral = ray - axial[:, None] * normal
    radius = np.linalg.norm(lateral, axis=1)
    square = radius**2 + axial**2 - (axial + CONTROL_OFFSET)**2
    safe = (axial <= -CONTROL_OFFSET) & (radius > .15) & (square > 0)
    target = np.sqrt(np.maximum(square, 0))
    shift = target - radius
    safe &= abs(shift) <= .90
    tangent = lateral / np.maximum(radius, 1e-9)[:, None]
    return centers + CONTROL_OFFSET * normal + shift[:, None] * tangent, safe


def radar_visibility(centers, normal, origin, attitude):
    ray = attitude.inv().apply(centers - origin)
    local_normal = attitude.inv().apply(normal)
    radius = np.linalg.norm(ray, axis=1)
    def support(projection):
        magnitude = np.clip(abs(projection @ local_normal), 0., 1.)
        return HALF_THICKNESS * magnitude + PATCH_RADIUS * np.sqrt(1. - magnitude**2)

    # Support functions ensure the entire cylinder lies in the azimuth wedge
    # and apply conservative separable bounds to the vertical cone.
    bound = np.hypot(PATCH_RADIUS, HALF_THICKNESS)
    # ColoRadar's calibrated radar frames use native +x boresight, +z up.
    angle = np.deg2rad(AZIMUTH_LIMIT)
    wedge = np.array([[np.sin(angle), np.cos(angle), 0.], [np.sin(angle), -np.cos(angle), 0.]])
    horizontal = ray.copy()
    horizontal[:, 2] = 0
    rho = np.linalg.norm(horizontal, axis=1)
    radial_direction = horizontal / np.maximum(rho, 1e-9)[:, None]
    edge = np.tan(np.deg2rad(ELEVATION_LIMIT)) * (rho - support(radial_direction))
    keep = (((ray @ wedge.T) >= support(wedge)).all(axis=1) &
            (abs(ray[:, 2]) + support(np.array([0., 0., 1.])) <= edge) &
            (radius - bound >= RANGE_LIMITS[0]) & (radius + bound <= RANGE_LIMITS[1]))
    return ray, local_normal, radius, keep


def laser_support(points, tree, center, normal, tangent):
    index = tree.query_ball_point(center, np.hypot(.26, .095))
    offset = points[index] - center
    tang = offset @ tangent.T
    near = (abs(offset @ normal) <= .095) & (np.linalg.norm(tang, axis=1) <= .26)
    if near.sum() < 6:
        return False
    quadrants = np.unique(tang[near] >= 0, axis=0)
    return len(quadrants) >= 3


def laser_free(points, spatial_tree, ray_tree, ray_range, laser_origin, control, normal):
    index = spatial_tree.query_ball_point(control, np.hypot(PATCH_RADIUS, HALF_THICKNESS))
    if len(index):
        offset = points[index] - control
        axial = offset @ normal
        tangent_sq = np.sum(offset**2, axis=1) - axial**2
        if np.any((abs(axial) <= HALF_THICKNESS) & (tangent_sq <= PATCH_RADIUS**2)):
            return False
    ray = control - laser_origin
    radius = np.linalg.norm(ray)
    index = ray_tree.query_ball_point(ray / radius, .14 / radius)
    sampled = ray_range[index]
    if len(sampled) < 4:
        return False
    passed = sampled >= radius + np.hypot(PATCH_RADIUS, HALF_THICKNESS)
    return passed.sum() >= 4 and passed.mean() >= .8


def scan_uncertainty(normal, radius, anchor_rot, sweep_rot, sweep_xyz, lidar_lever):
    # Position/attitude samples span a full 100 ms on either side of the stamps.
    # The bound only uses normal displacement, so a level-floor yaw does not
    # destroy an otherwise useful normal-distance observation.
    offset = sweep_xyz + sweep_rot.apply(lidar_lever) - anchor_rot.apply(lidar_lever)
    lidar_normal = anchor_rot.inv().apply(normal)
    angular = np.linalg.norm(sweep_rot.inv().apply(normal) - lidar_normal, axis=1)
    return np.max(abs(offset @ normal)[None, :] + radius[:, None] * angular[None, :], axis=1)


def screen(laser_path, clock_path, out):
    calibration_path = RESULTS / "34" / "reference_calibration.json"
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    if not calibration["reference_passed"]:
        raise ValueError("The pre-existing registration did not pass its reference test.")
    with np.load(laser_path, allow_pickle=False) as laser, np.load(clock_path, allow_pickle=False) as clocks:
        laser_time = laser["lidar_time_ns"].astype(np.int64)
        stamp, scans = triads(laser_time, clocks["single_time_ns"].astype(np.int64),
                             clocks["cascade_time_ns"].astype(np.int64))
        if not np.array_equal(laser_time, clocks["lidar_time_ns"]):
            raise ValueError("Timestamp-only laser header archive disagrees with the laser payload archive.")
        epoch = int(clocks["single_time_ns"][0])
        extrinsics = fixed_extrinsics(laser)
        optical, lio, body, lever, aligned_lio = pose_tracks(laser, epoch, calibration)
        cloud, offsets = laser["lidar_xyz"], laser["lidar_offsets"]

    start = calibration["calibration_end_s"]
    seconds = (stamp - epoch) / NS_PER_S
    shape = seconds.shape
    ok_v, optical_pos, optical_rot = optical.sample(seconds.ravel())
    ok_l, lio_pos, lio_rot = lio.sample(seconds.ravel())
    laser_rot = optical_rot * body
    optical_pos = (optical_pos + optical_rot.apply(lever)).reshape(*shape, 3)
    optical_rot = laser_rot
    test = (seconds[:, 0] >= start) & (ok_v & ok_l).reshape(shape).all(axis=1)
    floor_level, floor_levels = independent_floor_level(laser_time, epoch, optical, body, lever,
                                                        cloud, offsets, extrinsics["lidar"])

    turn = Counter(triads=len(stamp), held_bracket=int(test.sum()))
    surface_tally = {"floor": Counter(), "wall": Counter()}
    rows = []
    for index in np.flatnonzero(test):
        laser_index = scans[index, 0]
        sl = slice(index * 3, index * 3 + 3)
        rig_rot = optical_rot[sl]
        rig_pos = optical_pos[index] - optical_pos[index, :1]
        local_lio = lio_rot[sl]
        lio_delta = local_lio[0].inv().apply(lio_pos[sl] - lio_pos[sl][:1])
        vicon_delta = rig_rot[0].inv().apply(rig_pos)
        angle_delta = ((local_lio[0].inv() * local_lio) *
                       (rig_rot[0].inv() * rig_rot).inv()).magnitude()
        # The fixed pre-existing world alignment is checked for up, separately
        # from relative pose, with no use of radar coordinates or content.
        vicon_up = rig_rot[0].inv().apply([0., 0., 1.])
        lio_up = (aligned_lio * local_lio[0]).inv().apply([0., 0., 1.])
        if np.max(abs(angle_delta)) > np.deg2rad(2.) or np.max(
                np.linalg.norm(lio_delta - vicon_delta, axis=1)) > .030 or (
                vicon_up @ lio_up < np.cos(np.deg2rad(5.))):
            continue
        turn["relative_pose"] += 1
        time = seconds[index, 0]
        surround_index = laser_index + np.array([-1, 1])
        if np.any(surround_index < 0) or np.any(surround_index >= len(laser_time)):
            continue
        surround_time = (laser_time[surround_index] - epoch) / NS_PER_S
        if np.max(abs(surround_time - time)) > .125:
            continue
        sweep = time + np.linspace(-.10, .10, 11)
        ok, pos, rot = optical.sample(np.r_[sweep, surround_time])
        if not ok.all():
            continue
        turn["laser_sweep_and_neighbours"] += 1
        rig_relative = pos + rot.apply(lever) - optical_pos[index, 0]
        pose_rotation = rot * body
        laser_lever = extrinsics["lidar"][0]
        lidar_origin = rig_rot[0].apply(laser_lever)
        radar_origin, radar_rotation = [], []
        for ordinal, name in enumerate(SENSORS, 1):
            position, rotation = extrinsics[name]
            radar_origin.append(rig_pos[ordinal] + rig_rot[ordinal].apply(position))
            radar_rotation.append(rig_rot[ordinal] * rotation)
        radar_mid = np.mean(radar_origin, axis=0)
        point = get_laser(cloud, offsets, laser_index, extrinsics["lidar"], np.zeros(3),
                          rig_rot[0], max_range=32.)
        if len(point) < 100:
            continue
        within = np.linalg.norm(point - lidar_origin, axis=1) <= 12.
        bound_point = subsample_voxels(point[within], .065)
        forward = radar_rotation[0].apply([1., 0., 0.])
        local_level = floor_level - optical_pos[index, 0, 2]
        floor = floor_plane(bound_point, local_level)
        if floor is not None and abs(floor.height / floor.normal[2] - local_level) > .16:
            floor = None
        surfaces = {"floor": floor, "wall": wall_plane(bound_point, forward)}
        if all(plane is None for plane in surfaces.values()):
            continue
        laser_ray = point - lidar_origin
        laser_range = np.linalg.norm(laser_ray, axis=1)
        ray_tree = cKDTree(laser_ray / laser_range[:, None])
        spatial_tree = cKDTree(point)
        neighbour_trees = None
        for kind, plane in surfaces.items():
            if plane is None:
                continue
            count = surface_tally[kind]
            count["fit_frames"] += 1
            true, tangent = tile_centers(plane, kind == "floor")
            if not len(true):
                continue
            control, safe = matched_controls(true, plane.normal, radar_mid)
            count["tiles"] += len(true)
            count["range_matched"] += int(safe.sum())
            candidate = np.column_stack([true, control]).reshape(-1, 3)
            local_center, local_normal = [], []
            for origin, rotation in zip(radar_origin, radar_rotation):
                ray, normal, radius, visible = radar_visibility(candidate, plane.normal, origin, rotation)
                local_center.append(ray.reshape(-1, 2, 3))
                local_normal.append(normal)
                radius = radius.reshape(-1, 2)
                safe &= visible.reshape(-1, 2).all(axis=1) & (abs(np.diff(radius, axis=1)[:, 0]) <= .10)
            count["common_view"] += int(safe.sum())
            radius = np.linalg.norm(true - lidar_origin, axis=1) + PATCH_RADIUS
            motion = scan_uncertainty(plane.normal, radius, rig_rot[0], pose_rotation[:len(sweep)],
                                      rig_relative[:len(sweep)], laser_lever)
            safe &= motion <= .115
            count["normal_motion"] += int(safe.sum())
            if safe.any() and neighbour_trees is None:
                neighbour_trees = []
                for scan, pos, rot in zip(surround_index, rig_relative[-2:], pose_rotation[-2:]):
                    adjacent = get_laser(cloud, offsets, scan, extrinsics["lidar"], pos, rot, max_range=12.)
                    neighbour_trees.append((adjacent, cKDTree(adjacent)))
            for cell in np.flatnonzero(safe):
                if not laser_support(point, spatial_tree, true[cell], plane.normal, tangent):
                    continue
                count["current_laser_support"] += 1
                if not any(laser_support(adj, tree, true[cell], plane.normal, tangent)
                           for adj, tree in neighbour_trees):
                    continue
                count["adjacent_laser_support"] += 1
                if not laser_free(point, spatial_tree, ray_tree, laser_range, lidar_origin,
                                  control[cell], plane.normal):
                    continue
                count["free_control"] += 1
                # Describe the angle above the plane from the radar midpoint.
                ray = true[cell] - radar_mid
                slant = np.linalg.norm(ray)
                incidence = np.rad2deg(np.arcsin(min(1., abs(ray @ plane.normal) / slant)))
                rows.append({"frame_indices": scans[index, 1:].tolist(), "surface": kind,
                             "frame_time_ns": int(stamp[index, 2]), "scan_time_ns": stamp[index, 1:].tolist(),
                             "block": int((seconds[index, 2] - start) // 5),
                             "patch_id": f"{int(stamp[index, 2])}-{kind}-{cell}",
                             "range_m": slant, "incidence_deg": incidence,
                             "normal_motion_m": motion[cell],
                             "lidar_plane_distance_m": lidar_origin @ plane.normal - plane.height,
                             "centers": np.stack(local_center)[:, cell], "normals": np.stack(local_normal)})
    out.mkdir(parents=True, exist_ok=True)
    keys = ("frame_indices", "surface", "frame_time_ns", "scan_time_ns", "block", "patch_id",
            "range_m", "incidence_deg", "normal_motion_m", "lidar_plane_distance_m", "centers", "normals")
    dtype = (int, str, np.int64, np.int64, int, str, float, float, float, float, float, float)
    arrays = {key: np.asarray([row[key] for row in rows], dtype=fmt) for key, fmt in zip(keys, dtype)}
    for key, shape in {"centers": (2, 2, 3), "normals": (2, 3),
                       "frame_indices": (2,), "scan_time_ns": (2,)}.items():
        arrays[key] = arrays[key].reshape(-1, *shape)
    geometry = out / "geometry.npz"
    np.savez_compressed(geometry, **arrays)
    opportunities = {}
    for kind, tally in surface_tally.items():
        take = arrays["surface"] == kind
        blocks = np.unique(arrays["block"][take])
        block_summary = {str(block): int(len(np.unique(arrays["frame_time_ns"][take & (arrays["block"] == block)])))
                         for block in blocks}
        frames = len(np.unique(arrays["frame_time_ns"][take]))
        metrics = ("range_m", "incidence_deg", "normal_motion_m", "lidar_plane_distance_m")
        opportunities[kind] = {**tally, "patches": int(take.sum()), "frames": frames,
                               "blocks": len(blocks), "frames_per_block": block_summary,
                               "coverage_passed": bool(frames >= 40 and len(blocks) >= 8),
                               "quantiles_10_50_90": {key: np.quantile(arrays[key][take], [.1, .5, .9]).tolist()
                                                       for key in metrics} if frames else {}}
    summary = {"epoch_ns": epoch, "calibration_end_s": start, "matched_scans": turn,
               "max_triad_span_ms": float(np.max(np.ptp(stamp, axis=1)) / 1e6),
               "optical_world_floor_level_m": floor_level, "endpoint_laser_floor_levels_m": floor_levels,
               "opportunities": opportunities,
               "inputs_sha256": {"laser": file_sha256(laser_path), "clocks": file_sha256(clock_path),
                                 "optical_registration": file_sha256(calibration_path)},
               "geometry_sha256": file_sha256(geometry)}
    (out / "reference_screen.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def audit_axes(radar_path):
    """Check the stated forward axis without inspecting the surface gates."""
    result = {}
    with np.load(radar_path, allow_pickle=False) as radar:
        for name in SENSORS:
            xyz = radar[f"{name}_xyz"]
            offsets = radar[f"{name}_offsets"]
            positive, cone_x, cone_y = [], [], []
            for left, right in zip(offsets[:-1], offsets[1:]):
                point = xyz[left:right]
                horizontal = np.hypot(point[:, 0], point[:, 1])
                use = np.isfinite(point).all(axis=1) & (horizontal > .25)
                if use.sum() < 5:
                    continue
                xy = point[use, :2]
                arcs = xy / horizontal[use, None]
                lower = np.cos(np.deg2rad(AZIMUTH_LIMIT))
                positive.append((arcs[:, 0] > 0).mean())
                cone_x.append((arcs[:, 0] >= lower).mean())
                cone_y.append((arcs[:, 1] >= lower).mean())
            median = lambda values: float(np.median(values)) if values else None
            px, cx, cy = median(positive), median(cone_x), median(cone_y)
            result[name] = {"scans_with_five_points": len(positive),
                            "median_positive_native_x_fraction": px,
                            "median_fraction_in_50_deg_x": cx,
                            "median_fraction_in_50_deg_y": cy,
                            "declared_x_compatible": bool(len(positive) >= 40 and px >= .90 and cx + .05 >= cy)}
    return result


def validate_frozen(out, radar):
    for name in ("protocol", "freeze"):
        if not (out / f"{name}.sha256").is_file():
            raise ValueError(f"Missing pre-RF lock for {name}.")
        expected = (out / f"{name}.sha256").read_text(encoding="ascii").strip()
        suffix = "md" if name == "protocol" else "json"
        if file_sha256(out / f"{name}.{suffix}") != expected:
            raise ValueError(f"Changed frozen {name}.")
    frozen = json.loads((out / "freeze.json").read_text(encoding="utf-8"))
    repo = RESULTS.parents[1]
    for path, digest in frozen["local_artifacts"].items():
        if file_sha256(repo / path) != digest:
            raise ValueError(f"Changed pre-RF artifact {path}.")
    for path, digest in frozen["round_artifacts"].items():
        if file_sha256(out / path) != digest:
            raise ValueError(f"Changed pre-RF artifact {path}.")
    if file_sha256(radar) != frozen["radar_cache_sha256"]:
        raise ValueError("Radar point cache differs from the pre-RF lock.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--laser", type=Path, default=CACHE / "lidar.npz")
    parser.add_argument("--clocks", type=Path, default=CACHE / "timestamps.npz")
    parser.add_argument("--radar", type=Path, default=CACHE / "radar.npz")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--reference-only", action="store_true")
    options = parser.parse_args()
    if options.reference_only:
        screen(options.laser, options.clocks, options.out)
        return
    validate_frozen(options.out, options.radar)
    from .coloradar_surface_score import score
    axes = audit_axes(options.radar)
    (options.out / "axis_audit.json").write_text(json.dumps(axes, indent=2) + "\n", encoding="utf-8")
    result = score(options.out / "geometry.npz", options.radar, options.out,
                   compatible_axes={name: row["declared_x_compatible"] for name, row in axes.items()})
    print(json.dumps({"axis_audit": axes, "surfaces": result["surfaces"]}, indent=2))


if __name__ == "__main__":
    main()
