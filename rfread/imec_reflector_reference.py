"""Screen imec reflector opportunities exclusively from pose and timestamp metadata."""

import argparse
import hashlib
import json
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

OUT = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "45"
REFERENCE_NAMES = ("pose", "pose_timestamp_ms", "radar_timestamp_ms", "frame_index")


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def dradians(value):
    return (value + np.pi) % (2 * np.pi) - np.pi


def quantiles(samples):
    array = np.asarray(samples)
    if not array.size:
        return None
    return dict(zip(("min", "p05", "median", "p95", "max"),
                    np.quantile(array, [0, .05, .5, .95, 1]).tolist()))


class OpticalTrack:
    """Retain unique, consistent pose timestamps before time interpolation."""

    def __init__(self, stamp, poses):
        position = poses[:, :3] / 1000.
        quaternion = poses[:, 3:]
        norm = np.linalg.norm(quaternion, axis=1)
        valid = ((stamp > 0) & np.isfinite(poses).all(axis=1) & (norm > .98) & (norm < 1.02)
                 & (np.linalg.norm(position, axis=1) < 30.))
        usable = np.flatnonzero(valid)
        time, first, group = np.unique(stamp[usable], return_index=True, return_inverse=True)
        first = usable[first]
        normalized = quaternion[usable] / norm[usable, None]
        same_position = np.linalg.norm(position[usable] - position[first][group], axis=1) < 1e-5
        same_orientation = abs(np.sum(normalized * (quaternion[first] / norm[first, None])[group], axis=1)) > 1 - 1e-9
        conflicting = np.unique(group[~(same_position & same_orientation)])
        consistent = ~np.isin(np.arange(len(first)), conflicting)
        self.stamp = time[consistent].astype(np.int64)
        first = first[consistent]
        if len(self.stamp) < 3:
            raise ValueError("Insufficient unique, finite optical poses.")
        self.midnight = int(self.stamp[0])
        self.seconds = (self.stamp - self.midnight) / 1000.
        self.position = position[first]
        self.rotation = Rotation.from_quat(quaternion[first])
        self.slerp = Slerp(self.seconds, self.rotation)
        translation_step = np.linalg.norm(np.diff(self.position, axis=0), axis=1)
        rotation_step = (self.rotation[:-1].inv() * self.rotation[1:]).magnitude()
        self.stale_step = (translation_step < 1e-8) & (rotation_step < 1e-8)
        self.qa = {
            "source_pose_rows": len(stamp), "valid_raw_rows": len(usable), "unique_consistent": len(self.stamp),
            "duplicate_timestamps": int(len(usable) - len(time)),
            "conflicting_timestamp_groups": len(conflicting),
            "adjacent_exact_pose_repeats_at_distinct_times": int(self.stale_step.sum()),
            "positive_pose_intervals_ms": quantiles(np.diff(self.stamp)),
        }

    def at(self, stamps, max_gap_ms):
        right = np.searchsorted(self.stamp, stamps, side="right")
        bracket = np.clip(right, 1, len(self.stamp) - 1)
        span = self.stamp[bracket] - self.stamp[bracket - 1]
        valid = ((right > 0) & (right < len(self.stamp)) & (span <= max_gap_ms)
                 & ~self.stale_step[bracket - 1])
        safe = np.clip(stamps, self.stamp[0], self.stamp[-1])
        frac = (safe - self.stamp[bracket - 1]) / span
        position = self.position[bracket - 1] + frac[:, None] * (
            self.position[bracket] - self.position[bracket - 1])
        rotation = self.slerp((safe - self.midnight) / 1000.)
        return valid, position, rotation, span


def geometry(track, radar_time, half_window_ms=75, gap_ms=500):
    target = np.zeros(3)
    mid_ok, position, mid, gap = track.at(radar_time, gap_ms)
    pre_ok, pre_x, pre, _ = track.at(radar_time - half_window_ms, gap_ms)
    post_ok, post_x, post, _ = track.at(radar_time + half_window_ms, gap_ms)
    columns = []
    for rotation_uses_body_to_world in (True, False):
        body = mid.inv() if rotation_uses_body_to_world else mid
        body_pre = pre.inv() if rotation_uses_body_to_world else pre
        body_post = post.inv() if rotation_uses_body_to_world else post
        look, left, right = (rotation.apply(target - location) for rotation, location in (
            (body, position), (body_pre, pre_x), (body_post, post_x)))
        azimuth = np.arctan2(look[:, 1], look[:, 0])
        left_azimuth = np.arctan2(left[:, 1], left[:, 0])
        right_azimuth = np.arctan2(right[:, 1], right[:, 0])
        elevation = np.arctan2(look[:, 2], np.hypot(look[:, 0], look[:, 1]))
        azimuth_uncertainty = np.maximum(abs(dradians(left_azimuth - azimuth)),
                                        abs(dradians(right_azimuth - azimuth)))
        columns.append((azimuth, elevation, azimuth_uncertainty, look))
    distance, before, after = (np.linalg.norm(target - vector, axis=1) for vector in (position, pre_x, post_x))
    span_error = np.maximum(abs(before - distance), abs(after - distance))
    tilt = np.arccos(np.clip(mid.as_matrix()[:, 2, 2], -1., 1.))
    positions_over_timing = np.maximum(np.linalg.norm(pre_x - position, axis=1),
                                       np.linalg.norm(post_x - position, axis=1))
    attitudes_over_timing = np.maximum((pre.inv() * mid).magnitude(), (post.inv() * mid).magnitude())
    return {
        "mid_ok": mid_ok, "interval_ok": mid_ok & pre_ok & post_ok,
        "time_support_gap_ms": gap, "positions_m": position, "radar_range_center_m": distance,
        "range_timing_excursion_m": span_error, "translation_timing_excursion_m": positions_over_timing,
        "attitude_timing_excursion_deg": np.rad2deg(attitudes_over_timing),
        "radar_body_tilt_deg": np.rad2deg(tilt),
        "look_primary_deg": np.rad2deg(columns[0][0]),
        "look_inverse_hypothesis_deg": np.rad2deg(columns[1][0]),
        "look_elevation_deg": np.rad2deg(columns[0][1]),
        "inverse_look_elevation_deg": np.rad2deg(columns[1][1]),
        "look_timing_excursion_deg": np.rad2deg(columns[0][2]),
        "inverse_look_timing_excursion_deg": np.rad2deg(columns[1][2]),
        "look_body_to_world_hypothesis_m": columns[0][3],
        "look_world_to_body_hypothesis_m": columns[1][3],
    }


def circular_arc(angles_deg):
    if not len(angles_deg):
        return None
    angles = np.deg2rad(angles_deg)
    center = np.angle(np.mean(np.exp(1j * angles)))
    return {"circular_mean_deg": float(np.rad2deg(center)),
            "around_mean_deg": quantiles(np.rad2deg(dradians(angles - center)))}


def nominal_boresight(values, inverse_pose=False):
    key = "look_inverse_hypothesis_deg" if inverse_pose else "look_primary_deg"
    angles = values[key][values["preliminary_geometry_eligible"]]
    if len(angles) < 20:
        raise ValueError("Too few independent source look samples to assess a front hemisphere.")
    # Look directions concentrate near one of the two horizontal rig axes.
    # Snap to the nearest cardinal direction; never use RF observations here.
    mean = circular_arc(angles)["circular_mean_deg"]
    return float(np.rad2deg(dradians(np.deg2rad(np.rint(mean / 90.) * 90.))))


def blocks(values, inverse_pose, boresight, block_length_ms=5_000):
    stamp = values["radar_stamp_ms"]
    key = "look_world_to_body_hypothesis_m" if inverse_pose else "look_body_to_world_hypothesis_m"
    rot = Rotation.from_euler("z", -boresight, degrees=True)
    rays = rot.apply(values[key])
    angle = np.rad2deg(np.arctan2(rays[:, 1], rays[:, 0]))
    el = np.rad2deg(np.arctan2(rays[:, 2], np.hypot(rays[:, 0], rays[:, 1])))
    radius = np.linalg.norm(rays, axis=1)
    keep = (values["preliminary_geometry_eligible"] & (abs(angle) <= 48.) & (abs(el) <= 30.)
            & (values["radar_body_tilt_deg"] <= 10.) & (radius >= 1.8) & (radius <= 4.3))
    if inverse_pose:
        keep &= values["inverse_look_timing_excursion_deg"] <= 4.
    first_unique = np.unique(stamp, return_index=True)[1]
    keep &= np.isin(np.arange(len(stamp)), first_unique)
    epoch = int(stamp.min())
    block = (stamp - epoch) // block_length_ms
    groups = {}
    for slot in np.unique(block[keep]):
        indexes = np.flatnonzero(keep & (block == slot))
        # Five clock-based representatives give coverage within the block
        # without allowing many correlated frames to enter a matched panel.
        targets = epoch + slot * block_length_ms + np.linspace(.1, .9, 5) * block_length_ms
        reps = indexes[np.argmin(abs(stamp[indexes, None] - targets[None, :]), axis=0)]
        groups[int(slot)] = sorted(set(reps.tolist()))
    return groups, (rays, angle, el, radius)


def perturb_look(rays):
    """Sample common mount changes rather than perturbed labels per endpoint."""
    translations = [np.zeros(3)]
    for i in range(3):
        delta = np.zeros(3)
        delta[i] = .20
        translations.extend((delta, -delta))
    # Construct a small, fixed envelope of mount translation and pitch/roll.
    possible = []
    for translation in translations:
        for tilt in ((0., 0.), (8., 0.), (-8., 0.), (0., 8.), (0., -8.)):
            rot = Rotation.from_euler("xy", tilt, degrees=True)
            possible.append(rot.apply(rays - translation))
    shifted = np.asarray(possible)
    radius = np.linalg.norm(shifted, axis=2)
    angle = np.rad2deg(np.arctan2(shifted[:, :, 1], shifted[:, :, 0]))
    return angle, radius, shifted[:, :, 1] / np.maximum(radius, 1e-10)


def pair_quality(geometry_values, groups, rays, min_angle_deg):
    vec, az, el, distance = rays
    times = geometry_values["radar_stamp_ms"]
    possible_angle, possible_distance, possible_lateral = perturb_look(vec)
    graph = nx.Graph()
    graph.add_nodes_from(groups)
    edges = {}
    possible_frame_count = 0
    keys = sorted(groups)
    for i, first_block in enumerate(keys[:-1]):
        for second_block in keys[i + 1:]:
            if second_block - first_block > 17:
                break
            left, right = np.meshgrid(groups[first_block], groups[second_block], indexing="ij")
            left, right = left.ravel(), right.ravel()
            gap = (times[right] - times[left]) / 1000.
            d_az = az[right] - az[left]
            d_el = abs(el[right] - el[left])
            d_range = abs(distance[right] - distance[left])
            keep = ((gap >= 5.) & (gap <= 80.) & (abs(d_az) >= min_angle_deg)
                    & (d_el <= 6.) & (d_range <= .20))
            if not keep.any():
                continue
            arc = possible_angle[:, right] - possible_angle[:, left]
            perturb_sign = np.min(np.sign(d_az)[None, :] * arc, axis=0)
            worst_range = np.max(abs(possible_distance[:, right] - possible_distance[:, left]), axis=0)
            lateral = possible_lateral[:, right] - possible_lateral[:, left]
            keep &= (perturb_sign >= min_angle_deg - 5.) & (worst_range <= .33)
            keep &= np.max(abs(lateral), axis=0) <= .82
            possible_frame_count += int(keep.sum())
            if not keep.any():
                continue
            allowed = np.flatnonzero(keep)
            pick = int(sorted(allowed.tolist(), key=lambda idx: (d_range[idx], d_el[idx], gap[idx],
                                                                 left[idx], right[idx]))[0])
            rank = int(round(d_range[pick] * 1e7)) * 10_000 + int(round(d_el[pick] * 100))
            weight = -rank - (first_block * 100 + second_block) / 100_000.
            graph.add_edge(first_block, second_block, weight=weight)
            edges[(first_block, second_block)] = (int(left[pick]), int(right[pick]),
                                                 float(perturb_sign[pick]), float(worst_range[pick]),
                                                 [float(lateral[:, pick].min()), float(lateral[:, pick].max())])
    chosen = sorted(tuple(sorted(pair)) for pair in nx.max_weight_matching(graph, maxcardinality=True))
    rows = []
    for first_block, second_block in chosen:
        first, second, lowest, widest, lateral_span = edges[(first_block, second_block)]
        delta = float(az[second] - az[first])
        delta_lateral = float(vec[second, 1] / distance[second] - vec[first, 1] / distance[first])
        rows.append({"first_block": first_block, "second_block": second_block,
                     "first_frame_index": int(geometry_values["frame_index"][first]),
                     "second_frame_index": int(geometry_values["frame_index"][second]),
                     "first_stamp_ms": int(times[first]), "second_stamp_ms": int(times[second]),
                     "first_range_m": float(distance[first]), "second_range_m": float(distance[second]),
                     "shared_center_range_m": float((distance[first] + distance[second]) / 2),
                     "first_relative_az_deg": float(az[first]), "second_relative_az_deg": float(az[second]),
                     "first_elevation_deg": float(el[first]), "second_elevation_deg": float(el[second]),
                     "delta_az_deg": delta, "min_aligned_angle_change_under_pose_sensitivity_deg": lowest,
                     "reference_delta_lateral_cosine": delta_lateral, "lateral_cosine_mount_span": lateral_span,
                     "max_range_change_under_pose_sensitivity_m": widest})
    return {"min_reference_change_deg": min_angle_deg, "eligible_frame_pair_opportunities": possible_frame_count,
            "eligible_block_edges": len(edges), "distinct_pairs": len(rows),
            "negative_pairs": sum(row["delta_az_deg"] < 0. for row in rows),
            "positive_pairs": sum(row["delta_az_deg"] > 0. for row in rows),
            "matching_pairs": rows}


def compare_ekf(track, ekf_source):
    """Check turn signs only; PX4 may fuse the same optical stream."""
    if not ekf_source:
        return None
    with np.load(ekf_source["path"], allow_pickle=False) as arrays:
        state = np.asarray(arrays["ekf_states"], dtype=float)
        stamp = np.asarray(arrays["ekf_timestamp_ms"], dtype=np.int64).reshape(-1)
    if state.ndim != 2 or state.shape[0] != len(stamp) or state.shape[1] != 24:
        raise ValueError("EKF state metadata shape differs from the documented pack.")
    quaternion = state[:, [1, 2, 3, 0]]
    norm = np.linalg.norm(quaternion, axis=1)
    valid = np.isfinite(quaternion).all(axis=1) & (norm > .98) & (norm < 1.02) & (stamp > 0)
    stamp, first = np.unique(stamp[valid], return_index=True)
    if len(stamp) < 3:
        return {"rows": len(state), "valid_rows": len(stamp)}
    ekf = Rotation.from_quat(quaternion[valid][first])
    # Use pairs near one second to check signed angular motion in the two
    # gravity conventions, independent of a constant body/yaw redefinition.
    near = np.searchsorted(stamp, stamp + 1_000, side="left").clip(1, len(stamp) - 1)
    previous = near - 1
    pick_previous = abs(stamp[previous] - stamp - 1_000) <= abs(stamp[near] - stamp - 1_000)
    next_index = np.where(pick_previous, previous, near)
    dt = stamp[next_index] - stamp
    start_ok, _, optical_start, _ = track.at(stamp, 500)
    end_ok, _, optical_end, _ = track.at(stamp[next_index], 500)
    signed_ekf = -np.rad2deg((ekf[next_index] * ekf.inv()).as_rotvec()[:, 2])
    forward = np.rad2deg((optical_end * optical_start.inv()).as_rotvec()[:, 2])
    inverse = np.rad2deg((optical_end.inv() * optical_start).as_rotvec()[:, 2])
    keep = (dt >= 700) & (dt <= 1_300) & start_ok & end_ok
    large = keep & (abs(signed_ekf) >= 8.)
    result = {"rows": len(state), "valid_rows": len(stamp), "comparable_pairs": int(keep.sum()),
              "ekf_turn_at_least_8deg_pairs": int(large.sum())}
    for label, proxy in (("body_to_world", forward), ("world_to_body", inverse)):
        result[label] = {
            "signed_residual_deg": quantiles((proxy - signed_ekf)[keep]),
            "large_turn_direction_agreement": float((np.sign(proxy[large]) == np.sign(signed_ekf[large])).mean())
            if large.any() else None,
        }
    return result


def screen_one(entry):
    inputs = entry["reference"]
    if digest(inputs["path"]) != inputs["sha256"]:
        raise ValueError("Metadata/reference payload hash no longer matches its manifest.")
    with np.load(inputs["path"], allow_pickle=False) as data:
        pose, pose_stamp, radar_stamp, frame_index = (data[name] for name in REFERENCE_NAMES)
    pose_stamp = np.asarray(pose_stamp, dtype=np.int64).reshape(-1)
    radar_stamp = np.asarray(radar_stamp, dtype=np.int64).reshape(-1)
    frame_index = np.asarray(frame_index, dtype=np.int64).reshape(-1)
    if pose.shape != (len(pose_stamp), 7) or len(radar_stamp) != len(frame_index):
        raise ValueError("Malformed clock/pose arrays.")
    track = OpticalTrack(pose_stamp, pose)
    out = geometry(track, radar_stamp)
    primary = out["interval_ok"] & (out["radar_body_tilt_deg"] <= 15.)
    primary &= (out["look_timing_excursion_deg"] <= 4.) & (out["range_timing_excursion_m"] <= .08)
    primary &= (out["radar_range_center_m"] >= 1.5) & (out["radar_range_center_m"] <= 5.)
    values = {
        "frame_index": frame_index, "radar_stamp_ms": radar_stamp, **out, "preliminary_geometry_eligible": primary}
    offsets = radar_stamp - pose_stamp if len(radar_stamp) == len(pose_stamp) else []
    order_ok = radar_stamp > 0
    qa = {
        **track.qa, "radar_rows": len(radar_stamp),
        "radar_clock_strictly_increasing": bool((np.diff(radar_stamp) > 0).all()),
        "same_index_clock_offset_ms": quantiles(offsets),
        "positive_radar_clock_intervals_ms": quantiles(np.diff(radar_stamp[order_ok])),
        "supported_center_rows": int(out["mid_ok"].sum()),
        "supported_full_timing_window_rows": int(out["interval_ok"].sum()),
        "preliminary_rows": int(primary.sum()),
        "preliminary_range_m": quantiles(out["radar_range_center_m"][primary]),
        "preliminary_tilt_deg": quantiles(out["radar_body_tilt_deg"][primary]),
        "primary_convention_circular_arc": circular_arc(out["look_primary_deg"][primary]),
        "inverse_hypothesis_circular_arc": circular_arc(out["look_inverse_hypothesis_deg"][primary]),
        "preliminary_primary_elevation_deg": quantiles(out["look_elevation_deg"][primary]),
        "preliminary_inverse_elevation_deg": quantiles(out["inverse_look_elevation_deg"][primary]),
        "preliminary_primary_time_error_deg": quantiles(out["look_timing_excursion_deg"][primary]),
    }
    qa["ekf_convention_diagnostic"] = compare_ekf(track, entry.get("ekf", {}).get("reference"))
    return values, qa


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquisition", type=Path, default=OUT / "acquisition.json")
    parser.add_argument("--output", type=Path, default=OUT / "reference_preview.json")
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    source = json.loads(args.acquisition.read_text(encoding="utf-8"))
    cache = {key: screen_one(source["sources"][key]) for key in ("jan", "feb")}
    summary = {key: metadata for key, (_, metadata) in cache.items()}
    for key, (values, metadata) in cache.items():
        opportunities = {}
        for label, inverse in (("body_to_world", False), ("world_to_body", True)):
            center = nominal_boresight(cache["jan"][0], inverse)
            groups, rays = blocks(values, inverse, center)
            opportunities[label] = {"source_optical_look_center_deg": center,
                                    "unreused_time_blocks": len(groups),
                                    "alternatives": {str(angle): pair_quality(values, groups, rays, angle)
                                                     for angle in (15., 20., 25.)}}
        metadata["reference_only_pair_feasibility"] = opportunities
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.plan:
        plan = {"calibration_flight": "jan", "held_out_flight": "feb", "pose_convention": "world_to_body",
                "preview_sha256": digest(args.output), "selected_frames": {}, "pairs": {}}
        for key, session in summary.items():
            diagnostic = session["ekf_convention_diagnostic"]
            if not diagnostic or diagnostic["ekf_turn_at_least_8deg_pairs"] < 30:
                raise ValueError("Insufficient non-RF turn comparisons for the frozen convention.")
            if (diagnostic["world_to_body"]["large_turn_direction_agreement"] < .90 or
                    diagnostic["body_to_world"]["large_turn_direction_agreement"] > .10):
                raise ValueError("The non-RF turn sign does not establish the recorded convention.")
            family = session["reference_only_pair_feasibility"]["world_to_body"]
            panel = family["alternatives"]["20.0"]
            rows = panel["matching_pairs"]
            if len(rows) < 13 or min(panel["positive_pairs"], panel["negative_pairs"]) < 5:
                raise ValueError("The frozen pose geometry lacks sufficiently balanced pairs.")
            plan["pairs"][key] = rows
            plan["selected_frames"][key] = sorted({row[f"{side}_frame_index"] for row in rows
                                                   for side in ("first", "second")})
        if sum(map(len, plan["selected_frames"].values())) > 96:
            raise ValueError("The chosen independent geometry exceeds the ADC acquisition budget.")
        args.plan.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    condensed = {}
    for key, session in summary.items():
        item = {name: value for name, value in session.items() if name != "reference_only_pair_feasibility"}
        item["candidate_panel_counts"] = {
            label: {angle: [p["distinct_pairs"], p["negative_pairs"], p["positive_pairs"]]
                    for angle, p in family["alternatives"].items()}
            for label, family in session["reference_only_pair_feasibility"].items()}
        condensed[key] = item
    print(json.dumps(condensed, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
