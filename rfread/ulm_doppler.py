"""Read target radial velocity from folded Doppler and neighboring radar ranges."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .empty_scene_calibration import interval
from .operanet_observations import sha256_file
from .widar_fixed_term import RESULTS

OUT = RESULTS / "35"
V_MAX = 299_792_458 / (4 * 76.77e9 * 256e-6)
PERIOD = 2 * V_MAX
MAIN_SENSORS = (7, 8)
METHODS = ("unfolded", "doppler", "range", "shifted")
SPEED_GRID = np.arange(-200, 201) / 10
SPEED_GRID = SPEED_GRID[np.lexsort((SPEED_GRID, abs(SPEED_GRID)))]
COLUMNS = (
    "member", "sensor", "car", "frame", "time_s", "nominal_reference", "reference", "rear_axle_reference",
    "anchor_range", "doppler", "neighbor_count", "range", "range_loss", "unfolded", "turns",
    "shifted_doppler", "shifted", "reference_gate_range", "reference_gate_unfolded",
)


def circular(velocity):
    return (velocity+V_MAX) % PERIOD - V_MAX


def unfold(velocity, guide):
    return velocity + PERIOD * np.rint((guide-velocity)/PERIOD)


def contains(points, corners, margin):
    following = np.roll(corners, -1, axis=0)
    edges = following-corners
    edge_sq = np.sum(edges**2, axis=1)
    relative = points[:, None, :] - corners
    signed = relative[:, :, 1]*edges[:, 0] - relative[:, :, 0]*edges[:, 1]
    inside = (signed >= 0).all(axis=1) | (signed <= 0).all(axis=1)
    fraction = np.clip(np.sum(relative*edges, axis=2)/edge_sq, 0, 1)
    edge_distance = np.linalg.norm(relative-fraction[:, :, None]*edges, axis=2)
    return inside | (edge_distance.min(axis=1) <= margin)


def robust_slope(anchor_range, neighbors):
    times = np.array([time for time, _ in neighbors])
    if (times < 0).sum() < 2 or (times > 0).sum() < 2:
        return np.nan, np.nan
    loss = np.zeros(len(SPEED_GRID))
    for time, candidate_range in neighbors:
        observed = np.sort(candidate_range)
        predicted = anchor_range + SPEED_GRID*time
        right = np.searchsorted(observed, predicted)
        after = observed[np.minimum(right, len(observed)-1)]
        before = observed[np.maximum(right-1, 0)]
        loss += np.minimum(np.minimum(abs(before-predicted), abs(after-predicted)), .60)
    loss /= len(neighbors)
    best = np.flatnonzero(loss <= loss.min() + 1e-12)[0]
    return SPEED_GRID[best], loss[best]


def reference_slope(anchor_range, qualified):
    times = np.array([time for time, _ in qualified])
    if (times < 0).sum() < 2 or (times > 0).sum() < 2:
        return np.nan
    return np.polyfit(np.r_[times, 0], np.r_[[r for _, r in qualified], anchor_range], 1)[0]


def body_radial(points, angles, rear, speed, yaw):
    offset = points-rear
    rotating = yaw*np.stack((-offset[..., 1], offset[..., 0]), axis=-1)
    return np.sum(angles*(speed+rotating), axis=-1)


def nominal_conditions(x):
    absolute = abs(x)
    return {
        "first_fold": (absolute >= V_MAX+.40) & (absolute <= PERIOD-.40),
        "unfolded_band": (absolute >= .50) & (absolute <= V_MAX-.40),
        "other_beyond_limit": (absolute >= V_MAX+.40) & (absolute > PERIOD-.40),
    }


def totals(select, data):
    return {
        "rows": int(select.sum()), "times": len(np.unique(data["time_s"][select])),
        "by_car": {str(car): int((select & (data["car"] == car)).sum()) for car in (1, 2)},
        "by_sensor": {str(sensor): int((select & (data["sensor"] == sensor)).sum()) for sensor in (5, 7, 8)},
        "by_member": {str(part): int((select & (data["member"] == part)).sum())
                      for part in np.unique(data["member"][select])},
    }


def values_by_block(values, groups):
    return {method: np.array([series[group].mean() for group in groups]) for method, series in values.items()}


def panel(data, condition, reference_passed, origin_time, radar_passed):
    expected = condition & np.isin(data["sensor"], MAIN_SENSORS)
    joint = expected & np.isfinite(data["reference"])
    for key in METHODS:
        joint &= np.isfinite(data[key])
    block = np.floor((data["time_s"]-origin_time)/5).astype(np.int64)
    groups = [rows for k in np.unique(block[joint]) if len(rows := np.flatnonzero(joint & (block == k))) >= 5]
    eligible = np.zeros(len(data), dtype=bool)
    if groups:
        eligible[np.concatenate(groups)] = True
    truth = data["reference"]
    count = [int((eligible & (truth*sign > 0)).sum()) for sign in (-1, 1)]
    response = {"available": totals(expected, data), "joint": totals(joint, data), "included": totals(eligible, data),
                "blocks": len(groups), "negative_positive": count, "passed": False}
    if not groups:
        return response
    draws = np.random.default_rng(35017).integers(len(groups), size=(10000, len(groups)))
    errors = values_by_block({name: abs(data[name]-truth) for name in METHODS}, groups)
    signs = values_by_block({name: np.where(data[name] == 0, .5, np.sign(data[name]) == np.sign(truth))
                             for name in METHODS}, groups)
    wrap_errors = values_by_block(
        {name: abs(circular(data[key]-truth)) for name, key in (("matched", "doppler"), ("shifted", "shifted_doppler"))},
        groups,
    )
    gain = {name: interval(values-errors["unfolded"], draws) for name, values in errors.items() if name != "unfolded"}
    matched_improvement = interval(wrap_errors["shifted"]-wrap_errors["matched"], draws)
    directions = {name: interval(values, draws) for name, values in signs.items()}
    coverage = len(groups) >= 8 and len(response["included"]["by_member"]) >= 4 and min(count) >= 20
    response.update(
        mae_mps={name: interval(values, draws) for name, values in errors.items()},
        sign_hit=directions, mae_gain_mps=gain, wrapped_gain_mps=matched_improvement,
        wrapped_mae_mps={name: interval(values, draws) for name, values in wrap_errors.items()},
        correct_integer_turn_fraction=float(
            (np.rint((truth[eligible]-data["doppler"][eligible])/PERIOD) == data["turns"][eligible]).mean()
        ),
        coverage_passed=bool(coverage),
        passed=bool(reference_passed and radar_passed and coverage and directions["unfolded"][1] > .5
                    and min(value[1] for value in gain.values()) > 0 and matched_improvement[1] > 0),
    )
    return response


def attach_shuffled(data):
    for member in np.unique(data["member"]):
        for sensor in np.unique(data["sensor"]):
            for car in (1, 2):
                active = np.flatnonzero((data["member"] == member) & (data["sensor"] == sensor) & (data["car"] == car)
                                        & np.isfinite(data["range"]) & np.isfinite(data["doppler"]))
                displaced = np.roll(active, len(active)//2)
                spread = abs(data["time_s"][active]-data["time_s"][displaced]) >= 5
                active, displaced = active[spread], displaced[spread]
                data["shifted_doppler"][active] = data["doppler"][displaced]
                data["shifted"][active] = unfold(data["doppler"][displaced], data["range"][active])


def write_rows(data):
    path = OUT / "windows.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for row in data:
            writer.writerow([row[key] if np.isfinite(row[key]) else "" for key in COLUMNS])
    return sha256_file(path)


def protocol_hash():
    digest = sha256_file(OUT / "protocol.md")
    if digest != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol hash mismatch")
    return digest


def matched_geometry(record):
    corners = record["ground_vertices"]
    edges = np.roll(corners, -1, axis=2)-corners
    finite = np.isfinite(corners).all(axis=(2, 3))
    return finite & (np.min(np.linalg.norm(edges, axis=3), axis=2) > 0)


def references(record):
    match = record["ground_match"] == 1
    time = record["timestamp_s"]
    rear = record["ground_ref_point"][:, :, :2]
    speed = record["ground_vel"][:, :, :2]
    yaw = record["ground_yaw_angle_rad"]
    rate = record["ground_yaw_rate_rad"]
    tracking = match & np.isfinite(rear).all(axis=2) & np.isfinite(speed).all(axis=2)
    tracking &= np.isfinite(yaw) & np.isfinite(rate)
    inner = tracking[1:-1] & tracking[:-2] & tracking[2:]
    delta = np.diff(time)
    inner &= ((delta[:-1] >= .08) & (delta[:-1] <= .45) & (delta[1:] >= .08) & (delta[1:] <= .45))[:, None]
    dt = time[2:, None]-time[:-2, None]
    measured_velocity = np.divide(rear[2:]-rear[:-2], dt[:, :, None], out=np.full_like(rear[2:], np.nan),
                                  where=dt[:, :, None] > 0)
    yaw_delta = (yaw[2:]-yaw[:-2]+np.pi) % (2*np.pi)-np.pi
    measured_yaw_speed = np.divide(yaw_delta, dt, out=np.full_like(yaw_delta, np.nan), where=dt > 0)
    velocity_error = np.linalg.norm(measured_velocity-speed[1:-1], axis=2)[inner]
    yaw_error = abs(measured_yaw_speed-rate[1:-1])[inner]
    masks = matched_geometry(record) & match
    center = record["ground_vertices"].mean(axis=2)
    forward = np.stack((np.cos(yaw), np.sin(yaw)), axis=2)
    center_offset = center-rear
    lengthwise = np.sum(center_offset*forward, axis=2)
    crosswise = center_offset[:, :, 1]*forward[:, :, 0]-center_offset[:, :, 0]*forward[:, :, 1]
    gap = {"vehicle_frames": int(match.size), "matched": int(match.sum()),
           "matched_finite_motion": int(tracking.sum()), "matched_polygon": int(masks.sum())}
    return velocity_error, yaw_error, lengthwise[masks & tracking], abs(crosswise[masks & tracking]), gap


def order_and_exclusions(records):
    count = {}
    keys = set()
    pilot = set(records[8]["timestamp_s"].tolist())
    for member, record in sorted(records.items()):
        time, frame_id = record["timestamp_s"], record["frame_id"]
        if not np.isfinite(time).all() or (np.diff(time) < 0).any() or (np.diff(frame_id) < 0).any():
            raise ValueError(f"Non-monotonic original ordering in member {member}")
        accepted = np.zeros(len(time), dtype=bool)
        overlapping = excluded = 0
        for i, key in enumerate(time.tolist()):
            overlapping += int(key in keys)
            excluded += int(member != 8 and key in pilot)
            accepted[i] = key not in keys and key not in pilot
            keys.add(key)
        count[member] = accepted, {"rows": len(time), "duplicate_keys": overlapping,
                                   "overlap_with_pilot": excluded, "evaluation_frames": int(accepted.sum()),
                                   "first_id": int(frame_id[0]), "last_id": int(frame_id[-1]),
                                   "first_s": float(time[0]), "last_s": float(time[-1])}
    return count


def reference_checks(records, order):
    report = {}
    errors = []
    for member, record in sorted(records.items()):
        ve, ye, along, across, gap = references(record)
        errors.append((ve, ye, along, across))
        report[str(member)] = order[member][1] | gap
    ve, ye, along, across = [np.concatenate(items) for items in zip(*errors)]
    if not len(ve) or not len(ye):
        return {"per_member": report, "passed": False, "paired_reference_derivatives": 0}
    v_summary, y_summary = np.quantile(ve, [.5, .9]), np.quantile(ye, [.5, .9])
    return {"per_member": report, "passed": bool(v_summary[0] <= .25 and v_summary[1] <= .75 and y_summary[1] <= .25),
            "paired_reference_derivatives": len(ve), "velocity_vector_difference_mps": v_summary.tolist(),
            "yaw_rate_difference_radps": y_summary.tolist(),
            "rear_to_polygon_along_m": np.quantile(along, [.1, .5, .9]).tolist() if len(along) else None,
            "rear_to_polygon_abs_cross_m": np.quantile(across, [.5, .9]).tolist() if len(across) else None}


def peaks_for_sensor(record, column):
    offsets, peak = record["offsets"], record["radar_is_peak"]
    fields = ("radar_x", "radar_y", "radar_range", "radar_amplitude", "radar_velocity", "radar_doa_rad")
    take = np.flatnonzero(peak)
    sections = np.searchsorted(take, offsets)
    peaks = np.column_stack([record[key][take] for key in fields])
    stride = len(record["sensor_ids"])
    return [peaks[sections[i]:sections[i+1]] for i in range(column, len(offsets)-1, stride)]


def radar_checks(record, frames, sensor):
    detections = np.concatenate(frames)
    column = np.flatnonzero(record["sensor_ids"] == sensor).item()
    xy = detections[:, :2]-record["sensor_xy"][column]
    ray_range, raw, angle = detections[:, 2], detections[:, 4], detections[:, 5]
    use = np.isfinite(detections[:, [0, 1, 2, 4, 5]]).all(axis=1) & (ray_range >= 5) & (ray_range <= 44)
    range_error = abs(ray_range-np.linalg.norm(xy, axis=1))
    angle_error = abs((angle-np.arctan2(xy[:, 1], xy[:, 0])+np.pi) % (2*np.pi)-np.pi)
    correct = (range_error <= .05) & (angle_error <= .01)
    capped = abs(raw) <= V_MAX+.06
    speed = raw[use]
    return {"all_peaks": len(detections), "comparable": int(use.sum()), "coordinates_correct": int((use & correct).sum()),
            "bounded_velocity": int((use & capped).sum()), "bounds_observed_mps": [float(speed.min()), float(speed.max())]
            if len(speed) else None, "unique_velocity_bins_observed": len(np.unique(speed))}


def centers(record):
    hull = record["ground_vertices"]
    rear = record["ground_ref_point"][:, :, :2]
    speed = record["ground_vel"][:, :, :2]
    rate = record["ground_yaw_rate_rad"]
    valid = matched_geometry(record) & (record["ground_match"] == 1)
    valid &= np.isfinite(rear).all(axis=2) & np.isfinite(speed).all(axis=2) & np.isfinite(rate)
    return hull, rear, speed, rate, valid


def anchors_for_car(frames, hull, valid, car):
    anchors = np.full((len(frames), 5), np.nan)
    for i in np.flatnonzero(valid.all(axis=1)):
        found = frames[i]
        mask = np.isfinite(found[:, :5]).all(axis=1) & (found[:, 2] >= 5) & (found[:, 2] <= 44)
        found = found[mask]
        if len(found):
            keep = contains(found[:, :2], hull[i, car], .50) & ~contains(found[:, :2], hull[i, 1-car], .50)
            if keep.any():
                found = found[keep]
                anchors[i] = found[np.argmax(found[:, 3]), :5]
    return anchors


def neighbor_ranges(anchor, sensor_xy, neighboring, time):
    direction = anchor[:2]-sensor_xy
    unit = direction/np.linalg.norm(direction)
    for difference, peaks in zip(time, neighboring):
        if .08 <= abs(difference) <= .45:
            relative = peaks[:, :2]-anchor[:2]
            crossrange = abs(relative[:, 1]*unit[0]-relative[:, 0]*unit[1])
            width = max(.50, .035*anchor[2]) + 10*abs(difference)
            keep = (crossrange <= width) & (peaks[:, 2] >= 3) & (peaks[:, 2] <= 46)
            if keep.any():
                yield difference, peaks[keep, 2]


def rows_for_car(member, sensor, sensor_xy, record, frames, evaluate, car):
    time, frame_id = record["timestamp_s"], record["frame_id"]
    hull, rear, speed, rate, valid = centers(record)
    centroid = hull[:, car].mean(axis=1)
    radius = np.linalg.norm(centroid-sensor_xy, axis=1)
    anchors = anchors_for_car(frames, hull, valid, car)
    for i in np.flatnonzero(valid[:, car] & evaluate):
        nominal = np.nan
        if 5 <= radius[i] <= 44:
            nominal = body_radial(centroid[i], (centroid[i]-sensor_xy)/radius[i], rear[i, car], speed[i, car], rate[i, car])
        identifiers = (member, sensor, car+1, int(frame_id[i]), float(time[i]), nominal)
        anchor = anchors[i]
        if not np.isfinite(anchor).all():
            if np.isfinite(nominal):
                yield (*identifiers, *[np.nan]*13)
            continue
        n = (anchor[:2]-sensor_xy)/np.linalg.norm(anchor[:2]-sensor_xy)
        truth = body_radial(anchor[:2], n, rear[i, car], speed[i, car], rate[i, car])
        axle = n@speed[i, car]
        nearby = np.arange(max(0, i-3), min(i+4, len(time)))
        nearby = nearby[nearby != i]
        dt = time[nearby]-time[i]
        neighbors = list(neighbor_ranges(anchor, sensor_xy, [frames[j] for j in nearby], dt))
        guide, loss = robust_slope(anchor[2], neighbors)
        direct = anchor[4]
        expanded = unfold(direct, guide)
        turns = np.rint((expanded-direct)/PERIOD)
        ideal_neighbors = [(t, anchors[j, 2]) for j, t in zip(nearby, dt)
                           if .08 <= abs(t) <= .45 and np.isfinite(anchors[j, 2])]
        ideal = reference_slope(anchor[2], ideal_neighbors)
        yield (*identifiers, truth, axle, anchor[2], direct, len(neighbors), guide, loss, expanded, turns,
               np.nan, np.nan, ideal, unfold(direct, ideal))


def diagnostics(data, mask):
    selected = mask & np.isin(data["sensor"], MAIN_SENSORS)
    comparable = selected & np.isfinite(data["reference_gate_unfolded"])
    for key in METHODS:
        comparable &= np.isfinite(data[key])
    duration = np.unique(data["time_s"][comparable])
    result = {"common_rows": int(comparable.sum()), "common_times": len(duration)}
    fields = (*METHODS, "reference_gate_range", "reference_gate_unfolded")
    result["row_mae_mps"] = {name: float(abs(data[name][comparable]-data["reference"][comparable]).mean())
                             for name in fields} if len(duration) else None
    return result


def read_inputs():
    schema_path, acq_path = OUT / "schema.json", OUT / "acquisition.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    acquisition = json.loads(acq_path.read_text(encoding="utf-8"))
    acquisition_sha = sha256_file(acq_path)
    if schema["acquisition_sha256"] != acquisition_sha:
        raise ValueError("Schema acquisition digest mismatch")
    paths = {}
    records = {}
    columns = ("frame_id", "timestamp_s", "sensor_ids", "sensor_xy", "ground_match", "ground_ref_point",
               "ground_vel", "ground_vertices", "ground_yaw_angle_rad", "ground_yaw_rate_rad")
    for number in range(1, 19):
        member = schema["members"][str(number)]
        path = Path(member["path"])
        if sha256_file(path) != member["sha256"]:
            raise ValueError(f"Observation digest mismatch for member {number}")
        if member["source_sha256"] != acquisition["members"][str(number)]["sha256"]:
            raise ValueError(f"MAT source digest mismatch for member {number}")
        paths[number] = path
        with np.load(path, allow_pickle=False) as cache:
            records[number] = {column: cache[column] for column in columns}
        if tuple(records[number]["sensor_ids"]) != (5, 7, 8):
            raise ValueError(f"Expected exactly radar IDs 5, 7, 8 in member {number}")
    return paths, records, {"schema_sha256": sha256_file(schema_path), "acquisition_sha256": acquisition_sha}


def predictions(paths, records, order):
    all_rows = []
    radar = {}
    for member, record in records.items():
        use = order[member][0]
        with np.load(paths[member], allow_pickle=False) as selected:
            radar_columns = ("offsets", "radar_is_peak", "radar_x", "radar_y", "radar_range",
                             "radar_amplitude", "radar_velocity", "radar_doa_rad")
            raw = {name: selected[name] for name in radar_columns} | {"sensor_ids": record["sensor_ids"]}
        for column, sensor in enumerate(record["sensor_ids"]):
            frames = peaks_for_sensor(raw, column)
            radar[f"{member}:{int(sensor)}"] = radar_checks(record, frames, sensor)
            if use.any():
                for car in (0, 1):
                    all_rows.extend(rows_for_car(member, int(sensor), record["sensor_xy"][column], record, frames, use, car))
    datatypes = [(name, np.int64 if i < 4 else np.float64) for i, name in enumerate(COLUMNS)]
    return np.array(all_rows, dtype=datatypes), radar


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return sha256_file(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    protocol = protocol_hash()
    paths, records, provenance = read_inputs()
    timestamp = min(record["timestamp_s"][0] for record in records.values())
    order = order_and_exclusions(records)
    reference = reference_checks(records, order)
    reference_overlap = {number: order[number][1]["evaluation_frames"] for number in order}
    reference_sha = write_json(OUT / "reference_checks.json", reference | provenance)
    print("Reference passed:", reference["passed"], "; evaluation frames:", sum(reference_overlap.values()))
    if args.reference_only:
        return
    data, radar = predictions(paths, records, order)
    attach_shuffled(data)
    radar_fields = ("all_peaks", "comparable", "coordinates_correct", "bounded_velocity")
    radar_totals = {name: sum(stats[name] for stats in radar.values()) for name in radar_fields}
    radar_ok = radar_totals["comparable"] > 0 and all(
        radar_totals[name] / radar_totals["comparable"] >= .99 for name in ("coordinates_correct", "bounded_velocity")
    )
    masks = nominal_conditions(np.where(np.isfinite(data["reference"]), data["reference"], data["nominal_reference"]))
    panels = {key: panel(data, mask, reference["passed"], timestamp, radar_ok) for key, mask in masks.items()}
    for name, item in panels.items():
        item["nominal_center_opportunities"] = totals(
            nominal_conditions(data["nominal_reference"])[name] & np.isin(data["sensor"], MAIN_SENSORS), data
        )
    report = {
        "protocol_sha256": protocol, **provenance, "reference_checks_sha256": reference_sha,
        "windows_sha256": write_rows(data), "v_max_mps": V_MAX, "period_mps": PERIOD,
        "radar_checks": {"passed": radar_ok, "totals": radar_totals, "members_by_sensor": radar},
        "panels": panels, "diagnostic_reference_gate": diagnostics(data, masks["first_fold"]),
    }
    write_json(OUT / "results.json", report)
    for name, item in panels.items():
        print(name, item["passed"], item["included"]["rows"], "rows in", item["blocks"], "blocks", item.get("mae_mps"))


if __name__ == "__main__":
    main()
