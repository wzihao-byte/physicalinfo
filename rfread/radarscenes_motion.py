"""Infer rear-axle longitudinal speed and yaw rate from raw radar Doppler."""

import csv
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from .operanet_observations import sha256_file
from .widar_fixed_term import RESULTS

OUT = RESULTS / "32"
SEQUENCES = (4, 17, 31, 49, 54, 81, 90, 96, 103, 116, 121, 158)
WINDOW_US = 120_000
METHODS = ("full", "angle_shuffle", "speed_only", "mirrored_mount", "masked", "time_shift", "ols")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def member(entry):
    path = Path(entry["path"])
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"Member hash mismatch: {path}")
    return path


def reference_at(odom, middle):
    times, signals = odom
    offsets = np.array([0, -60_000, 60_000, -200_000, 200_000]) + middle
    right = np.searchsorted(times, offsets, side="right")
    if (right == 0).any() or (right == len(times)).any() or (times[right]-times[right-1] > 200_000).any():
        return None
    interpolation = (offsets - times[right-1]) / (times[right] - times[right-1])
    values = signals[right-1] + interpolation[:, None] * (signals[right] - signals[right-1])
    motion = values[:3, 3:5]
    pose_velocity = (values[-1, :3] - values[-2, :3]) / .4
    yaw = values[0, 2]
    velocity_x = np.dot(pose_velocity[:2], [np.cos(yaw), np.sin(yaw)])
    return motion, np.array([velocity_x, pose_velocity[2]])


def fit(design, signal, base, repeats):
    weight = base
    for j in range(repeats+1):
        scale = np.sqrt(weight)
        beta = np.linalg.lstsq(design * scale[:, None], signal * scale, rcond=None)[0]
        if j < repeats:
            residual = abs(signal - design @ beta)
            weight = base * (.75 / np.maximum(.75, residual))
    return beta


def shuffle_within_scan(doppler, times, ids, rng):
    shuffled = doppler.copy()
    order = np.lexsort((times, ids))
    cuts = np.flatnonzero((np.diff(times[order]) != 0) | (np.diff(ids[order]) != 0)) + 1
    for indices in np.split(order, cuts):
        shuffled[indices] = rng.permutation(doppler[indices])
    return shuffled


HELD_MODELS = ("full", "speed_only", "angle_shuffle", "mirrored_mount")


def held_radar_residuals(design, mirror_design, raw, mixed, ids, base):
    """Predict each radar from other units and return median absolute residuals."""
    errors = np.full((4, len(HELD_MODELS)), np.nan)
    if len(np.unique(ids)) != 4:
        return errors
    for sensor in range(1, 5):
        test = ids == sensor
        train = ~test
        geometry = design[train]
        source_weight = base[train]
        if np.linalg.cond(geometry * np.sqrt(source_weight)[:, None]) > 30:
            continue
        prediction = [design[test] @ fit(geometry, raw[train], source_weight, 6),
                      design[test, :1] @ fit(geometry[:, :1], raw[train], source_weight, 6),
                      design[test] @ fit(geometry, mixed[train], source_weight, 6),
                      mirror_design[test] @ fit(mirror_design[train], raw[train], source_weight, 6)]
        errors[sensor-1] = np.median(abs(np.array(prediction) - raw[test]), axis=1)
    return errors


def windows(path, mount, rng, *, audit_held_out=False):
    with h5py.File(path) as hf:
        detections = hf["radar_data"].fields(["timestamp", "sensor_id", "azimuth_sc", "vr", "label_id"])[:]
        reference = hf["odometry"][:]
    if not np.isin(detections["sensor_id"], range(1, 5)).all():
        raise ValueError(f"Unknown radar ID: {path}")
    timestamps = reference["timestamp"]
    values = np.column_stack([reference[key] for key in ("x_seq", "y_seq", "yaw_seq", "vx", "yaw_rate")]).astype(float)
    values[:, 2] = np.unwrap(values[:, 2])
    if (np.diff(timestamps) <= 0).any() or not np.isfinite(values).all():
        raise ValueError(f"Odometry does not provide a continuous finite time series: {path}")
    reference = timestamps, values
    sample = detections[np.isfinite(detections["vr"]) & np.isfinite(detections["azimuth_sc"])]
    sample = sample[np.argsort(sample["timestamp"], kind="stable")]
    origin = int(detections["timestamp"].min())
    bins = (sample["timestamp"] - origin) // WINDOW_US
    cuts = np.flatnonzero(np.diff(bins)) + 1
    counts = Counter(raw_detections=len(detections), finite_detections=len(sample),
                     observed_time_windows=len(cuts)+1, reference_samples=len(timestamps))
    archive = []
    held_out = []
    for measurements in np.split(sample, cuts):
        ids = measurements["sensor_id"]
        rank_counts = np.bincount(ids, minlength=5)
        use = rank_counts >= 8
        if np.count_nonzero(use[1:]) < 3:
            counts["few_radars"] += 1
            continue
        measurements = measurements[use[ids]]
        ids = measurements["sensor_id"]
        stamp = origin + WINDOW_US * ((int(measurements["timestamp"][0])-origin)//WINDOW_US) + WINDOW_US//2
        x, y, yaw = mount[ids].T
        theta = measurements["azimuth_sc"] + yaw
        c, s = np.cos(theta), np.sin(theta)
        design = np.column_stack((c, -y*c + x*s))
        base = 1.0/rank_counts[ids]
        shape = np.linalg.cond(design * np.sqrt(base)[:, None])
        if shape > 30:
            counts["poor_condition"] += 1
            continue
        aligned = reference_at(reference, stamp)
        if aligned is None:
            counts["no_reference"] += 1
            continue
        odom, pose = aligned
        raw = -measurements["vr"].astype(float)
        mixed = shuffle_within_scan(raw, measurements["timestamp"], ids, rng)
        full = fit(design, raw, base, 6)
        speed = fit(design[:, :1], raw, base, 6)[0]
        mirror_design = np.column_stack((c, y*c + x*s))
        mirror = fit(mirror_design, raw, base, 6)
        predicted = np.stack((full, fit(design, mixed, base, 6), [speed, 0.],
                              mirror, np.zeros(2), np.zeros(2), fit(design, raw, base, 0)))
        if audit_held_out:
            held_out.append(held_radar_residuals(design, mirror_design, raw, mixed, ids, base))
        moving_fraction = np.mean(measurements["label_id"] != 11)
        archive.append((stamp, shape, len(measurements), int(use[1:].sum()), moving_fraction, odom, pose, predicted))
    if not archive:
        raise ValueError(f"No eligible windows: {path}")
    stamp, condition, points, sensors, dynamic, odom, pose, prediction = map(np.asarray, zip(*archive))
    shifted = np.roll(np.arange(len(stamp)), len(stamp)//2)
    prediction[:, METHODS.index("time_shift")] = prediction[shifted, METHODS.index("full")]
    paired = abs(stamp - stamp[shifted]) >= 5e6
    counts["fitted_windows"] = len(stamp)
    counts["paired_windows"] = int(paired.sum())
    counts["odometry_sample_interval_p50_s"] = float(np.median(np.diff(timestamps))/1e6)
    counts["point_label_stationary_fraction"] = float(np.mean(detections["label_id"] == 11))
    data = {"stamp": stamp, "condition": condition, "points": points, "sensors": sensors,
            "moving_fraction": dynamic, "odom": odom, "pose": pose, "prediction": prediction, "paired": paired,
            "shifted_stamp": stamp[shifted]}
    if audit_held_out:
        data['held_radar_mae'] = np.stack(held_out)
    return data, dict(counts)


def select(data, panel):
    nominal = data["odom"][:, 0]
    base = data["paired"]
    if panel == "speed":
        return base & (abs(nominal[:, 0]) >= .5)
    if panel == "turn":
        return base & (abs(nominal[:, 1]) >= .06)
    if panel == "dynamic":
        return base & (data["moving_fraction"] >= .20)
    return base & (abs(nominal[:, 0]) < .15) & (abs(nominal[:, 1]) < .015)


def boot(values, draws):
    return [float(values.mean()), *np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()]


def evaluate(files, panel):
    motion_idx = 0 if panel == "speed" else 1
    info, summary = {}, {}
    for seq, data in files.items():
        use = select(data, panel)
        odom = data["odom"][use, 0]
        pred = data["prediction"][use]
        count = len(odom)
        info[seq] = {"window_count": count}
        if not count:
            continue
        if panel in ("dynamic", "stationary"):
            error = abs(pred - odom[:, None]).mean(axis=0)
            info[seq]["full_mae_speed_yaw"] = error[METHODS.index("full")].tolist()
            info[seq]["ols_mae_speed_yaw"] = error[METHODS.index("ols")].tolist()
            if panel == "stationary":
                full = pred[:, METHODS.index("full")]
                info[seq]["full_false_motion"] = [float((abs(full[:, 0]) >= .5).mean()),
                                                   float((abs(full[:, 1]) >= .06).mean())]
            continue
        primary = pred[:, :, motion_idx]
        ground = odom[:, motion_idx, None]
        errors = abs(primary - ground).mean(axis=0)
        matches = (np.sign(primary) == np.sign(ground)).mean(axis=0)
        alternate = data["odom"][use, 1:3, motion_idx]
        timing = abs(primary[:, :1] - alternate).mean(axis=0)
        info[seq] |= {"mae": dict(zip(METHODS, errors.tolist())), "sign_hit": dict(zip(METHODS, matches.tolist())),
                      "offset_mae_full_minus60_plus60": timing.tolist()}
    if panel in ("dynamic", "stationary"):
        supported = [data for data in info.values() if data["window_count"]]
        if supported:
            for key in supported[0].keys() - {"window_count"}:
                summary[key] = np.mean([data[key] for data in supported], axis=0).tolist()
        return {"summary": summary, "by_sequence": info, "windows": sum(v["window_count"] for v in info.values())}

    eligible = [seq for seq, record in info.items() if record["window_count"] >= 20]
    gains, passed = {}, False
    if eligible:
        rng = np.random.default_rng(32091)
        draws = rng.integers(len(eligible), size=(10000, len(eligible)))
        estimates = {key: np.array([info[seq]["mae"][key] for seq in eligible]) for key in METHODS}
        direction = {key: np.array([info[seq]["sign_hit"][key] for seq in eligible]) for key in METHODS}
        full = estimates["full"]
        summary = {"mae": {k: boot(v, draws) for k, v in estimates.items()},
                   "sign_hit": {k: boot(v, draws) for k, v in direction.items()},
                   "full_offset_mae": [boot(np.array([info[seq]["offset_mae_full_minus60_plus60"][i]
                                                     for seq in eligible]), draws) for i in (0, 1)]}
        gains = {k: boot(v - full, draws) for k, v in estimates.items() if k != "full"}
        controls = ("masked", "angle_shuffle", "time_shift") if panel == "speed" else ("speed_only", "angle_shuffle")
        passed = (len(eligible) >= (8 if panel == "speed" else 6)
                  and min(gains[key][1] for key in controls) > 0
                  and (panel == "speed" or summary["sign_hit"]["full"][1] > .50))
    return {"summary": summary, "by_sequence": info, "eligible_sequences": eligible, "mae_gain": gains,
            "passed": passed, "eligible_windows": sum(info[seq]["window_count"] for seq in eligible)}


def write_trials(files, path=None):
    if path is None:
        path = OUT / "windows.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        write = csv.writer(handle)
        write.writerow(["sequence", "center_us", "shift_reference_center_us", "points", "sensors", "condition",
                        "moving_label_fraction", "paired", "speed_ref_mps", "yaw_ref_radps",
                        "speed_ref_minus60", "yaw_ref_minus60", "speed_ref_plus60", "yaw_ref_plus60",
                        "speed_pose_check", "yaw_pose_check",
                        *(f"{key}_{quantity}" for key in METHODS for quantity in ("speed_mps", "yaw_radps"))])
        for seq, data in files.items():
            for i in range(len(data["stamp"])):
                write.writerow([seq, data["stamp"][i], data["shifted_stamp"][i], data["points"][i], data["sensors"][i],
                                data["condition"][i], data["moving_fraction"][i], int(data["paired"][i]),
                                *data["odom"][i].ravel(), *data["pose"][i], *data["prediction"][i].ravel()])
    return sha256_file(path)


def main():
    digest = sha256_file(OUT / "protocol.md")
    if digest != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol digest mismatch")
    acquisition_path = OUT / "acquisition.json"
    sources = load_json(acquisition_path)["members"]
    sensors = load_json(member(sources["sensors"]))
    if {row["id"] for row in sensors.values()} != {1, 2, 3, 4}:
        raise ValueError("Official installation model must have four distinct radar IDs")
    mount = np.zeros((5, 3))
    for row in sensors.values():
        mount[row["id"]] = [row["x"], row["y"], row["yaw"]]
    rng = np.random.default_rng(32019)
    files, quality = {}, {}
    for sequence in SEQUENCES:
        files[sequence], quality[sequence] = windows(member(sources[str(sequence)]), mount, rng)
        print(sequence, quality[sequence]["paired_windows"], flush=True)
    diffs = np.concatenate([abs(data["pose"] - data["odom"][:, 0]) for data in files.values()])
    checks = {"count": len(diffs), "speed_yaw_median_abs_difference": np.median(diffs, axis=0).tolist(),
              "speed_yaw_abs_difference_p95": np.quantile(diffs, .95, axis=0).tolist()}
    result = {"protocol_sha256": digest, "acquisition_sha256": sha256_file(acquisition_path),
              "windows_sha256": write_trials(files), "input_quality": quality, "reference_consistency": checks,
              "panels": {part: evaluate(files, part) for part in ("speed", "turn", "dynamic", "stationary")}}
    (OUT / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                      encoding="utf-8")
    for panel in ("speed", "turn"):
        entry = result["panels"][panel]
        print(panel, entry["passed"], entry["summary"].get("mae", {}))


if __name__ == "__main__":
    main()
