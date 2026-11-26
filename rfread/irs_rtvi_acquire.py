"""Acquire and decode a pinned IRS RTVI motion capture experiment."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile
import zlib

import numpy as np

from .irs_rtvi_rosbag import bag_index, point_cloud, selected_messages, trigger
from .operanet_acquire import BLOCK_BYTES, FigshareZip, write_member


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("D:/datasets/IRS_RTVI")
RESULTS_ROOT = ROOT / "results/physical_cycles"
DEFAULT_SEQUENCE = "mocap_difficult"
ROUNDS = {"mocap_difficult": 36, "mocap_dark_fast": 37}
SOURCE = {
    "record": "https://christopherdoer.github.io/datasets/irs_rtvi_datasets_iros2021",
    "archive": "irs_rtvi_datasets_2021.zip",
    "download_url": ("https://drive.usercontent.google.com/download?"
                     "id=11d3Lt0wBUGz1Psp7rbS27YBGGveK2OCD&export=download&confirm=t"),
    "size": 9_772_383_980,
}
# Decompressed size, compressed size, ZIP header offset, CRC32, SHA-256.
MEMBERS_BY_SEQUENCE = {
    "mocap_difficult": {
        "mocap_difficult.bag": (1_157_484_802, 831_736_970, 4_533_712_050, 0x614214F3,
                               "a6aaa8c69aa297ea891d80872c6484a8b317760fcd3dc6543a45aab0aa630267"),
        "mocap_difficult_gt.csv": (253_480, 98_128, 4_533_613_842, 0x4630C6B7,
                                  "5c323aa31f89347a71cf45af2da8ca52309a7f73dff990a7a75ed75afc6a000b"),
    },
    "mocap_dark_fast": {
        "mocap_dark_fast.bag": (1_153_848_762, 559_105_332, 5_365_713_121, 0x1909FD10,
                               "0a334b5efcb3fc9610c1b8be42cf51032a311241cc381a5bfc3c4c6e5c808ebb"),
        "mocap_dark_fast_gt.csv": (253_764, 98_364, 5_365_614_677, 0x77737A7D,
                                  "3707fd577dd9532244766552f699494fe9e495099ecbc45ad5894e17fed71e2a"),
    },
}
CALIBRATION_MEMBER = (254, 142, 619, 0x78DAA132,
                      "8a2adf2f0ac83fac34627ddfc59c19981ca7e0713977227b05712e8394337366")
SCAN_TOPIC = "/sensor_platform/radar/scan"
TRIGGER_TOPIC = "/sensor_platform/radar/trigger"
TOPICS = {SCAN_TOPIC: "sensor_msgs/PointCloud2", TRIGGER_TOPIC: "std_msgs/Header"}
POINT_FIELDS = {"x", "y", "z", "v_doppler_mps", "snr_db", "noise_db"}
CSV_COLUMNS = ("#time(ns),px,py,pz,qw,qx,qy,qz,vx,vy,vz,bwx,bwy,bwz,bax,bay,baz").split(",")


def sha_crc(path):
    hasher, checksum = hashlib.sha256(), 0
    with path.open("rb") as src:
        for block in iter(lambda: src.read(BLOCK_BYTES), b""):
            hasher.update(block)
            checksum = zlib.crc32(block, checksum)
    return hasher.hexdigest(), checksum


def acquire_sources(destination, offline, sequence=DEFAULT_SEQUENCE):
    members = {**MEMBERS_BY_SEQUENCE[sequence], "radar_calib.yaml": CALIBRATION_MEMBER}
    missing = [name for name in members if not (destination / name).is_file()]
    if missing:
        if offline:
            raise FileNotFoundError(f"Missing pinned member(s) in {destination}: {', '.join(missing)}")
        with FigshareZip(SOURCE) as remote, ZipFile(remote) as archive:
            for name in missing:
                size, compressed, offset, crc, sha = members[name]
                info = archive.getinfo(name)
                if (info.file_size, info.compress_size, info.header_offset, info.CRC) != (size, compressed, offset, crc):
                    raise ValueError(f"The official ZIP index changed for {name}.")
                print(f"Retrieving {name} ({compressed:,} compressed bytes).", flush=True)
                if write_member(remote, info, destination / name) != sha:
                    raise ValueError(f"SHA-256 mismatch for {name}.")

    records = {}
    for name, (size, compressed, offset, crc, sha) in members.items():
        path = destination / name
        if path.stat().st_size != size or (name not in missing and sha_crc(path) != (sha, crc)):
            raise ValueError(f"Local copy of {name} does not match its pinned CRC32 and SHA-256.")
        print(f"Verified {name}.", flush=True)
        records[name] = {
            "path": path.as_posix(), "bytes": size, "compressed_bytes": compressed,
            "zip_local_header_offset": offset, "crc32": f"{crc:08x}", "sha256": sha,
        }
    return records


def read_ground_truth(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows) != CSV_COLUMNS:
            raise ValueError("Unexpected ground-truth CSV columns.")
        stamps, values = [], []
        for line_number, row in enumerate(rows, 2):
            if len(row) != len(CSV_COLUMNS):
                raise ValueError(f"Invalid ground-truth CSV row {line_number}.")
            stamps.append(int(row[0]))
            values.append([float(value) for value in row[1:]])
    t = np.asarray(stamps, dtype=np.int64)
    v = np.asarray(values, dtype=np.float64)
    if len(t) < 2 or not np.all(np.diff(t) > 0) or not np.isfinite(v).all():
        raise ValueError("Ground-truth timestamps or values are invalid.")
    if np.max(np.abs(np.linalg.norm(v[:, 3:7], axis=1) - 1)) > 0.001:
        raise ValueError("Invalid ground-truth quaternion norms.")
    return {
        "gt_time_ns": t, "gt_position_xyz": v[:, :3], "gt_quaternion_wxyz": v[:, 3:7],
        "gt_velocity_xyz": v[:, 7:10], "gt_gyro_bias_xyz": v[:, 10:13], "gt_accel_bias_xyz": v[:, 13:16],
    }


def read_extrinsic(path):
    pattern = re.compile(r"(l_b_r_[xyz]|q_b_r_[xyzw]):\s*(\S+)\s*")
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        pair = pattern.fullmatch(line)
        if pair is None or pair[1] in values:
            raise ValueError("Unexpected archive calibration format.")
        values[pair[1]] = float(pair[2])
    translation = np.array([values[f"l_b_r_{axis}"] for axis in "xyz"])
    quaternion = np.array([values[f"q_b_r_{axis}"] for axis in "xyzw"])
    if not np.isfinite(translation).all() or abs(np.linalg.norm(quaternion) - 1) > 0.001:
        raise ValueError("Invalid archive calibration.")
    return {"radar_to_imu_translation_xyz": translation, "radar_to_imu_quaternion_xyzw": quaternion}


def header_arrays(prefix, rows):
    connection, record_ns, seq, header_ns, frame_id = zip(*rows)
    return {
        f"{prefix}_connection_id": np.asarray(connection, dtype=np.uint32),
        f"{prefix}_record_ns": np.asarray(record_ns, dtype=np.int64),
        f"{prefix}_header_ns": np.asarray(header_ns, dtype=np.int64),
        f"{prefix}_seq": np.asarray(seq, dtype=np.uint32),
        f"{prefix}_frame_id": np.asarray(frame_id, dtype=np.str_),
    }


def read_radar(path):
    scan_rows, trigger_rows, shapes, point_arrays = [], [], [], []
    compression_counts = Counter()
    layout = None
    with path.open("rb") as stream:
        connections, chunks, totals = bag_index(stream, TOPICS)
        for number, record_ns, payload in selected_messages(stream, chunks, compression_counts):
            if connections[number]["topic"] == TRIGGER_TOPIC:
                trigger_rows.append((number, record_ns, *trigger(payload)))
                continue
            header, message_layout, shape, points = point_cloud(payload)
            if layout is None:
                layout = message_layout
                columns = layout["fields"]
                if {col["name"] for col in columns} != POINT_FIELDS or any(
                    col["datatype"] != 7 or col["count"] != 1 for col in columns
                ):
                    raise ValueError(f"Unexpected published point fields: {columns!r}.")
            elif message_layout != layout:
                raise ValueError("PointCloud2 layout changed within the experiment.")
            scan_rows.append((number, record_ns, *header))
            shapes.append(shape)
            point_arrays.append(points.reshape(-1))
    if not scan_rows or not trigger_rows:
        raise ValueError("Selected bag contains no scans or triggers.")

    arrays = header_arrays("radar", scan_rows)
    arrays.update(header_arrays("trigger", trigger_rows))
    heights, widths, strides, dense = zip(*shapes)
    arrays.update({
        "radar_height": np.asarray(heights, dtype=np.uint32),
        "radar_width": np.asarray(widths, dtype=np.uint32),
        "radar_row_step": np.asarray(strides, dtype=np.uint32),
        "radar_is_dense": np.asarray(dense, dtype=np.bool_),
        "radar_offsets": np.cumsum([0, *(len(points) for points in point_arrays)], dtype=np.int64),
    })
    points = np.concatenate(point_arrays)
    arrays["radar_xyz"] = np.column_stack([points[axis] for axis in "xyz"]).astype(np.float32, copy=False)
    for key, field in (("doppler", "v_doppler_mps"), ("snr_db", "snr_db"), ("noise_db", "noise_db")):
        arrays[f"radar_{key}"] = points[field].astype(np.float32)

    scan_times, trigger_times = arrays["radar_header_ns"], arrays["trigger_header_ns"]
    if len(np.unique(scan_times)) != len(scan_times) or len(np.unique(trigger_times)) != len(trigger_times):
        raise ValueError("Duplicate scan or trigger headers prevent exact stamp matching.")
    triggers_by_time = {time: row for row, time in enumerate(trigger_times)}
    arrays["radar_trigger_index"] = np.array([triggers_by_time.get(time, -1) for time in scan_times], dtype=np.int64)
    bag = {
        "format": "ROS 1 bag V2.0",
        "connections": [dict(value, message_count=totals[key]) for key, value in sorted(connections.items())],
        "selected_chunks_by_compression": dict(sorted(compression_counts.items())),
        "scan_topic": SCAN_TOPIC, "trigger_topic": TRIGGER_TOPIC,
        "point_cloud_layout": layout,
        "native_range_present": False,
        "points": len(points),
    }
    return arrays, bag


def int_range(values):
    return [int(np.min(values)), int(np.max(values))]


def clock_metadata(arrays):
    metadata = {}
    for prefix in ("radar", "trigger"):
        header, record = arrays[f"{prefix}_header_ns"], arrays[f"{prefix}_record_ns"]
        metadata[prefix] = {
            "count": len(header), "frame_ids": np.unique(arrays[f"{prefix}_frame_id"]).tolist(),
            "header_range_ns": int_range(header), "record_range_ns": int_range(record),
            "positive_header_steps": int(np.count_nonzero(np.diff(header) > 0)),
            "median_header_step_ns": int(np.median(np.diff(header))),
            "record_minus_header_range_ns": int_range(record - header),
            "nonzero_record_minus_header": int(np.count_nonzero(record - header)),
        }
    matched = arrays["radar_trigger_index"]
    gt = arrays["gt_time_ns"]
    radar_t = arrays["radar_header_ns"]
    overlap = (radar_t >= gt[0]) & (radar_t <= gt[-1])
    metadata.update({
        "trigger_pairing": "exact header nanosecond equality",
        "matched_scan_count": int(np.count_nonzero(matched >= 0)),
        "unmatched_scan_rows": np.flatnonzero(matched < 0).tolist(),
        "unmatched_trigger_rows": np.setdiff1d(np.arange(len(arrays["trigger_header_ns"])), matched).tolist(),
        "gt": {"count": len(gt), "range_ns": int_range(gt), "median_step_ns": int(np.median(np.diff(gt))),
               "max_step_ns": int(np.max(np.diff(gt))), "scans_in_stamp_range": int(np.count_nonzero(overlap))},
    })
    return metadata


ARRAY_MEANINGS = {
    "radar_xyz": "native Cartesian detections in the radar frame, meters",
    "radar_doppler": "native signed v_doppler_mps",
    "radar_snr_db": "native snr_db",
    "radar_noise_db": "native noise_db",
    "radar_offsets": "cumulative point offsets including terminal offset",
    "radar_trigger_index": "index into trigger arrays matched by exact message stamp, or -1",
    "gt_time_ns": "author Vicon plus IMU ground truth integer timestamps in the IMU clock",
    "gt_position_xyz": "author ground truth IMU position in its gravity-aligned world frame",
    "gt_quaternion_wxyz": "author Hamilton quaternions for IMU to world rotation, as stored",
    "gt_velocity_xyz": "author ground truth IMU linear velocity in world axes",
    "gt_gyro_bias_xyz": "author ground truth gyroscope bias",
    "gt_accel_bias_xyz": "author ground truth accelerometer bias",
    "radar_to_imu_translation_xyz": "archive lever arm of radar origin expressed in IMU axes, meters",
    "radar_to_imu_quaternion_xyzw": "archive Hamilton quaternion for radar vectors to IMU, as stored",
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def acquire(destination, manifest, schema, offline, sequence=DEFAULT_SEQUENCE):
    members = acquire_sources(destination, offline, sequence)
    arrays, bag = read_radar(destination / f"{sequence}.bag")
    reference = read_ground_truth(destination / f"{sequence}_gt.csv")
    extrinsic = read_extrinsic(destination / "radar_calib.yaml")
    arrays.update(reference)
    arrays.update(extrinsic)
    cache = destination / "observations.npz"
    temporary = cache.with_suffix(".npz.part")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(cache)
    cache_sha, _ = sha_crc(cache)
    array_schema = {
        key: {"dtype": str(value.dtype), "shape": list(value.shape),
              **({"meaning": ARRAY_MEANINGS[key]} if key in ARRAY_MEANINGS else {})}
        for key, value in arrays.items()
    }
    write_json(schema, {
        "format_version": 1, "sequence": sequence, "cache_filename": cache.name,
        "point_slice": "radar_offsets[i]:radar_offsets[i+1]", "arrays": array_schema,
        "ros_timestamps": "header_ns comes from the message Header, record_ns comes from the bag record.",
        "scan_shape": "radar_height, radar_width, radar_row_step and radar_is_dense are native PointCloud2 metadata.",
        "native_range_present": False, "point_cloud_layout": bag["point_cloud_layout"],
    })
    write_json(manifest, {
        "sequence": sequence, "source": SOURCE, "members": members,
        "bag": bag, "clocks": clock_metadata(arrays),
        "gt_columns": CSV_COLUMNS, "archive_extrinsic": {key: row.tolist() for key, row in extrinsic.items()},
        "cache": {"path": cache.as_posix(), "bytes": cache.stat().st_size, "sha256": cache_sha,
                  "schema_file": schema.name},
    })
    print(f"Verified and decoded {cache}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", choices=tuple(ROUNDS), default=DEFAULT_SEQUENCE,
                        help="Pinned sequence and its associated round (default: %(default)s).")
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--schema", type=Path)
    parser.add_argument("--offline", action="store_true", help="Require the three verified local ZIP members.")
    args = parser.parse_args()
    number = ROUNDS[args.sequence]
    round_folder = RESULTS_ROOT / str(number)
    destination = args.destination or DATA_ROOT / f"round{number}"
    manifest = args.manifest or round_folder / "acquisition.json"
    schema = args.schema or round_folder / "schema.json"
    acquire(destination.resolve(), manifest.resolve(), schema.resolve(), args.offline, args.sequence)


if __name__ == "__main__":
    main()
