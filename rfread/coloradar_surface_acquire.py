"""Split the local ColoRadar Aspen run into independent LiDAR and radar caches."""

import argparse
import json
from pathlib import Path

import numpy as np
import zstandard

from . import coloradar_acquire as source_reader


ROOT = Path(__file__).resolve().parents[1]
ROUND34 = ROOT / "results/physical_cycles/34"
OUT = ROOT / "results/physical_cycles/41/acquisition.json"
DESTINATION = Path("D:/datasets/ColoRadar/round41")
TOPICS = {"/lidar-points": "lidar", "/cascade-radar-points": "cascade"}
CLOUD_LAYOUTS = {
    "lidar": ("os1_lidar", 20, (
        ("x", 0, "FLOAT32"), ("y", 4, "FLOAT32"), ("z", 8, "FLOAT32"), ("intensity", 12, "FLOAT32"),
        ("reflectivity", 16, "UINT16"), ("ring", 18, "UINT8"),
    )),
    "cascade": ("cascade_link", 20, (
        ("x", 0, "FLOAT32"), ("y", 4, "FLOAT32"), ("z", 8, "FLOAT32"), ("intensity", 12, "FLOAT32"),
        ("doppler", 16, "FLOAT32"),
    )),
    "single": ("base_radar_link", 24, (
        ("x", 0, "FLOAT32"), ("y", 4, "FLOAT32"), ("z", 8, "FLOAT32"), ("intensity", 12, "FLOAT32"),
        ("range", 16, "FLOAT32"), ("doppler", 20, "FLOAT32"),
    )),
}
POSE_FIELDS = ("time_ns", "xyz", "quat_xyzw")
TF_FIELDS = ("parent", "child", "xyz", "quat_xyzw")


def cloud_metadata(message):
    fields = []
    for field in message.fields:
        enum = field.DESCRIPTOR.fields_by_name["type"].enum_type
        fields.append((field.name, field.offset, enum.values_by_number[field.type].name))
    return message.frame_id, message.point_stride, tuple(fields)


def xyz_array(message, prefix):
    if cloud_metadata(message) != CLOUD_LAYOUTS[prefix]:
        raise ValueError(f"Unexpected {prefix} frame, point stride, or layout")
    if (source_reader.xyz(message.pose.position) != (0, 0, 0)
            or source_reader.quat(message.pose.orientation) != (0, 0, 0, 1)):
        raise ValueError(f"Unexpected local point-cloud pose for {prefix}")
    stride = message.point_stride
    point_count, remainder = divmod(len(message.data), stride)
    if remainder:
        raise ValueError(f"Partial {prefix} point")
    return np.ndarray((point_count, 3), dtype="<f4", buffer=message.data, strides=(stride, 4)).copy()


def scan_summary(handle, size):
    earlier_topics = source_reader.TOPICS
    source_reader.TOPICS = TOPICS
    try:
        return source_reader.read_summary(handle, size)
    finally:
        source_reader.TOPICS = earlier_topics


def decode_clouds(path):
    frames = {name: [] for name in TOPICS.values()}
    clouds = {name: [] for name in TOPICS.values()}
    statistics = {}
    decompressor = zstandard.ZstdDecompressor()
    with path.open("rb") as handle:
        if source_reader.exact(handle, len(source_reader.MCAP_MAGIC)) != source_reader.MCAP_MAGIC:
            raise ValueError("Missing ColoRadar MCAP magic")
        channels, summary_start = scan_summary(handle, path.stat().st_size)
        handle.seek(len(source_reader.MCAP_MAGIC))
        for opcode, payload in source_reader.records(handle, summary_start):
            rows = (source_reader.chunk_records(payload, decompressor, statistics)
                    if opcode == 6 else ((opcode, payload),))
            for code, body in rows:
                if code != 5:
                    continue
                channel, _, logged, published = source_reader.MESSAGE.unpack_from(body)
                if channel not in channels:
                    continue
                topic, _, message_class, _ = channels[channel]
                prefix = TOPICS[topic]
                message = message_class.FromString(body[source_reader.MESSAGE.size:])
                stamp = source_reader.measurement_timestamp(message)
                frames[prefix].append((stamp, logged, published))
                clouds[prefix].append(xyz_array(message, prefix))

    packed = {}
    for topic, _, _, expected in channels.values():
        prefix = TOPICS[topic]
        if len(frames[prefix]) != expected:
            raise ValueError(f"Missing scans in {topic}")
        capture = np.asarray(frames[prefix], dtype=np.int64)
        if np.any(np.diff(capture[:, 0]) <= 0):
            raise ValueError(f"Expected unique, monotonic {topic} scan timestamps")
        packed[prefix] = {
            f"{prefix}_time_ns": capture[:, 0],
            f"{prefix}_log_ns": capture[:, 1],
            f"{prefix}_publish_ns": capture[:, 2],
            f"{prefix}_offsets": np.cumsum([0, *(len(frame) for frame in clouds[prefix])], dtype=np.int64),
            f"{prefix}_xyz": np.concatenate(clouds.pop(prefix), axis=0),
        }
    return packed


def artifact(path, digest=None):
    return {
        "path": path.as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": digest or source_reader.file_sha256(path),
    }


def checked_artifact(entry):
    path = Path(entry["path"])
    actual = artifact(path)
    if any(actual[key] != entry[key] for key in ("size_bytes", "sha256")):
        raise ValueError(f"Pinned round 34 source differs on disk: {path}")
    return path, actual


def write_archive(path, arrays):
    temporary = path.with_suffix(".npz.part")
    try:
        with temporary.open("wb") as handle:
            np.savez(handle, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Wrote {path}", flush=True)


def write_timestamps(destination):
    lidar_path = destination / "lidar.npz"
    radar_path = destination / "radar.npz"
    with np.load(lidar_path, allow_pickle=False) as lidar, np.load(radar_path, allow_pickle=False) as radar:
        clocks = {
            "lidar_time_ns": lidar["lidar_time_ns"],
            "single_time_ns": radar["single_time_ns"],
            "cascade_time_ns": radar["cascade_time_ns"],
        }
    path = destination / "timestamps.npz"
    write_archive(path, clocks)
    return artifact(path) | {"keys": list(clocks)}


def write_manifest(path, info):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.part")
    try:
        temporary.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def acquire(destination, manifest):
    previous = json.loads((ROUND34 / "acquisition.json").read_bytes())
    raw, raw_info = checked_artifact(previous["source"])
    cache_path, cache_info = checked_artifact(previous["cache"])
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Extracting LiDAR and cascade XYZ from {raw}", flush=True)
    packed = decode_clouds(raw)
    lidar_path = destination / "lidar.npz"
    radar_path = destination / "radar.npz"
    with np.load(cache_path, allow_pickle=False) as previous_cache:
        poses = {
            f"{prefix}_{name}": previous_cache[f"{prefix}_{name}"]
            for prefix in ("mocap", "ground_truth") for name in POSE_FIELDS
        }
        transforms = {f"tf_{name}": previous_cache[f"tf_{name}"] for name in TF_FIELDS}
        write_archive(lidar_path, packed.pop("lidar") | poses | transforms)
        single = {
            f"single_{name}": previous_cache[f"radar_{name}"]
            for name in ("time_ns", "log_ns", "publish_ns", "offsets", "xyz")
        }
    write_archive(radar_path, packed["cascade"] | single)

    calibration_path = ROUND34 / "reference_calibration.json"
    channels = {}
    for prefix, layout in CLOUD_LAYOUTS.items():
        frame, stride, fields = layout
        channels[prefix] = {
            "topic": "/single-chip-radar-points" if prefix == "single" else next(
                topic for topic, key in TOPICS.items() if key == prefix),
            "schema": "foxglove.PointCloud",
            "frame_id": frame,
            "native_point_stride_bytes": stride,
            "native_fields": fields,
            "retained_point_fields": ["x", "y", "z"],
        }
    info = {
        "sequence": previous["sequence"],
        "source": raw_info | {"url": previous["source"]["url"], "revision": previous["source"]["revision"]},
        "round34_reference_source": cache_info,
        "round34_reference_registration": artifact(calibration_path),
        "lidar": artifact(lidar_path),
        "radar": artifact(radar_path),
        "channels": channels,
        "static_transforms": previous["channels"]["/tf"]["transforms"],
        "clock_unit": "int64 Unix nanoseconds",
        "point_layout": "float32 XYZ in each native sensor frame. Repeated per-scan offsets preserve empty scans.",
        "split": "lidar.npz holds LiDAR, poses, and static transforms. radar.npz holds both radar streams.",
        "pose_channels": {"/motion-capture": "mocap", "/ground-truth": "ground_truth"},
        "quaternion_order": ["x", "y", "z", "w"],
        "record": "https://huggingface.co/datasets/Voxel51/ColoRadar-Sample",
        "primary_reference": "https://doi.org/10.1177/02783649211068535",
        "timestamps": write_timestamps(destination),
    }
    write_manifest(manifest, info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    parser.add_argument("--manifest", type=Path, default=OUT)
    args = parser.parse_args()
    acquire(args.destination.resolve(), args.manifest.resolve())


if __name__ == "__main__":
    main()
