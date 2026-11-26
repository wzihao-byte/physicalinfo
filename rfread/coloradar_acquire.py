"""Decode the pinned ColoRadar Aspen episode into timestamped radar and reference arrays."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import zlib

import numpy as np
import requests
import zstandard
from google.protobuf import message_factory
from google.protobuf.descriptor_pb2 import FileDescriptorSet


REVISION = "bd0718d7be1d537fa2563744f7177044373d7625"
REPOSITORY = "https://huggingface.co/datasets/Voxel51/ColoRadar-Sample"
SEQUENCE = "aspen_run9"
SOURCE_NAME = f"{SEQUENCE}.fo.mcap"
SOURCE_URL = f"{REPOSITORY}/resolve/{REVISION}/data/{SOURCE_NAME}"
SOURCE_BYTES = 718_995_402
SOURCE_SHA256 = "5be9e95b22d3af43334871845d712a900f3c113b46aaff3e8f78a10e27fa5042"
DEFAULT_DATA = Path("D:/datasets/ColoRadar/round34")
DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "results/physical_cycles/34/acquisition.json"
MCAP_MAGIC = b"\x89MCAP0\r\n"
HEADER = struct.Struct("<BQ")
FOOTER = struct.Struct("<QQI")
MESSAGE = struct.Struct("<HIQQ")
CHUNK_PREFIX = struct.Struct("<QQQI")
TOPICS = {
    "/single-chip-radar-points": "radar",
    "/motion-capture": "mocap",
    "/ground-truth": "ground_truth",
    "/tf": "tf",
}
RADAR_FIELDS = ("x", "y", "z", "intensity", "range", "doppler")


def file_sha256(path):
    hasher = hashlib.sha256()
    with path.open("rb") as data:
        for block in iter(lambda: data.read(8 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def ensure_source(path):
    if path.is_file():
        if path.stat().st_size != SOURCE_BYTES or file_sha256(path) != SOURCE_SHA256:
            raise ValueError(f"Local MCAP does not match the pinned source: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".mcap.part")
    try:
        with requests.get(SOURCE_URL, headers={"Accept-Encoding": "identity"},
                          timeout=(15, 90), stream=True) as response:
            response.raise_for_status()
            if response.status_code != 200 or int(response.headers.get("Content-Length", -1)) != SOURCE_BYTES:
                raise ValueError("Full MCAP download did not return the published size.")
            hasher = hashlib.sha256()
            size = 0
            with temporary.open("wb") as handle:
                for block in response.iter_content(8 * 1024 * 1024):
                    handle.write(block)
                    hasher.update(block)
                    size += len(block)
            if size != SOURCE_BYTES or hasher.hexdigest() != SOURCE_SHA256:
                raise ValueError("Downloaded MCAP does not match the published size and SHA-256.")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def exact(handle, size):
    payload = handle.read(size)
    if len(payload) != size:
        raise ValueError(f"Incomplete MCAP record at byte {handle.tell() - len(payload)}.")
    return payload


def records(handle, stop):
    while handle.tell() < stop:
        opcode, size = HEADER.unpack(exact(handle, HEADER.size))
        if size > stop - handle.tell():
            raise ValueError("MCAP record crosses section boundary.")
        yield opcode, exact(handle, size)


def prefixed(handle, length_format="<I"):
    size = struct.unpack(length_format, exact(handle, struct.calcsize(length_format)))[0]
    return exact(handle, size)


def packed_string(handle):
    return prefixed(handle).decode("utf-8")


def read_summary(handle, length):
    footer_start = length - len(MCAP_MAGIC) - HEADER.size - FOOTER.size
    handle.seek(footer_start)
    opcode, size = HEADER.unpack(exact(handle, HEADER.size))
    if (opcode, size) != (2, FOOTER.size):
        raise ValueError("Missing MCAP footer.")
    summary_start, summary_offsets_start, _ = FOOTER.unpack(exact(handle, size))
    if exact(handle, len(MCAP_MAGIC)) != MCAP_MAGIC:
        raise ValueError("Missing closing MCAP magic.")
    if not len(MCAP_MAGIC) < summary_start <= summary_offsets_start <= footer_start:
        raise ValueError("MCAP has an invalid summary section.")

    schemas, channels, counts = {}, {}, {}
    handle.seek(summary_start)
    for opcode, payload in records(handle, summary_offsets_start):
        row = io.BytesIO(payload)
        if opcode == 3:
            schema_id = struct.unpack("<H", exact(row, 2))[0]
            schemas[schema_id] = packed_string(row), packed_string(row), prefixed(row)
        elif opcode == 4:
            channel_id, schema_id = struct.unpack("<HH", exact(row, 4))
            channels[channel_id] = schema_id, packed_string(row), packed_string(row)
        elif opcode == 11:
            fixed = struct.calcsize("<QHIIIIQQ")
            row.seek(fixed)
            field = io.BytesIO(prefixed(row))
            map_size = len(field.getvalue())
            if map_size % 10:
                raise ValueError("Invalid MCAP Statistics channel count map.")
            for _ in range(map_size // 10):
                counted_channel, count = struct.unpack("<HQ", exact(field, 10))
                counts[counted_channel] = count
    selected = {}
    for channel_id, (schema_id, topic, encoding) in channels.items():
        if topic not in TOPICS:
            continue
        name, schema_encoding, schema_bytes = schemas[schema_id]
        if encoding != "protobuf" or schema_encoding != "protobuf" or channel_id not in counts:
            raise ValueError(f"Missing expected protobuf schema or summary count for {topic}.")
        descriptors = FileDescriptorSet.FromString(schema_bytes).file
        message_class = message_factory.GetMessages(descriptors)[name]
        selected[channel_id] = topic, name, message_class, counts[channel_id]
    if {entry[0] for entry in selected.values()} != set(TOPICS) or len(selected) != len(TOPICS):
        raise ValueError("MCAP summary lacks the expected unique channels.")
    return selected, summary_start


def chunk_records(payload, decompressor, compression_counts):
    row = io.BytesIO(payload)
    _, _, size, crc = CHUNK_PREFIX.unpack(exact(row, CHUNK_PREFIX.size))
    compression = packed_string(row)
    compressed = prefixed(row, "<Q")
    if row.tell() != len(payload):
        raise ValueError("Trailing bytes in an MCAP chunk.")
    if compression == "zstd":
        data = decompressor.decompress(compressed, max_output_size=size)
    elif compression == "":
        data = compressed
    else:
        raise ValueError(f"Unsupported compression in the pinned MCAP: {compression!r}")
    if len(data) != size or (crc != 0 and zlib.crc32(data) != crc):
        raise ValueError("MCAP chunk size or CRC mismatch.")
    compression_counts[compression or "none"] = compression_counts.get(compression or "none", 0) + 1
    yield from records(io.BytesIO(data), len(data))


def measurement_timestamp(message):
    if not message.HasField("timestamp"):
        raise ValueError("Expected a timestamp in a selected MCAP message.")
    stamp = message.timestamp
    if not 0 <= stamp.nanos < 1_000_000_000:
        raise ValueError("Invalid nanosecond field.")
    return stamp.seconds * 1_000_000_000 + stamp.nanos


def xyz(value):
    return value.x, value.y, value.z


def quat(value):
    return value.x, value.y, value.z, value.w


def point_cloud(message):
    stride = message.point_stride
    names, offsets, numeric_types = [], [], []
    for field in message.fields:
        names.append(field.name)
        offsets.append(field.offset)
        enum = field.DESCRIPTOR.fields_by_name["type"].enum_type
        numeric_types.append(enum.values_by_number[field.type].name)
    if (set(names) != set(RADAR_FIELDS) or len(names) != len(RADAR_FIELDS) or
            numeric_types != ["FLOAT32"] * len(names) or stride <= 0 or len(message.data) % stride):
        raise ValueError("Unexpected native radar point-cloud layout.")
    dtype = np.dtype({"names": names, "formats": ["<f4"] * len(names),
                      "offsets": offsets, "itemsize": stride})
    parsed = np.frombuffer(message.data, dtype=dtype)
    data = np.column_stack([parsed[name] for name in RADAR_FIELDS])
    signature = stride, tuple(zip(names, offsets, numeric_types))
    return data, signature


def signed_range(values):
    return [int(values.min()), int(values.max())]


def summarize_times(arrays, prefix):
    time = arrays[f"{prefix}_time_ns"]
    offset_log = arrays[f"{prefix}_log_ns"] - time
    offset_publish = arrays[f"{prefix}_publish_ns"] - time
    step = np.diff(time)
    return {
        "messages": len(time),
        "measurement_time_ns_range": signed_range(time),
        "log_minus_measurement_ns": signed_range(offset_log),
        "publish_minus_measurement_ns": signed_range(offset_publish),
        "backward_measurement_steps": int((step < 0).sum()),
        "zero_measurement_steps": int((step == 0).sum()),
        "median_measurement_step_ns": float(np.median(step)) if len(step) else None,
    }


def nearest_time_stats(source, reference):
    reference = np.unique(reference)
    in_range = (source >= reference[0]) & (source <= reference[-1])
    offset = np.searchsorted(reference, source)
    left = reference[np.maximum(offset - 1, 0)]
    right = reference[np.minimum(offset, len(reference) - 1)]
    nearest = np.minimum(abs(source - left), abs(right - source))
    bracket = right - left
    bracket[(source == left) | (source == right)] = 0
    return {
        "covered_radar_frames": int(in_range.sum()),
        "measurement_bracket_span_ms": {
            "median": float(np.median(bracket[in_range]) / 1e6) if in_range.any() else None,
            "max": float(bracket[in_range].max() / 1e6) if in_range.any() else None,
            "over_100ms": int((bracket[in_range] > 100_000_000).sum()),
        },
        "nearest_measurement_gap_ms": {
            "median": float(np.median(nearest[in_range]) / 1e6) if in_range.any() else None,
            "max": float(nearest[in_range].max() / 1e6) if in_range.any() else None,
        },
    }


def ingest(source):
    arrays = {prefix: {} for prefix in TOPICS.values()}
    fields_signature = None
    points = []
    counts, compression_counts = {}, {}
    decompressor = zstandard.ZstdDecompressor()
    with source.open("rb") as handle:
        if exact(handle, len(MCAP_MAGIC)) != MCAP_MAGIC:
            raise ValueError("Missing opening MCAP magic.")
        selected, summary_start = read_summary(handle, source.stat().st_size)
        handle.seek(len(MCAP_MAGIC))
        for opcode, payload in records(handle, summary_start):
            rows = (chunk_records(payload, decompressor, compression_counts)
                    if opcode == 6 else ((opcode, payload),))
            for code, body in rows:
                if code != 5:
                    continue
                channel_id, _, log_ns, publish_ns = MESSAGE.unpack_from(body)
                if channel_id not in selected:
                    continue
                topic, _, message_class, _ = selected[channel_id]
                prefix = TOPICS[topic]
                count = counts.get(channel_id, 0)
                counts[channel_id] = count + 1
                message = message_class.FromString(body[MESSAGE.size:])
                row = {"time_ns": measurement_timestamp(message), "log_ns": log_ns,
                       "publish_ns": publish_ns}
                if prefix == "tf":
                    row.update(parent=message.parent_frame_id, child=message.child_frame_id,
                               xyz=xyz(message.translation), quat_xyzw=quat(message.rotation))
                else:
                    row.update(frame=message.frame_id, xyz=xyz(message.pose.position),
                               quat_xyzw=quat(message.pose.orientation))
                    if prefix == "radar":
                        cloud, signature = point_cloud(message)
                        if fields_signature is not None and fields_signature != signature:
                            raise ValueError("Radar point layout changed within the episode.")
                        fields_signature = signature
                        points.append(cloud)
                        row = {"pose_xyz": row.pop("xyz"), "pose_quat_xyzw": row.pop("quat_xyzw"), **row}
                store = arrays[prefix]
                for name, value in row.items():
                    store.setdefault(name, []).append(value)
    for channel_id, (topic, _, _, expected) in selected.items():
        if counts.get(channel_id, 0) != expected or expected == 0:
            raise ValueError(f"Incomplete extraction for {topic}.")
    packed = {f"{prefix}_{name}": np.asarray(value) for prefix, fields in arrays.items()
              for name, value in fields.items()}
    all_points = np.concatenate(points, axis=0)
    packed.update(radar_offsets=np.cumsum([0, *(len(cloud) for cloud in points)], dtype=np.int64),
                  radar_xyz=all_points[:, :3], radar_intensity=all_points[:, 3],
                  radar_range_m=all_points[:, 4], radar_doppler_mps=all_points[:, 5])
    manifest = {"channels": {}, "chunks_by_compression": compression_counts}
    for channel_id, (topic, schema, _, _) in selected.items():
        prefix = TOPICS[topic]
        details = summarize_times(packed, prefix)
        if prefix == "tf":
            details["parent_child"] = [[str(parent), str(child)] for parent, child in
                                       sorted(set(zip(packed["tf_parent"], packed["tf_child"])))]
            details["transforms"] = [
                {"parent": str(parent), "child": str(child), "translation_m": translation.tolist(),
                 "rotation_quat_xyzw": rotation.tolist()}
                for parent, child, translation, rotation in zip(packed["tf_parent"], packed["tf_child"],
                    packed["tf_xyz"], packed["tf_quat_xyzw"])
            ]
        else:
            details["frame_ids"] = np.unique(packed[f"{prefix}_frame"]).tolist()
            if prefix in ("mocap", "ground_truth"):
                time = packed[f"{prefix}_time_ns"]
                same_time = np.diff(time) == 0
                same_pose = (np.all(np.diff(packed[f"{prefix}_xyz"], axis=0) == 0, axis=1)
                             & np.all(np.diff(packed[f"{prefix}_quat_xyzw"], axis=0) == 0, axis=1))
                details["unique_measurement_times"] = len(np.unique(time))
                details["adjacent_duplicates_with_different_pose"] = int((same_time & ~same_pose).sum())
        manifest["channels"][topic] = {"id": channel_id, "schema": schema, **details}
    manifest["radar_points"] = {
        "count": len(all_points), "empty_frames": int((np.diff(packed["radar_offsets"]) == 0).sum()),
        "nonfinite_points": int((~np.isfinite(all_points).all(axis=1)).sum()),
        "point_stride_bytes": fields_signature[0],
        "packed_fields": [{"name": name, "offset_bytes": offset, "type": kind}
                          for name, offset, kind in fields_signature[1]],
        "frames_embedded_pose_exact_identity":
            int((np.all(packed["radar_pose_xyz"] == (0, 0, 0), axis=1)
                 & np.all(packed["radar_pose_quat_xyzw"] == (0, 0, 0, 1), axis=1)).sum()),
        "position_order": ["x", "y", "z"],
        "range_units": "m",
        "range_minus_position_norm_max_abs_m":
            float(np.max(abs(packed["radar_range_m"] - np.linalg.norm(packed["radar_xyz"], axis=1)))),
        "doppler_units": "m/s",
    }
    manifest["timing_overlap"] = {
        prefix: nearest_time_stats(packed["radar_time_ns"], packed[f"{prefix}_time_ns"])
        for prefix in ("mocap", "ground_truth")
    }
    return packed, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_DATA / SOURCE_NAME)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA / "observations.npz")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    source, output, manifest_path = (value.resolve() for value in (args.source, args.output, args.manifest))
    if len({source, output, manifest_path}) != 3:
        parser.error("Source, output, and manifest paths must differ.")
    ensure_source(source)
    observations, diagnostics = ingest(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".npz.part")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **observations)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    manifest = {
        "sequence": SEQUENCE,
        "source": {"revision": REVISION, "url": SOURCE_URL, "path": source.as_posix(),
                   "size_bytes": SOURCE_BYTES, "sha256": SOURCE_SHA256},
        "cache": {"path": output.as_posix(), "sha256": file_sha256(output),
                  "size_bytes": output.stat().st_size, "time_fields_units": "ns",
                  "quaternion_order": ["x", "y", "z", "w"],
                  "arrays": {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                             for name, value in observations.items()}},
        **diagnostics,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    manifest_path.write_text(manifest_text, encoding="utf-8")
    print(f"Verified and cached {diagnostics['channels']['/single-chip-radar-points']['messages']} radar frames and "
          f"{diagnostics['channels']['/motion-capture']['messages']} Vicon poses.")


if __name__ == "__main__":
    main()
