"""Decode Ulm CFAR MAT tables to one lossless numeric observation cache per member."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
from matio import load_from_mat
from matio.utils.matclass import MatlabCanonicalEmpty

from .operanet_observations import ROOT, sha256_file


MANIFEST = ROOT / "results/physical_cycles/35/acquisition.json"
SCHEMA = MANIFEST.with_name("schema.json")
SCHEMA_VERSION = 1
RADAR_FIELDS = ("amplitude", "rcs_db", "range", "velocity", "doa_deg", "doa_rad", "x", "y", "snr_db")
GROUND_SCALARS = (
    "match", "width", "length", "area", "yaw_angle_deg", "yaw_angle_rad", "yaw_rate_deg", "yaw_rate_rad",
)
GROUND_VECTORS = ("ref_point", "vel", "accel")
DECODER_DEPENDENCIES = ("mat-io", "numpy", "scipy", "pandas", "h5py", "pyarrow")


def decode_ground(ground):
    if any(len(frame) != 2 for frame in ground):
        raise ValueError("Expected exactly two ground-truth rows per frame")
    ground_arrays = {
        f"ground_{name}": np.stack([frame[name].to_numpy(dtype=np.float64) for frame in ground])
        for name in GROUND_SCALARS
    }
    for name in GROUND_VECTORS:
        columns = [f"{name}_{i}" for i in (1, 2, 3)]
        ground_arrays[f"ground_{name}"] = np.stack([frame[columns].to_numpy(dtype=np.float64) for frame in ground])
    vertices = [
        [shape.properties["any"]["Vertices"][0, 0] for shape in frame["polyshape"]]
        for frame in ground
    ]
    ground_arrays["ground_vertices"] = np.asarray(vertices, dtype=np.float64)
    if ground_arrays["ground_vertices"].shape != (len(ground), 2, 4, 2):
        raise ValueError("Expected four published planar vertices per vehicle")
    status = [frame["status"].tolist() for frame in ground]
    if any(value is not None and not isinstance(value, str) for row in status for value in row):
        raise ValueError("Unexpected ground-truth status encoding")
    ground_arrays["ground_status"] = np.asarray([
        ["" if value is None else value for value in row] for row in status
    ], dtype=str)
    ground_arrays["ground_status_missing"] = np.asarray([[value is None for value in row] for row in status])
    return ground_arrays


def decode_targets(data, sensor_ids):
    fields = list(RADAR_FIELDS)
    all_targets = []
    all_flags = []
    all_peak_ids = []
    offsets = [0]
    peak_offsets = [0]
    target_columns = [f"target_list_{sensor}" for sensor in sensor_ids]
    peak_columns = [f"te_peak_ids_{sensor}" for sensor in sensor_ids]
    for target_tables, frame_peak_ids in zip(
        data[target_columns].itertuples(index=False, name=None), data[peak_columns].itertuples(index=False, name=None),
        strict=True,
    ):
        for table, ids in zip(target_tables, frame_peak_ids, strict=True):
            if isinstance(table, MatlabCanonicalEmpty):
                targets = np.empty((0, len(fields)), dtype=np.float64)
            else:
                targets = table[fields].to_numpy(dtype=np.float64)
            native_ids = np.empty(0) if isinstance(ids, MatlabCanonicalEmpty) else np.asarray(ids).reshape(-1)
            if np.any(~np.isfinite(native_ids)) or np.any(native_ids != np.floor(native_ids)):
                raise ValueError("Expected integer MATLAB peak IDs")
            native_ids = native_ids.astype(np.int64)
            if np.any(native_ids < 1) or np.any(native_ids > len(targets)) or np.unique(native_ids).size != native_ids.size:
                raise ValueError("Invalid one-based MATLAB peak IDs")
            flags = np.zeros(len(targets), dtype=bool)
            flags[native_ids - 1] = True
            all_targets.append(targets)
            all_flags.append(flags)
            all_peak_ids.append(native_ids)
            offsets.append(offsets[-1] + len(targets))
            peak_offsets.append(peak_offsets[-1] + len(native_ids))
    targets = np.concatenate(all_targets, axis=0)
    return {
        **{f"radar_{name}": targets[:, i] for i, name in enumerate(fields)},
        "radar_is_peak": np.concatenate(all_flags),
        "offsets": np.asarray(offsets, dtype=np.int64),
        "peak_offsets": np.asarray(peak_offsets, dtype=np.int64),
        "peak_ids": np.concatenate(all_peak_ids),
    }


def decode_mat(path):
    source = load_from_mat(str(path))
    data = source["data"]
    sensor_ids = source["sensor_ids"].reshape(-1)
    if not np.array_equal(sensor_ids, [5, 7, 8]):
        raise ValueError(f"Unexpected sensor IDs {sensor_ids.tolist()}")
    sensor_ids = sensor_ids.astype(np.int64)
    slots = sensor_ids - 1
    sensor_meta = source["sensor_meta"][0, 0]
    frame_id = data["frame_id"].to_numpy(dtype=np.float64)
    if np.any(~np.isfinite(frame_id)) or np.any(frame_id != np.floor(frame_id)):
        raise ValueError("Expected finite integer source frame IDs")
    return {
        "frame_id": frame_id.astype(np.int64),
        "evaluated": data["evaluated"].to_numpy(dtype=bool),
        "timestamp_s": data["timestamp"].to_numpy(dtype=np.float64),
        "date_time_utc": data["date_time_utc"].to_numpy(dtype="datetime64[ns]"),
        "sensor_ids": sensor_ids,
        "sensor_xy": np.stack([sensor_meta["cart_offset"][0, i].reshape(2) for i in slots]),
        "sensor_doa_offset_deg": sensor_meta["doa_offset_deg"][0, slots],
        "sensor_doa_sign": sensor_meta["doa_sign"][0, slots],
        **decode_ground(data["ground_truth"]),
        **decode_targets(data, sensor_ids),
    }


def write_cache(entry, destination):
    path = Path(entry["path"])
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"Acquisition SHA-256 mismatch: {path}")
    output = destination / path.with_suffix(".npz").name
    arrays = decode_mat(path)
    temporary = output.with_suffix(".npz.part")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        with np.load(temporary, allow_pickle=False) as cache:
            for key, data in arrays.items():
                saved = cache[key]
                if data.dtype.kind in "mM":
                    saved = saved.view(np.int64)
                    data = data.view(np.int64)
                if not np.array_equal(saved, data, equal_nan=data.dtype.kind in "fc"):
                    raise ValueError(f"Round-trip mismatch for {key}: {output}")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Decoded and verified {output.name}", flush=True)
    return {
        "path": output.as_posix(),
        "size": output.stat().st_size,
        "sha256": sha256_file(output),
        "source_sha256": entry["sha256"],
        "frames": arrays["frame_id"].size,
        "target_rows": arrays["radar_is_peak"].size,
        "peak_rows": arrays["peak_ids"].size,
    }


def decode(acquisition, schema, members=None, destination=None, workers=2):
    manifest = json.loads(acquisition.read_text(encoding="utf-8"))
    members = manifest["member_ids"] if members is None else members
    if any(str(member) not in manifest["members"] for member in members) or len(set(members)) != len(members):
        raise ValueError("Member IDs must be listed in the acquisition manifest and distinct")
    destination = Path(manifest["members"][str(members[0])]["path"]).parent if destination is None else destination
    destination.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        decoding = {
            member: executor.submit(write_cache, manifest["members"][str(member)], destination)
            for member in members
        }
        verified = {member: item.result() for member, item in decoding.items()}
    payload = {
        "schema_version": SCHEMA_VERSION,
        "acquisition_sha256": sha256_file(acquisition),
        "decoder_versions": {package: version(package) for package in DECODER_DEPENDENCIES},
        "row_layout": "frame-major, then sensor_ids. offsets and peak_offsets have frame_count * sensor_count + 1 entries",
        "peak_id_convention": "peak_ids are published one-based row indices local to each frame and sensor",
        "time_fields": {
            "timestamp_s": "published Unix seconds; use for scoring time differences",
            "date_time_utc": "published MATLAB datetime converted to numpy datetime64[ns]",
        },
        "ground_row_convention": "published car order preserved in all fields; vertices use published XY order",
        "members": verified,
    }
    schema.parent.mkdir(parents=True, exist_ok=True)
    temporary = schema.with_suffix(".json.part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(schema)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquisition", default=MANIFEST, type=Path)
    parser.add_argument("--schema", default=SCHEMA, type=Path)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--members", nargs="+", type=int)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    decode(args.acquisition, args.schema, args.members, args.destination, args.workers)


if __name__ == "__main__":
    main()
