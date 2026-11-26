"""Verify the RoboLoc-G v2 reference files and index the radar archive directory."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import zlib

import numpy as np
import requests

from .operanet_acquire import FigshareZip


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = Path("D:/datasets/RoboLoc_G/round39")
MANIFEST = ROOT / "results/physical_cycles/39/reference_acquisition.json"
RF_MANIFEST = MANIFEST.with_name("rf_acquisition.json")
RECORD = "https://zenodo.org/records/15989282"
API = "https://zenodo.org/api/records/15989282"
DOI = "10.5281/zenodo.15989282"
TAKES = ("circle", "random1", "random2", "still", "zigzag1", "zigzag2", "zigzag3", "zigzag4")
RADARS = ("AOP", "ISK0", "ISK1")
SCORING_RADARS = ("ISK0", "ISK1")
RADAR_ARCHIVE = "SENSORS_MEASUREMENTS_CSV.zip"
REFERENCE_FILES = {
    "GROUND_TRUTH.zip": (1084609, "73436d35986a42d33844e2e5e5587edd"),
    "GANTRY_MEASUREMENTS.zip": (115890, "5ceb8fdc3752f16db985c2ea80392989"),
    "GANTRY_LINUX_CNC.zip": (3788, "1e71d21facf7df5b15441d5bf057249e"),
    "OPTITRACK_CALIBRATION.zip": (11975, "22bfb761a2c60c09b99f98fd0723a246"),
    "RoboLoc-G.pdf": (842657, "e55673e6a976932a92fe9dd4262f3194"),
}
RADAR_PIN = (39518189, "849cbc1fab3ff1ba6a36c34325575d06")
ORIGIN_GANTRY_M = {"AOP": (2.8416, 2.1599, .439), "ISK0": (-.3774, 2.5314, -.150),
                   "ISK1": (5.5383, 3.2907, -.145)}
GANTRY_COLUMNS = (
    "time", "Grua.X", "Grua.Y", "Grua.Z", "UWB_tag.X", "UWB_tag.Y", "UWB_tag.Z",
    "FTM_tag.X", "FTM_tag.Y", "FTM_tag.Z", "Feet.X", "Feet.Y", "Feet.Z",
)
RADAR_COLUMNS = frozenset((
    "timestamp", "array_index", "header.frame_id", "header.stamp.sec", "header.stamp.nanosec",
    "returns.range", "returns.azimuth", "returns.elevation", "returns.doppler_velocity", "returns.amplitude",
))


def source_info(name, specification):
    size, digest = specification
    return {"name": name, "size": size, "zenodo_md5": digest, "download_url": f"{API}/files/{name}/content"}


def verify_release(sources):
    response = requests.get(API, timeout=(12, 30))
    response.raise_for_status()
    record = response.json()
    if record["id"] != 15989282 or record["doi"] != DOI:
        raise ValueError("Unexpected RoboLoc-G record identity")
    files = {entry["key"]: entry for entry in record["files"]}
    for source in sources:
        entry = files[source["name"]]
        remote = (entry["size"], entry["checksum"], entry["links"]["self"])
        expected = (source["size"], f"md5:{source['zenodo_md5']}", source["download_url"])
        if remote != expected:
            raise ValueError(f"Zenodo metadata differs for {source['name']}")


def replace_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, payload):
    replace_bytes(path, (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def digests(payload):
    return {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "crc32": f"{zlib.crc32(payload):08x}",
    }


def acquire_file(source, destination, offline, selected=None):
    path = destination / source["name"]

    def verified(data):
        return len(data) == source["size"] and hashlib.md5(data).hexdigest() == source["zenodo_md5"]

    payload = path.read_bytes() if path.is_file() else b""
    if not verified(payload):
        if offline:
            raise ValueError(f"Missing or invalid offline reference file {path}")
        with FigshareZip(source) as remote:
            chunk_size = 8 * 1024 * 1024
            payload = b"".join(remote.read(chunk_size) for _ in range(0, source["size"], chunk_size))
        if not verified(payload):
            raise ValueError(f"Reference size or release MD5 mismatch: {path}")
        replace_bytes(path, payload)
    product = source | {"path": path.as_posix(), **digests(payload)}
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            products = {}
            listing = archive.infolist() if selected is None else [archive.getinfo(name) for name in selected]
            for member in listing:
                if member.is_dir():
                    continue
                member_path = (destination / member.filename).resolve()
                if not member_path.is_relative_to(destination):
                    raise ValueError(f"Invalid archive member path {member.filename}")
                data = archive.read(member)
                checksums = digests(data)
                if len(data) != member.file_size or checksums["crc32"] != f"{member.CRC:08x}":
                    raise ValueError(f"Size or archive CRC differs for {member.filename}")
                if not member_path.is_file() or member_path.read_bytes() != data:
                    replace_bytes(member_path, data)
                products[member.filename] = {
                    "path": member_path.as_posix(), "size": member.file_size,
                    "compressed_size": member.compress_size, **checksums,
                }
            product["members"] = products
    print(f"Verified {source['name']}", flush=True)
    return product


def radar_directory(source, destination, offline):
    cached = destination / "radar_directory.json"
    names = [f"SENSORS_MEASUREMENTS_CSV/{radar}/{take}/radar_scan.csv" for radar in RADARS for take in TAKES]
    if offline:
        payload = json.loads(cached.read_bytes())
        if payload["archive"] != source or list(payload["member_metadata"]) != names:
            raise ValueError("Offline directory metadata differs from the pinned radar layout")
        return payload
    with FigshareZip(source) as remote, ZipFile(remote) as archive:
        entries = {}
        for name in names:
            member = archive.getinfo(name)
            entries[name] = {
                "size": member.file_size, "compressed_size": member.compress_size,
                "zip_local_header_offset": member.header_offset, "compression_type": member.compress_type,
                "crc32": f"{member.CRC:08x}",
            }
        payload = {"archive": source, "zip_entry_count": len(archive.infolist()), "member_metadata": entries}
    write_json(cached, payload)
    print(f"Indexed {len(entries)} radar CSV members without reading point values", flush=True)
    return payload


def acquire_radar(destination, manifest, offline):
    source = source_info(RADAR_ARCHIVE, RADAR_PIN)
    if not offline:
        verify_release([source])
    directory = radar_directory(source, destination, offline=True)
    pinned_entries = directory["member_metadata"]
    names = [f"SENSORS_MEASUREMENTS_CSV/{radar}/{take}/radar_scan.csv" for radar in SCORING_RADARS for take in TAKES]
    artifact = acquire_file(source, destination, offline, selected=names)
    members = artifact.pop("members")
    with ZipFile(artifact["path"]) as archive:
        if len(archive.infolist()) != directory["zip_entry_count"]:
            raise ValueError("Full archive directory length differs from the reference index")
        for name, item in members.items():
            entry = archive.getinfo(name)
            current = (entry.header_offset, entry.compress_type, item["size"], item["compressed_size"], item["crc32"])
            previous = pinned_entries[name]
            expected = tuple(previous[key] for key in (
                "zip_local_header_offset", "compression_type", "size", "compressed_size", "crc32",
            ))
            if current != expected:
                raise ValueError(f"Full archive member differs from the reference index: {name}")
            with Path(item["path"]).open(encoding="utf-8-sig", newline="") as handle:
                columns = next(csv.reader(handle))
            if len(columns) != len(RADAR_COLUMNS) or set(columns) != RADAR_COLUMNS:
                raise ValueError(f"Unexpected radar CSV columns in {name}: {columns}")
            item["columns"] = columns
    write_json(manifest, {
        "record": RECORD, "api": API, "doi": DOI, "release": "v2", "archive": artifact,
        "radars": SCORING_RADARS, "takes": TAKES, "members": members,
    })
    print(f"Verified {len(members)} source radar CSV member hashes and original headers", flush=True)


def read_gantry_reference(path):
    with path.open(encoding="utf-8-sig") as handle:
        if tuple(handle.readline().strip().split(",")) != GANTRY_COLUMNS:
            raise ValueError(f"Unexpected ground-truth CSV columns: {path}")
        data = np.loadtxt(handle, delimiter=",", ndmin=2)
    if data.shape[1] != len(GANTRY_COLUMNS) or len(data) < 2:
        raise ValueError(f"Unexpected ground-truth CSV shape: {path}")
    return data[:, 0], data[:, 10:13] / 1000


def screen_reference(path):
    time, position = read_gantry_reference(path)
    finite = np.isfinite(time) & np.isfinite(position).all(axis=1)
    times, sort = np.unique(time[finite], return_index=True)
    if len(times) < 2:
        raise ValueError(f"Insufficient finite timestamps: {path}")
    position = position[finite][sort]
    duration = times[-1] - times[0]
    seconds = times - times[0]
    grid = np.arange(.20, duration - .20, .05)
    upper = np.searchsorted(seconds, grid)
    bracket_gap = seconds[np.minimum(upper, len(seconds)-1)] - seconds[np.maximum(upper-1, 0)]

    def interpolate(shift):
        return np.column_stack([np.interp(grid+shift, seconds, coordinates) for coordinates in position.T])

    center = interpolate(0)
    vel = (interpolate(.15)-interpolate(-.15))/.30
    speed = np.linalg.norm(vel, axis=1)
    sites = np.array([ORIGIN_GANTRY_M[name] for name in ("ISK0", "ISK1")])
    sightline = center[:, None, :] - sites
    radial = np.einsum("nrc,nc->nr", sightline, vel) / np.linalg.norm(sightline, axis=2)
    eligible = (bracket_gap <= .12) & (abs(vel[:, 2]) <= .04) & (speed >= .18)
    opposite = (np.min(radial, axis=1) <= -.10) & (np.max(radial, axis=1) >= .10)
    return {
        "raw_rows": len(time), "unique_finite_times": len(times), "first_unix_s": float(times[0]),
        "last_unix_s": float(times[-1]), "median_sample_interval_s": float(np.median(np.diff(times))),
        "duration_s": float(duration), "reference_grid_count": len(grid),
        "eligible_planar_motion": int(eligible.sum()), "opposite_sign_opportunities": int((eligible & opposite).sum()),
        "near_tangent_opportunities_by_radar": (eligible[:, None] & (abs(radial) <= .04)).sum(axis=0).tolist(),
        "approach_opportunities_by_radar": (eligible[:, None] & (radial < -.10)).sum(axis=0).tolist(),
        "recede_opportunities_by_radar": (eligible[:, None] & (radial > .10)).sum(axis=0).tolist(),
        "grid_speed_mps_q50_q90": np.quantile(speed, [.5, .9]).tolist() if len(speed) else None,
    }


def acquire(destination, manifest, offline):
    sources = [source_info(name, pin) for name, pin in REFERENCE_FILES.items()]
    radar_source = source_info(RADAR_ARCHIVE, RADAR_PIN)
    if not offline:
        verify_release([*sources, radar_source])
    with ThreadPoolExecutor(max_workers=4) as workers:
        tasks = {source["name"]: workers.submit(acquire_file, source, destination, offline) for source in sources}
        index = workers.submit(radar_directory, radar_source, destination, offline)
        references = {name: result.result() for name, result in tasks.items()}
        directory = index.result()
    geometry = {
        "source": RECORD,
        "radar_origins_gantry_m": ORIGIN_GANTRY_M,
        "published_isk_downward_pitch_degrees": 5,
        "mannequin_feet_relative_to_gantry_m": [-.25024, .01268, -1.57536],
        "ground_truth_position_units_in_csv": "mm",
        "ground_truth_time_units_in_csv": "Unix seconds",
        "optitrack_alignment_note": "Publisher states raw OptiTrack requires +0.016 s to align with gantry reference.",
        "heading_note": "Full yaw and radar boresight rotations are not supplied in the release text.",
    }
    preview = {
        "source": "ground_truth_gantry.csv only; opportunities are conditional on the reference geometry",
        "radar_order": ["ISK0", "ISK1"],
        "grid_interval_s": .05,
        "centered_difference_half_width_s": .15,
        "center_bracket_gap_limit_s": .12,
        "minimum_speed_mps": .18,
        "maximum_abs_vertical_speed_mps": .04,
        "minimum_opposite_abs_radial_mps": .10,
        "maximum_tangent_abs_radial_mps": .04,
        "takes": {take: screen_reference(destination / f"GROUND_TRUTH/{take}_ground_truth_gantry.csv")
                  for take in TAKES},
    }
    write_json(manifest, {
        "record": RECORD, "api": API, "doi": DOI, "release": "v2", "reference_files": references,
        "radar_archive_directory_only": directory, "published_geometry": geometry,
        "reference_only_opportunity_preview": preview,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--radar", action="store_true", help="Verify and extract the fixed radar CSV members")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.radar:
        acquire_radar(args.destination.resolve(), (args.manifest or RF_MANIFEST).resolve(), args.offline)
    else:
        acquire(args.destination.resolve(), (args.manifest or MANIFEST).resolve(), args.offline)


if __name__ == "__main__":
    main()
