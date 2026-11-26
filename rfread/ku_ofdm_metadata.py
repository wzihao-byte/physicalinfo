"""Acquire the pinned KU Leuven OFDM metadata and transmitted pilot without RX IQ."""

from __future__ import annotations

import argparse
from ast import literal_eval
from collections import Counter
import csv
from hashlib import md5, sha256
from io import BytesIO, RawIOBase, StringIO
import json
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import requests

from .operanet_acquire import FigshareZip


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "output" / "ku_ofdm_cache"
MANIFEST = ROOT / "results" / "physical_cycles" / "51" / "acquisition.json"
DOI = "10.48804/WOYYTH"
ACCESS = "https://rdr.kuleuven.be/api/access/datafile/"
ARCHIVE = {
    "download_url": ACCESS + "418141",
    "size": 5_960_877_130,
    "published_md5": "10af558d2f1a5159c18d8e5897c4f613",
    "etag": '"468245adeb79186301fc8a32eb8ee256-6"',
    "last_modified": "Mon, 23 Nov 2026 12:44:42 GMT",
}
SMALL = {
    "00_README.md": ("418139", 5406, "f21b74324f6265fda6f63eec7febf39e"),
    "setups.csv": ("418140", 1007, "451d166022b768c924110cf59da92b20"),
}
RANGES = {
    "pilot_header": (2672, 2809),
    "pilot_payload": (2809, 305382),
    "run_header": (306060, 306196),
    "run_payload": (306196, 373590),
    "zip_central_directory": (5960579029, 5960877032),
    "zip64_footer": (5960877032, 5960877130),
}
RANGES_SHA256 = "310990956cd9fd1d81c7501651cc28e906d11655242f7a2c3c5c09512574c4de"
MEMBER_RANGES = {"run.json": ("run_header", "run_payload"), "pilot.npz": ("pilot_header", "pilot_payload")}
RUN_FOLDER = "20260924T093402_506757Z_2tx4rx_large_cylinder_4x4_3_4GHz_689636f3"
TRANSMITTERS = ("tx:usrp_n321_1:0", "tx:usrp_n321_1:1")
RECEIVERS = ("rx:usrp_n321_1:0", "rx:usrp_n321_1:1", "rx:usrp_n321_2:0", "rx:usrp_n321_2:1")
TX_MARKERS = ("C2", "C3")
RX_MARKERS = ("C6", "C1", "C5", "C4")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return sha256(data).hexdigest()


def cache_path(path):
    return path.relative_to(ROOT).as_posix()


def json_bytes(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def cache_bytes(path, data):
    if path.is_file():
        require(path.read_bytes() == data, f"Reproduced bytes disagree with {path.name}.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stage:
        stage.write(data)
        temporary = Path(stage.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def small_file(name, offline):
    identifier, count, expected_md5 = SMALL[name]
    url, path = ACCESS + identifier, CACHE / name
    if path.is_file() or offline:
        data = path.read_bytes()
    else:
        with requests.get(url, stream=True, timeout=(12, 25)) as response:
            response.raise_for_status()
            data = response.raw.read(count + 1)
    require(len(data) == count and md5(data).hexdigest() == expected_md5,
            f"Published size or MD5 changed for {name}.")
    cache_bytes(path, data)
    return data, {"url": url, "path": cache_path(path), "bytes": count, "md5": expected_md5, "sha256": sha(data)}


class CachedMetadataZip(RawIOBase):
    """Read only the in-memory ZIP64 index and allowlisted metadata members."""

    def __init__(self, raw_ranges):
        super().__init__()
        self._position = 0
        offset = 0
        self._blocks = {}
        for label, (begin, end) in RANGES.items():
            size = end - begin
            self._blocks[begin] = raw_ranges[offset:offset + size]
            offset += size
        require(offset == len(raw_ranges), "Cached ZIP range bundle has the wrong size.")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self._position

    def seek(self, offset, whence=0):
        self._position = (0, self._position, ARCHIVE["size"])[whence] + offset
        if self._position < 0:
            raise OSError("Negative ZIP position.")
        return self._position

    def read(self, size=-1):
        size = ARCHIVE["size"] - self._position if size < 0 else min(size, ARCHIVE["size"] - self._position)
        result = []
        while size > 0:
            for start, data in self._blocks.items():
                if start <= self._position < start + len(data):
                    part = data[self._position - start:self._position - start + size]
                    result.append(part)
                    self._position += len(part)
                    size -= len(part)
                    break
            else:
                raise OSError("A ZIP read requested bytes outside the metadata allowlist.")
        return b"".join(result)


def get_metadata_ranges(offline):
    path = CACHE / "zip_metadata_ranges.bin"
    if path.is_file() or offline:
        combined = path.read_bytes()
    else:
        chunks = []
        with FigshareZip(ARCHIVE) as remote:
            for name, (start, stop) in RANGES.items():
                with remote.range(start, stop) as response:
                    require(response.headers.get("ETag") == ARCHIVE["etag"]
                            and response.headers.get("Last-Modified") == ARCHIVE["last_modified"],
                            f"Pinned archive identity changed in {name}.")
                    data = response.raw.read(stop - start + 1)
                require(len(data) == stop - start, f"Truncated range {name}.")
                chunks.append(data)
        combined = b"".join(chunks)
    ranges = {}
    offset = 0
    for name, (start, stop) in RANGES.items():
        size = stop - start
        ranges[name] = {"archive_start_inclusive": start, "archive_stop_exclusive": stop,
                        "cache_offset": offset, "bytes": size, "sha256": sha(combined[offset:offset + size])}
        offset += size
    require(offset == len(combined) and sha(combined) == RANGES_SHA256,
            "Archived ranges disagree with the pinned size or SHA-256.")
    return path, combined, ranges


def extract_metadata(archive):
    clean = {}
    for item in archive.infolist():
        path = PurePosixPath(item.filename)
        if item.is_dir() or item.filename.startswith("__MACOSX/") or path.name.startswith("."):
            continue
        require(len(path.parts) >= 2 and path.parts[0] == RUN_FOLDER and ".." not in path.parts,
                f"Unexpected archive index path {item.filename}.")
        relative = PurePosixPath(*path.parts[1:]).as_posix()
        require(relative not in clean and item.compress_type == ZIP_DEFLATED and not item.flag_bits & 1,
                f"Duplicate or unsupported entry {item.filename}.")
        clean[relative] = item
    require(len(clean) == 682 and set(MEMBER_RANGES).issubset(clean), "Unexpected count of ZIP index members.")
    members = {
        name: {"member": item.filename, "local_header_offset": item.header_offset,
               "compressed_bytes": item.compress_size, "bytes": item.file_size, "crc32": f"{item.CRC:08x}",
               "compression_method": item.compress_type, "flags": item.flag_bits}
        for name, item in sorted(clean.items())
    }
    originals, receipts = {}, {}
    for name, (header, payload) in MEMBER_RANGES.items():
        item = clean[name]
        start, stop = RANGES[payload]
        require(item.header_offset == RANGES[header][0] and item.compress_size == stop - start,
                f"Metadata member range changed for {name}.")
        raw = archive.read(item)
        path = CACHE / name
        cache_bytes(path, raw)
        originals[name] = raw
        receipts[name] = members[name] | {
            "path": cache_path(path), "sha256": sha(raw),
            "archive_header_range": list(RANGES[header]), "archive_payload_range": [start, stop],
        }
    return members, originals, receipts


def validate_run(run, members):
    metadata = run["metadata"]
    require(run["status"] == "complete" and run["saved_frames"] == run["requested_frames"] == 680,
            "Run is incomplete.")
    require(tuple(item["stream_id"] for item in metadata["tx_streams"]) == TRANSMITTERS
            and tuple(item["stream_id"] for item in metadata["rx_streams"]) == RECEIVERS
            and metadata["saved_iq_shape"] == [4, 64, 8192], "Stream order or raw shape changed.")
    frames = run["frames"]
    require(len(frames) == 680 and [row["acquisition_index"] for row in frames] == list(range(680))
            and {row["file"] for row in frames} == set(members) - set(MEMBER_RANGES),
            "Run index and ZIP members differ.")
    require([row["stage"] for row in frames] == ["target"] * 640 + ["background_reference"] * 40,
            "Target and removed-target block order changed.")
    times = [row["rx_device_time_s"] for row in frames]
    require(np.all(np.diff(times) > 0) and all(len(set(row["rx_start_ticks"])) == 1 for row in frames),
            "Recorded sample clocks or acquisition order changed.")
    counts = Counter()
    for row in frames:
        [tx] = row["active_tx_stream_ids"]
        context = row["measurement_context"]
        if row["stage"] == "target":
            position = row["position_index"]
            require(1 <= position <= 16 and position == context["position_index"], "Invalid target placement.")
        else:
            position = None
            require(context["position_index"] is None and context["mocap_sample_at_frame_save"] is None,
                    "Empty scenery received a target label.")
        counts[position, tx] += 1
    require(counts == Counter({(i, tx): 20 for i in [*range(1, 17), None] for tx in TRANSMITTERS}),
            "Each position/background must have 20 frames per transmitter.")
    return frames, {
        "frame_count": len(frames),
        "target_placement_count": 16,
        "target_frames_per_tx_per_placement": 20,
        "background_frames_per_tx": 20,
        "background_recording_count": 1,
        "target_device_time_s": times[0:1] + times[639:640],
        "removed_target_device_time_s": times[640:641] + times[-1:],
        "all_rx_start_ticks_equal_within_frame": True,
        "timestamp_note": metadata["timestamp_note"],
        "phase_coherence_note": metadata["phase_coherence_note"],
        "pilot_extraction": metadata["pilot_extraction"],
    }


def pilot_checks(contents):
    with np.load(BytesIO(contents), allow_pickle=False) as pilot:
        f, t = pilot["tx_frequency_reference"], pilot["tx_time_domain_symbol"]
        mask = pilot["subcarrier_mask"]
        require(tuple(pilot["tx_stream_ids"].tolist()) == TRANSMITTERS and t.shape == (2, 9216)
                and f.shape == (2, 8192), "Transmitted pilot dimensions or stream IDs changed.")
        require(mask.shape == (8192,) and mask.sum() == 6600 and not mask[4096]
                and np.array_equal(f != 0., np.broadcast_to(mask, f.shape)), "Pilot tone mask changed.")
    reference = np.fft.fftshift(np.fft.fft(t[:, 1024:], axis=-1), axes=-1)
    mismatch = float(np.linalg.norm(reference - f) / np.linalg.norm(f))
    require(mismatch < 5e-6, "Pilot reference does not match the shifted FFT without the prefix.")
    return {"frequency_order": "fftshift(fft(cropped symbol))", "sample_rate_hz": 245760000,
            "fft_size": 8192, "prefix_samples": 1024, "subcarrier_spacing_hz": 30000,
            "occupied_tones": 6600, "nominal_occupied_bandwidth_hz": 198000000,
            "normalized_transmit_pilot_fft_residual": mismatch}


def verify_geometry(setup_bytes, frames):
    positions, sensors = [], {}
    for row in csv.reader(StringIO(setup_bytes.decode("utf-8-sig"))):
        if len(row) <= 12:
            continue
        label = row[6].strip()
        if label in {*TX_MARKERS, *RX_MARKERS}:
            sensors[label] = np.asarray(literal_eval(row[7])) * .001
        if row[12].strip().startswith("("):
            positions.append(np.asarray(literal_eval(row[12])) * .001)
    require(len(sensors) == 6 and len(positions) == 16, "Optical sensor or target coordinates missing.")
    tx = np.stack([sensors[label] for label in TX_MARKERS])
    rx = np.stack([sensors[label] for label in RX_MARKERS])
    targets, displacement, max_csv_error = [], [], 0.
    direct = np.linalg.norm(tx[:, None] - rx, axis=-1)
    for index, xy_csv in enumerate(positions, 1):
        context = [row["measurement_context"] for row in frames if row.get("position_index") == index]
        require(len(context) == 40, f"Frame context missing for placement {index}.")
        labels = {row["grid_label"] for row in context}
        require(len(labels) == 1, f"Unstable grid label for placement {index}.")
        after_settling = np.array([row["mocap_sample_after_settling"]["projected_position_m"] for row in context])
        during_capture = np.array([row["mocap_sample_at_frame_save"]["projected_position_m"] for row in context])
        settled = np.median(after_settling, axis=0)
        max_csv_error = max(max_csv_error, float(np.max(abs(after_settling - xy_csv))))
        displacement.extend(np.linalg.norm(during_capture - settled, axis=-1).tolist())
        to_tx = np.linalg.norm(tx - settled, axis=-1)
        to_rx = np.linalg.norm(rx - settled, axis=-1)
        excess = to_tx[:, None] + to_rx - direct
        targets.append({"position_index": index, "grid_label": labels.pop(), "xy_m": settled.tolist(),
                        "excess_path_m_by_tx_rx": excess.tolist()})
    require(max_csv_error < 1e-7 and max(displacement) < .002,
            "Target coordinates disagree or targets did not stay stationary.")
    native_bin = 299_792_458. / 198e6
    support = np.asarray([item["excess_path_m_by_tx_rx"] for item in targets]) > native_bin
    return {
        "tx_stream_ids": list(TRANSMITTERS), "rx_stream_ids": list(RECEIVERS),
        "tx_marker_order": list(TX_MARKERS), "rx_marker_order": list(RX_MARKERS),
        "tx_xy_m": tx.tolist(), "rx_xy_m": rx.tolist(), "positions": targets,
        "direct_path_m_by_tx_rx": direct.tolist(),
        "excess_path_resolution_m": native_bin,
        "positions_above_one_excess_bin_by_tx_rx": support.sum(axis=0).tolist(),
        "links_above_one_excess_bin_by_position": support.sum(axis=(1, 2)).tolist(),
        "csv_to_run_maximum_coordinate_difference_m": max_csv_error,
        "target_displacement_during_capture_p95_and_maximum_m": np.quantile(displacement, [.95, 1.]).tolist(),
        "limits": [
            "Coordinates contain the horizontal MoCap projection. RF antenna phase centers, cylinder radius, "
            "and vertical scattering coordinates are not in the pinned setup table.",
            "The removed-target captures form one shared block after all target positions. Background replicas "
            "sample one block and do not establish absence at each target time.",
            "Shared sample clocks and pilot definitions do not determine RF delay or phase calibration.",
        ],
    }


def acquire(offline):
    documentation, files = {}, {}
    for name in SMALL:
        documentation[name], files[name] = small_file(name, offline)
    raw_path, raw_index, ranges = get_metadata_ranges(offline)
    with CachedMetadataZip(raw_index) as cached, ZipFile(cached) as archive:
        members, originals, receipts = extract_metadata(archive)
    files.update(receipts)
    frames, run_summary = validate_run(json.loads(originals["run.json"]), members)
    geometry = verify_geometry(documentation["setups.csv"], frames)
    pilot = pilot_checks(originals["pilot.npz"])
    cache_bytes(raw_path, raw_index)
    index_path = CACHE / "zip_index.json"
    index = json_bytes({"run_folder": RUN_FOLDER, "members": members})
    cache_bytes(index_path, index)
    payload = {
        "doi": DOI, "version": "1.0",
        "scope": "Archive metadata, published optical setup and transmitted pilot only.",
        "rx_iq_members_read": 0,
        "archive": ARCHIVE | {"full_archive_md5_verified": False},
        "files": files,
        "index_cache": {"path": cache_path(index_path), "sha256": sha(index), "bytes": len(index),
                        "clean_entries": len(members)},
        "raw_ranges": {"path": cache_path(raw_path), "sha256": sha(raw_index), "bytes": len(raw_index),
                       "ranges": ranges, "interval_convention": "inclusive start, exclusive stop"},
        "run": run_summary, "pilot": pilot, "geometry": geometry,
    }
    cache_bytes(MANIFEST, json_bytes(payload))
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    report = acquire(args.offline)
    print(json.dumps({"frames_indexed": report["run"]["frame_count"], "rx_iq_members_read": 0,
                      "archive_range_bytes": report["raw_ranges"]["bytes"],
                      "acquisition_sha256": sha(MANIFEST.read_bytes())}))


if __name__ == "__main__":
    main()
