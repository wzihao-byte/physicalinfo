"""Cache only frozen R47 Rhino frequency-response windows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time

import numpy as np
import requests
from urllib3.exceptions import HTTPError as TransportError

from .rhino_acquire import (
    DESTINATION, DOI, IQ_END, IQ_START, MANIFEST as REFERENCE_MANIFEST, ROOT,
    RF_BYTES, RF_DTYPE, RF_MD5, RF_SHAPE, RF_URL, sha256,
)


MANIFEST = REFERENCE_MANIFEST.with_name("rf_acquisition.json")
PLAN = REFERENCE_MANIFEST.with_name("frame_plan.json")
CACHE = DESTINATION / "frames.npz"
SYMBOLS = 100
SNAPSHOTS, TONES, ANGLES = RF_SHAPE
COMPLEX_DTYPE = np.dtype("<c8")
BYTES_PER_SYMBOL = TONES * ANGLES * RF_DTYPE.itemsize
MAX_RANGE_SYMBOLS = 300
ETAG = f'"{RF_MD5}"'
RETRYABLE_HTTP = {408, 429, 500, 502, 503, 504}


def file_receipt(path):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return {"bytes": size, "sha256": digest.hexdigest()}


def receipt_path(path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def load_plan(path, expected_sha256):
    if not re.fullmatch("[a-fA-F0-9]{64}", expected_sha256):
        raise ValueError("The plan digest must be exactly 64 hexadecimal digits")
    content = path.read_bytes()
    digest = sha256(content)
    if digest != expected_sha256.lower():
        raise ValueError(f"Frame plan SHA-256 mismatch: {path}")

    plan = json.loads(content)
    if not isinstance(plan, dict) or not isinstance(plan.get("frames"), list) or not plan["frames"]:
        raise ValueError("The frame plan must contain a nonempty frames list")
    selected = set()
    for row in plan["frames"]:
        if not isinstance(row, dict):
            raise ValueError("Every frame plan row must be an object")
        angle = row.get("angle_deg")
        start = row.get("start")
        if (
            type(angle) not in (int, float) or angle not in range(0, 10 * ANGLES, 10)
            or type(start) is not int or not 0 <= start <= SNAPSHOTS - SYMBOLS
            or any(not isinstance(row.get(key), str) or not row[key] for key in ("split", "panel"))
        ):
            raise ValueError(f"Invalid frame plan row: {row}")
        selected.add((int(angle), start))
    return digest, sorted(selected), len(plan["frames"])


def pinned_source(reference_manifest):
    content = reference_manifest.read_bytes()
    reference = json.loads(content)
    expected = {
        "url": RF_URL,
        "file_bytes": RF_BYTES,
        "archive_md5": RF_MD5,
        "shape": list(RF_SHAPE),
        "dtype": [list(field) for field in RF_DTYPE.descr],
        "iq_start_inclusive": IQ_START,
        "iq_end_exclusive": IQ_END,
        "storage": "unfiltered, contiguous, C order",
    }
    if (
        reference.get("doi") != DOI
        or reference["rf_archive"].get("metadata_only") is not True
        or any(reference["rf_archive"].get(key) != value for key, value in expected.items())
    ):
        raise ValueError("Reference acquisition receipt differs from the pinned Rhino archive")
    return expected | {"doi": DOI, "etag": ETAG, "reference_acquisition_sha256": sha256(content)}


def range_plans(selected):
    # Group by time so siblings from different angles share a single transfer.
    ordered = sorted(enumerate(selected), key=lambda item: item[1][1])
    grouped = []
    for row, (_, start) in ordered:
        stop = start + SYMBOLS
        if grouped:
            first, previous_stop, members = grouped[-1]
            if start <= previous_stop and stop <= first + MAX_RANGE_SYMBOLS:
                grouped[-1] = (first, max(previous_stop, stop), members)
                members.append(row)
                continue
        grouped.append((start, stop, [row]))
    return grouped


def describe_range(first, stop):
    byte_start = IQ_START + first * BYTES_PER_SYMBOL
    byte_end = IQ_START + stop * BYTES_PER_SYMBOL
    if not IQ_START <= byte_start < byte_end <= IQ_END:
        raise ValueError("Time slab is outside the pinned Rhino IQ extent")
    return {
        "first_symbol": first,
        "stop_symbol_exclusive": stop,
        "first_byte": byte_start,
        "stop_byte_exclusive": byte_end,
    }


def fetch_range(descriptor):
    begin = descriptor["first_byte"]
    end = descriptor["stop_byte_exclusive"] - 1
    count = end - begin + 1
    headers = {
        "Range": f"bytes={begin}-{end}", "If-Match": ETAG, "Accept-Encoding": "identity",
    }
    for attempt in range(4):
        try:
            with requests.get(RF_URL, headers=headers, timeout=(15, 60), stream=True) as response:
                if response.status_code in RETRYABLE_HTTP:
                    response.raise_for_status()
                if (
                    response.status_code != 206 or response.headers.get("ETag") != ETAG
                    or response.headers.get("Content-Range") != f"bytes {begin}-{end}/{RF_BYTES}"
                    or response.headers.get("Content-Encoding", "identity") != "identity"
                ):
                    raise ValueError(f"Unexpected Rhino HTTP response for bytes {begin}-{end}")
                content = response.raw.read(count + 1)
                if len(content) != count:
                    raise EOFError(f"Short Rhino response for bytes {begin}-{end}: {len(content)}")
                return content
        except (requests.RequestException, TransportError, EOFError):
            if attempt == 3:
                raise
            time.sleep(0.5 * 2 ** attempt)


def row_sha256(iq):
    return sha256(memoryview(iq).cast("B"))


def populate_frames(iq, selected, groups, workers):
    def receive(group):
        first, stop, rows = group
        descriptor = describe_range(first, stop)
        content = fetch_range(descriptor)
        slab = np.frombuffer(content, dtype=COMPLEX_DTYPE).reshape(stop - first, TONES, ANGLES)
        for row in rows:
            angle, start = selected[row]
            offset = start - first
            iq[row] = slab[offset : offset + SYMBOLS, :, angle // 10]
        return descriptor | {"stored_sha256": sha256(content)}

    # Each request writes to its own destination rows.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(receive, groups))


def validate_cache(manifest_path, expected, cache_path, groups):
    previous = json.loads(manifest_path.read_bytes())
    if any(previous.get(key) != value for key, value in expected.items()):
        raise ValueError("Existing Rhino cache differs from the frozen plan or source")
    ranges = previous["ranges"]
    if len(ranges) != len(groups):
        raise ValueError("Existing Rhino cache has a different byte-range plan")
    for actual, (first, stop, _) in zip(ranges, groups):
        if (
            any(actual.get(key) != value for key, value in describe_range(first, stop).items())
            or not re.fullmatch("[a-f0-9]{64}", actual.get("stored_sha256", ""))
        ):
            raise ValueError("Existing Rhino cache has an invalid range receipt")
    if previous["cache"] != {"path": receipt_path(cache_path), **file_receipt(cache_path)}:
        raise ValueError("Rhino IQ cache fingerprint differs from the receipt")
    with np.load(cache_path, allow_pickle=False) as cache:
        if set(cache.files) != {"angles_deg", "starts", "iq"}:
            raise ValueError("Unexpected Rhino cache arrays")
        iq = cache["iq"]
        observed = np.column_stack((cache["angles_deg"], cache["starts"]))
        if (
            observed.dtype != np.dtype("int64")
            or observed.tolist() != expected["selected_windows"]
            or iq.dtype != COMPLEX_DTYPE
            or iq.shape != (len(observed), SYMBOLS, TONES)
            or previous.get("window_sha256") != [row_sha256(window) for window in iq]
        ):
            raise ValueError("Rhino IQ cache arrays differ from the selected windows")
    return previous


def publish_new(staged, destination, fingerprint):
    # An exact prior file can survive a restart between publishing the cache and the receipt.
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(staged, destination)
    except FileExistsError:
        if file_receipt(destination) != fingerprint:
            raise ValueError(f"A different acquisition already exists: {destination}") from None


def cache_frames(
    plan_path, plan_sha256, offline=False, *, workers=4,
    reference_manifest=REFERENCE_MANIFEST, manifest_path=MANIFEST, cache_path=CACHE,
):
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")
    plan_path = Path(plan_path)
    cache_path = Path(cache_path).resolve()
    manifest_path = Path(manifest_path).resolve()
    digest, selected, rows = load_plan(plan_path, plan_sha256)
    groups = range_plans(selected)
    expected = {
        "plan_sha256": digest,
        "plan_rows": rows,
        "source": pinned_source(Path(reference_manifest)),
        "selected_windows": [list(pair) for pair in selected],
        "window_shape": [SYMBOLS, TONES],
        "window_dtype": COMPLEX_DTYPE.str,
    }
    if manifest_path.is_file():
        return validate_cache(manifest_path, expected, cache_path, groups)
    if offline:
        raise FileNotFoundError(f"No Rhino RF acquisition receipt: {manifest_path}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".rhino-rf-", dir=cache_path.parent) as temporary:
        staging = Path(temporary)
        staged_cache = staging / cache_path.name
        iq = np.lib.format.open_memmap(
            staging / "iq.npy", mode="w+", dtype=COMPLEX_DTYPE, shape=(len(selected), SYMBOLS, TONES)
        )
        try:
            ranges = populate_frames(iq, selected, groups, workers)
            angles_deg, starts = np.array(selected, dtype=np.int64).T
            with staged_cache.open("wb") as output:
                np.savez(output, angles_deg=angles_deg, starts=starts, iq=iq)
            window_digests = [row_sha256(window) for window in iq]
        finally:
            del iq
        fingerprint = file_receipt(staged_cache)
        receipt = expected | {
            "ranges": ranges,
            "cache": {"path": receipt_path(cache_path), **fingerprint},
            "window_sha256": window_digests,
        }
        receipt_bytes = (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode("utf-8")
        publish_new(staged_cache, cache_path, fingerprint)
        with NamedTemporaryFile(dir=manifest_path.parent, delete=False) as output:
            output.write(receipt_bytes)
            staged_receipt = Path(output.name)
        try:
            publish_new(staged_receipt, manifest_path, file_receipt(staged_receipt))
        finally:
            staged_receipt.unlink(missing_ok=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--offline", action="store_true", help="Verify the cache without remote access.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    receipt = cache_frames(args.plan, args.plan_sha256, offline=args.offline, workers=args.workers)
    print(f"{len(receipt['selected_windows'])} Rhino windows verified in {CACHE}")
    print(MANIFEST)


if __name__ == "__main__":
    main()

