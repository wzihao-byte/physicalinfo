"""Cache a locked subset of original KU Leuven RX frames by ZIP byte range."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import struct
from tempfile import NamedTemporaryFile
from time import sleep
from zipfile import ZIP_DEFLATED
import zlib

from requests import RequestException

from .ku_ofdm_metadata import (ARCHIVE, CACHE, MANIFEST, RANGES, ROOT, RUN_FOLDER, TRANSMITTERS,
                              cache_bytes, json_bytes, require)
from .operanet_acquire import FigshareZip


PLAN = MANIFEST.with_name("frame_plan.json")
METADATA_SHA256 = "4c36fec9b1f0bbbaea39f02513c0ba5f602553e2ffb373c28fb8101d6dd7d04b"
FRAME_FIELDS = ("role", "tx", "position", "run_file", "acquisition_index", "frame_index")
ROLES = {"anchor": "empty", "template": "empty", "sham": "empty", "primary": "target", "repeat": "target"}
EMPTY_ROLES = {"anchor": (2, 5), "template": (8, 11, 14), "sham": (17, 20)}
REPEAT_POSITIONS = (2, 5, 8, 12, 15)
LOCAL_HEADER = struct.Struct("<4s5H3I2H")
BUFFER = 1024 * 1024


def checked_json(path, expected_sha, description):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected_sha.lower(), f"SHA-256 mismatch for {description}.")
    return json.loads(data)


def locked_inputs(plan_path, plan_sha):
    plan = checked_json(plan_path, plan_sha, "locked frame plan")
    metadata = checked_json(MANIFEST, METADATA_SHA256, "published metadata acquisition receipt")
    require(all(metadata["archive"][key] == value for key, value in ARCHIVE.items()),
            "Recorded ZIP archive identity differs from the pinned source.")
    local_run = metadata["files"]["run.json"]
    index = metadata["index_cache"]
    run = checked_json(ROOT / local_run["path"], local_run["sha256"], "run manifest")
    catalog = checked_json(ROOT / index["path"], index["sha256"], "ZIP central-directory catalog")
    require(catalog["run_folder"] == RUN_FOLDER, "Unexpected acquisition folder in ZIP catalog.")

    frames = {"empty": [], "target": []}
    seen = set()
    for entry in plan["frames"]:
        row = {key: entry[key] for key in FRAME_FIELDS}
        role, tx, position, name, acquisition_index, frame_index = row.values()
        require(role in ROLES and type(tx) is int and 0 <= tx < len(TRANSMITTERS)
                and type(acquisition_index) is int and 0 <= acquisition_index < len(run["frames"])
                and type(frame_index) is int and 1 <= frame_index <= 20,
                f"Invalid frame coordinates in plan: {row!r}.")
        group = ROLES[role]
        target = group == "target"
        require((type(position) is int and 1 <= position <= 16) if target else position is None,
                f"Frame role {role!r} does not match position {position!r}.")
        native = run["frames"][acquisition_index]
        require(native["acquisition_index"] == acquisition_index and native["file"] == name
                and native["position_tx_frame_index"] == frame_index
                and native["active_tx_stream_ids"] == [TRANSMITTERS[tx]]
                and native.get("position_index") == position
                and native["stage"] == ("target" if target else "background_reference"),
                f"Frame coordinates disagree with the official run at index {acquisition_index}.")
        path = PurePosixPath(name)
        require(not path.is_absolute() and ".." not in path.parts and path.suffix == ".npz" and name not in seen,
                f"Invalid or reused frame member {name!r}.")
        seen.add(name)
        member = catalog["members"][name]
        require(member["member"] == f"{RUN_FOLDER}/{name}" and member["compression_method"] == ZIP_DEFLATED
                and not member["flags"] & 1 and member["compressed_bytes"] > 0 and member["bytes"] > 0,
                f"Invalid ZIP index entry for {name!r}.")
        frames[group].append((row, member))
    empty_selection = {(role, tx, None, i) for role, indices in EMPTY_ROLES.items() for tx in range(2) for i in indices}
    target_selection = {("primary", tx, position, 10) for tx in range(2) for position in range(1, 17)}
    target_selection.update(("repeat", tx, position, 16) for tx in range(2) for position in REPEAT_POSITIONS)
    for subset, selection in (("empty", empty_selection), ("target", target_selection)):
        actual = {(row["role"], row["tx"], row["position"], row["frame_index"]) for row, _ in frames[subset]}
        require(actual == selection, f"Planned {subset} frames differ from the fixed role and sampling rules.")
    return frames, {"plan_sha256": plan_sha.lower(), "acquisition_sha256": METADATA_SHA256,
                    "zip_index_sha256": index["sha256"], "run_sha256": local_run["sha256"],
                    "archive": metadata["archive"]}


def source_range(remote, start, stop):
    response = remote.range(start, stop)
    if (response.headers.get("ETag"), response.headers.get("Last-Modified")) != (ARCHIVE["etag"], ARCHIVE["last_modified"]):
        response.close()
        raise ValueError("HTTP range does not identify the pinned KU Leuven ZIP.")
    return response


def fetch_exact(remote, begin, end):
    with source_range(remote, begin, end) as response:
        data = response.raw.read(end - begin + 1)
    if len(data) != end - begin:
        raise OSError(f"Truncated ZIP header range {begin}–{end - 1}.")
    return data


def validated_prefix(header, member):
    signature, _, flags, method, _, _, crc, packed, size, name_size, extra_size = LOCAL_HEADER.unpack_from(header)
    name = member["member"].encode("ascii")
    require(signature == b"PK\x03\x04" and flags == member["flags"] and method == member["compression_method"]
            and name_size == len(name) and header[LOCAL_HEADER.size:LOCAL_HEADER.size + name_size] == name,
            f"Local ZIP header disagrees with the central directory for {member['member']}.")
    if not flags & 8:
        require(crc == int(member["crc32"], 16) and packed in {member["compressed_bytes"], 0xFFFFFFFF}
                and size in {member["bytes"], 0xFFFFFFFF}, "Local ZIP size or CRC32 differs from the catalog.")
    return LOCAL_HEADER.size + name_size, extra_size


def payload_ranges(header, member):
    prefix_size, extra_size = validated_prefix(header, member)
    require(len(header) == prefix_size + extra_size, "Invalid ZIP header cache length.")
    start = member["local_header_offset"]
    payload_start = start + len(header)
    stop = payload_start + member["compressed_bytes"]
    require(0 <= start < payload_start < stop <= RANGES["zip_central_directory"][0], "Invalid frame payload range.")
    return [start, payload_start], [payload_start, stop]


def fetch_header(remote, member):
    start = member["local_header_offset"]
    name_stop = start + LOCAL_HEADER.size + len(member["member"].encode("ascii"))
    prefix = fetch_exact(remote, start, name_stop)
    _, extra_size = validated_prefix(prefix, member)
    return prefix + (fetch_exact(remote, name_stop, name_stop + extra_size) if extra_size else b"")


def verify_local(path, member):
    digest, crc, size = sha256(), 0, 0
    with path.open("rb") as original:
        for data in iter(lambda: original.read(BUFFER), b""):
            digest.update(data)
            crc = zlib.crc32(data, crc)
            size += len(data)
    require(size == member["bytes"] and crc == int(member["crc32"], 16), f"Cached size or CRC32 changed: {path}.")
    return digest.hexdigest()


def extract_payload(remote, interval, header, header_path, path, member):
    decoder = zlib.decompressobj(-zlib.MAX_WBITS)
    digest, crc, size, received = sha256(), 0, 0, 0
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as out:
            stage = Path(out.name)
            with source_range(remote, *interval) as response:
                for block in response.iter_content(BUFFER):
                    received += len(block)
                    data = decoder.decompress(block, member["bytes"] - size + 1)
                    size += len(data)
                    if size > member["bytes"] or decoder.unconsumed_tail or decoder.unused_data:
                        raise OSError(f"Deflate stream exceeds its recorded member limits: {path.name}.")
                    out.write(data)
                    digest.update(data)
                    crc = zlib.crc32(data, crc)
        if received != member["compressed_bytes"] or size != member["bytes"] or not decoder.eof or crc != int(member["crc32"], 16):
            raise OSError(f"Range length, extracted size or CRC32 mismatch for {path.name}.")
        cache_bytes(header_path, header)
        stage.replace(path)
    finally:
        if stage is not None:
            stage.unlink(missing_ok=True)
    return digest.hexdigest()


def download_frame(path, header_path, member):
    for attempt in range(3):
        try:
            with FigshareZip(ARCHIVE) as remote:
                header = header_path.read_bytes() if header_path.is_file() else fetch_header(remote, member)
                _, interval = payload_ranges(header, member)
                digest = extract_payload(remote, interval, header, header_path, path, member)
            return header, digest
        except (OSError, RequestException, zlib.error) as exc:
            if attempt == 2:
                raise OSError(f"Cannot extract {member['member']} after three attempts.") from exc
            sleep(1 + attempt)


def cache_frame(row, member, offline):
    path = CACHE / "frames" / row["run_file"]
    header_path = path.with_suffix(".npz.zip_header")
    if path.is_file() or offline:
        header, digest = header_path.read_bytes(), verify_local(path, member)
    else:
        header, digest = download_frame(path, header_path, member)
    header_range, payload_range = payload_ranges(header, member)
    return row | member | {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": digest,
        "header_path": header_path.relative_to(ROOT).as_posix(),
        "header_sha256": sha256(header).hexdigest(),
        "archive_header_range": header_range,
        "archive_payload_range": payload_range,
    }


def cache_frames(plan_path, plan_sha, subset, *, offline=False, workers=3):
    require(subset in {"empty", "target", "all"} and 1 <= workers <= 4, "Invalid subset or worker count.")
    frames, source = locked_inputs(plan_path, plan_sha)
    receipts = {}
    for group in frames if subset == "all" else (subset,):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(cache_frame, row, member, offline): index
                    for index, (row, member) in enumerate(frames[group])}
            cached = [None] * len(jobs)
            try:
                for job in as_completed(jobs):
                    cached[jobs[job]] = job.result()
            except Exception:
                for job in jobs:
                    job.cancel()
                raise
        receipt = source | {
            "subset": group,
            "range_convention": "inclusive start, exclusive stop; no ZIP data descriptor",
            "frame_count": len(cached),
            "frames": cached,
        }
        path = MANIFEST.with_name(f"rf_{group}_receipt.json")
        raw = json_bytes(receipt)
        cache_bytes(path, raw)
        receipts[group] = {"frames": len(cached), "receipt_sha256": sha256(raw).hexdigest()}
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--subset", choices=("empty", "target", "all"), required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    result = cache_frames(args.plan, args.plan_sha256, args.subset, offline=args.offline, workers=args.workers)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
