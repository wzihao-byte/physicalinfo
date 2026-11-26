"""Pack only the locked FRGen21 radar members into deterministic local ZIPs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import time
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo
import zlib

import requests

from .operanet_acquire import BLOCK_BYTES, FigshareZip
from .zf_frgen21_acquire import API, ARCHIVES, DATA, DOI, MANIFEST, RECORD, RF_ARCHIVES, file_url, write_manifest


PLAN = MANIFEST.with_name("rf_plan.json")
PLAN_SHA256 = "6fe854933b4e3536514137a695c53b546525af86d58c1a5bd9c0c05415e696b3"
OUTPUT = MANIFEST.with_name("rf_acquisition.json")
RANGE_BYTES = 8 * 1024 * 1024
COALESCE_GAP_BYTES = 128 * 1024
MULTIPART_RANGE_COUNT = 12
LOCAL_HEADER = struct.Struct("<4s5H3I2H")
CONTENT_RANGE = re.compile(rb"bytes (\d+)-(\d+)/(\d+)")


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def read_plan(path):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != PLAN_SHA256:
        raise ValueError("Unexpected locked RF plan SHA-256.")
    plan = json.loads(payload)
    if set(plan["sequences"]) != set(RF_ARCHIVES):
        raise ValueError("Unexpected sequences in the locked RF plan.")
    return plan


def indexed_members(sequence, frames):
    archive_size, md5, count = ARCHIVES[sequence]
    archive_name = f"{sequence}.zip"
    source = {"download_url": file_url(archive_name), "size": archive_size, "zenodo_md5": md5}
    pattern = f"{sequence}/radar/frame_%06d.pcd"
    if frames != sorted(set(frames)) or any(not 0 <= row < count - 3 for row in frames):
        raise ValueError(f"Invalid frame IDs for {sequence}.")
    expected = {pattern % row: row for row in frames}
    with FigshareZip(source) as remote, ZipFile(remote) as archive:
        directory = sorted(archive.infolist(), key=lambda item: item.header_offset)
        directory_start = archive.start_dir
    if len(directory) != count:
        raise ValueError(f"Unexpected ZIP directory length for {archive_name}.")
    selected = []
    for entry, stop in zip(directory, [item.header_offset for item in directory[1:]] + [directory_start]):
        if entry.filename not in expected:
            continue
        if entry.header_offset + LOCAL_HEADER.size + entry.compress_size > stop:
            raise ValueError(f"Invalid advance for {entry.filename}.")
        selected.append((expected[entry.filename], entry, stop))
    if {row for row, _, _ in selected} != set(frames) or len(selected) != len(frames):
        raise ValueError(f"The remote ZIP directory lacks the selected records in {sequence}.")
    return source, selected


def available_bytes(destination, sequence, archive_size):
    complete = destination / f"{sequence}.zip"
    if complete.is_file() and complete.stat().st_size == archive_size:
        return [(0, archive_size, complete)]
    regions = []
    prefix = destination / f"{sequence}.zip.part"
    if prefix.is_file() and 0 < prefix.stat().st_size <= archive_size:
        regions.append((0, prefix.stat().st_size, prefix))
    for path in sorted(destination.glob(f"{sequence}.zip.range_*_*")):
        _, first, stop = path.name.rsplit("_", 2)
        start, end = int(first), int(stop)
        if 0 <= start < end <= archive_size and end - start == path.stat().st_size:
            regions.append((start, end, path))
    return regions


def group_members(members, regions):
    groups = []
    for row, entry, stop in members:
        start = entry.header_offset
        local = next(((first, path) for first, end, path in regions if first <= start and stop <= end), None)
        if (groups and 0 <= start - groups[-1][1] <= COALESCE_GAP_BYTES
                and groups[-1][2] == local and stop - groups[-1][0] <= RANGE_BYTES):
            base, _, previous_local, selected = groups[-1]
            selected.append((row, entry, stop))
            groups[-1] = base, stop, previous_local, selected
        else:
            groups.append((start, stop, local, [(row, entry, stop)]))
    return groups


def parse_multipart(payload, expected, archive_size):
    stream = BytesIO(payload)
    boundary = stream.readline().rstrip(b"\r\n")
    if not boundary:
        boundary = stream.readline().rstrip(b"\r\n")
    if not boundary.startswith(b"--") or len(boundary) > 100:
        raise OSError("Invalid Zenodo multipart boundary.")
    result = {}
    while True:
        headers = {}
        while line := stream.readline(4096):
            if not line.strip():
                break
            name, separator, value = line.partition(b":")
            if not separator:
                raise OSError("Invalid Zenodo multipart headers.")
            headers[name.lower()] = value.strip()
        location = CONTENT_RANGE.fullmatch(headers.get(b"content-range", b""))
        if location is None:
            raise OSError("Zenodo multipart part lacks its Content-Range.")
        start, end, total = map(int, location.groups())
        interval = start, end + 1
        if interval not in expected or interval in result or total != archive_size:
            raise OSError(f"Unexpected Zenodo multipart interval {interval}.")
        data = stream.read(end - start + 1)
        if len(data) != end - start + 1 or stream.readline() not in (b"\n", b"\r\n"):
            raise OSError(f"Truncated Zenodo multipart interval {interval}.")
        result[interval] = data
        next_delimiter = stream.readline().rstrip(b"\r\n")
        if next_delimiter == boundary + b"--":
            if result.keys() != expected or stream.read().strip():
                raise OSError("Zenodo multipart release omitted a range.")
            return result
        if next_delimiter != boundary:
            raise OSError("Zenodo multipart boundary differs between parts.")


def remote_ranges(source, ranges):
    requested = "bytes=" + ",".join(f"{start}-{stop - 1}" for start, stop in ranges)
    headers = {"Range": requested, "Accept-Encoding": "identity"}
    expected_size = sum(stop - start for start, stop in ranges)
    size = source["size"]
    url = source["download_url"]
    for attempt in range(4):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(12, 45)) as response:
                if response.status_code == 429:
                    delay = max(1, min(60, int(response.headers.get("Retry-After", 10))))
                    response.close()
                    time.sleep(delay)
                    continue
                if response.status_code != 206:
                    raise OSError(f"Expected partial content for {requested}, received {response.status_code}.")
                limit = expected_size + 1024 * len(ranges)
                payload = response.raw.read(limit + 1)
                if len(payload) > limit:
                    raise OSError("Zenodo byte range response exceeded its transfer bound.")
                if len(ranges) == 1:
                    start, stop = ranges[0]
                    if (len(payload) != stop - start
                            or response.headers.get("Content-Range") != f"bytes {start}-{stop - 1}/{size}"):
                        raise OSError(f"Unexpected Zenodo range [{start}, {stop}).")
                    return {(start, stop): payload}
                return parse_multipart(payload, set(ranges), size)
        except (requests.RequestException, OSError):
            if attempt == 3:
                raise
            time.sleep(attempt + 1)
    raise OSError(f"Zenodo rate limit persisted for {requested}.")


def read_local_range(start, stop, region):
    first, path = region
    with path.open("rb") as stream:
        stream.seek(start - first)
        payload = stream.read(stop - start)
    if len(payload) != stop - start:
        raise ValueError(f"Short local ZIP interval in {path}.")
    return payload


def remote_batches(groups):
    batch, size = [], 0
    for group in groups:
        start, stop, local, _ = group
        if local is not None:
            continue
        length = stop - start
        if batch and (len(batch) == MULTIPART_RANGE_COUNT or size + length > RANGE_BYTES):
            yield batch
            batch, size = [], 0
        batch.append(group)
        size += length
    if batch:
        yield batch


def read_batch(source, groups):
    ranges = [(start, stop) for start, stop, _, _ in groups]
    downloaded = remote_ranges(source, ranges)
    return [entry for start, stop, _, members in groups
            for entry in decode_interval(start, downloaded.pop((start, stop)), members)]


def read_local_group(group):
    start, stop, region, members = group
    return decode_interval(start, read_local_range(start, stop, region), members)


def decode_interval(start, payload, members):
    result = []
    for row, entry, end in members:
        offset = entry.header_offset - start
        signature, _, flags, method, _, _, _, _, _, name_length, extra_length = LOCAL_HEADER.unpack_from(payload, offset)
        name_start = offset + LOCAL_HEADER.size
        name = payload[name_start:name_start + name_length].decode("utf-8" if flags & 0x800 else "cp437")
        data_start = name_start + name_length + extra_length
        data_end = data_start + entry.compress_size
        if (signature != b"PK\x03\x04" or flags & 1 or method != entry.compress_type
                or name != entry.filename or data_end > end - start):
            raise ValueError(f"Unexpected ZIP member header for {entry.filename}.")
        stored = payload[data_start:data_end]
        if method == ZIP_DEFLATED:
            contents = zlib.decompress(stored, -zlib.MAX_WBITS)
        elif method == ZIP_STORED:
            contents = stored
        else:
            raise ValueError(f"Unsupported ZIP method for {entry.filename}.")
        if (len(contents), zlib.crc32(contents)) != (entry.file_size, entry.CRC):
            raise ValueError(f"ZIP member CRC or size differs for {entry.filename}.")
        result.append((row, entry, contents))
    return result


def summarize_selected(path, sequence, frames, source, entries, remote_bytes):
    by_frame = {row: entry for row, entry, _ in entries}
    members = [[row, by_frame[row].file_size, f"{by_frame[row].CRC:08x}"] for row in frames]
    full_hash = file_sha256(path)
    with ZipFile(path) as archive:
        for entry, (row, size, crc) in zip(archive.infolist(), members, strict=True):
            if (entry.filename, entry.file_size, f"{entry.CRC:08x}") != (
                f"{sequence}/radar/frame_{row:06d}.pcd", size, crc
            ):
                raise ValueError(f"Planned ZIP verification failed for {entry.filename}.")
        failed = archive.testzip()
        if failed is not None:
            raise ValueError(f"Planned ZIP CRC mismatch for {failed}.")
    print(f"Verified {path.as_posix()} ({len(members)} members), SHA-256 {full_hash}.", flush=True)
    return {
        "path": path.as_posix(), "bytes": path.stat().st_size, "sha256": full_hash,
        "source_archive": dict(name=f"{sequence}.zip", **source), "member_count": len(members),
        "member_columns": ["frame", "uncompressed_bytes", "source_crc32"],
        "members": members, "remote_range_bytes": remote_bytes,
    }


def write_selected(path, sequence, frames, source, groups, workers):
    temporary = path.with_suffix(".zip.part")
    batches = list(remote_batches(groups))
    print(f"{sequence}: {len(batches)} remote multi-range requests planned.", flush=True)
    futures = [workers.submit(read_local_group, group) for group in groups if group[2] is not None]
    futures.extend(workers.submit(read_batch, source, batch) for batch in batches)
    try:
        verified = {row: (entry, contents) for future in futures for row, entry, contents in future.result()}
        if set(verified) != set(frames):
            raise ValueError(f"Planned frames are incomplete for {sequence}.")
        with ZipFile(temporary, mode="w", compression=ZIP_STORED) as archive:
            for row in frames:
                original, contents = verified.pop(row)
                entry = ZipInfo(original.filename)
                entry.compress_type = ZIP_STORED
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, contents)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def acquire(destination, manifest, plan_path):
    plan = read_plan(plan_path)
    destination.mkdir(parents=True, exist_ok=True)
    frames = {sequence: plan["sequences"][sequence]["frames"] for sequence in RF_ARCHIVES}
    with ThreadPoolExecutor(max_workers=len(frames)) as index_workers:
        pending = {sequence: index_workers.submit(indexed_members, sequence, rows) for sequence, rows in frames.items()}
        indexed = {sequence: future.result() for sequence, future in pending.items()}
    outputs = {}
    with ThreadPoolExecutor(max_workers=10) as workers:
        for sequence, (source, entries) in indexed.items():
            path = destination / f"{sequence}_planned.zip"
            if path.is_file():
                outputs[sequence] = summarize_selected(path, sequence, frames[sequence], source, entries, 0)
                continue
            regions = available_bytes(destination, sequence, source["size"])
            groups = group_members(entries, regions)
            print(f"{sequence}: {len(entries)} planned members across {len(groups)} coalesced intervals.", flush=True)
            write_selected(path, sequence, frames[sequence], source, groups, workers)
            remote_bytes = sum(stop - start for start, stop, local, _ in groups if local is None)
            outputs[sequence] = summarize_selected(path, sequence, frames[sequence], source, entries, remote_bytes)
    write_manifest(manifest, {
        "record": RECORD, "api": API, "doi": DOI,
        "plan_sha256": PLAN_SHA256, "protocol_sha256": plan["protocol_sha256"],
        "reference_screen_sha256": plan["reference_screen_sha256"],
        "scope": "Only locked PCD members were decoded. Each source member CRC was verified. "
                 "Published MD5 refers to the complete source archive.",
        "archives": outputs,
    })


def verify_local(destination, manifest, plan_path):
    plan = read_plan(plan_path)
    receipt = json.loads(manifest.read_text(encoding="utf-8"))
    if (receipt["plan_sha256"] != PLAN_SHA256 or receipt["protocol_sha256"] != plan["protocol_sha256"]
            or receipt["reference_screen_sha256"] != plan["reference_screen_sha256"]
            or set(receipt["archives"]) != set(RF_ARCHIVES)):
        raise ValueError("The acquisition manifest does not match the locked RF plan.")
    for sequence, report in receipt["archives"].items():
        path = destination / f"{sequence}_planned.zip"
        if path.stat().st_size != report["bytes"] or file_sha256(path) != report["sha256"]:
            raise ValueError(f"Planned ZIP size or SHA-256 differs for {sequence}.")
        frames = plan["sequences"][sequence]["frames"]
        if [row for row, _, _ in report["members"]] != frames or report["member_count"] != len(frames):
            raise ValueError(f"Planned frame list differs for {sequence}.")
        with ZipFile(path) as archive:
            for entry, (row, size, crc) in zip(archive.infolist(), report["members"], strict=True):
                if (entry.filename, entry.file_size, f"{entry.CRC:08x}") != (
                    f"{sequence}/radar/frame_{row:06d}.pcd", size, crc
                ):
                    raise ValueError(f"Planned ZIP index differs for {entry.filename}.")
            failed = archive.testzip()
            if failed is not None:
                raise ValueError(f"Planned ZIP CRC mismatch for {failed}.")
        print(f"Verified {len(frames)} planned members in {path.as_posix()}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DATA)
    parser.add_argument("--manifest", type=Path, default=OUTPUT)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--offline", action="store_true", help="Verify existing planned archives and acquisition manifest.")
    args = parser.parse_args()
    action = verify_local if args.offline else acquire
    action(args.destination.resolve(), args.manifest.resolve(), args.plan.resolve())


if __name__ == "__main__":
    main()
