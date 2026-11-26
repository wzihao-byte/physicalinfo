"""Extract the eight AOP scans from the verified RoboLoc-G v2 CSV archive."""

import argparse
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from .roboloc_g_acquire import (
    API, DOI, RECORD, ROOT, DESTINATION as PREVIOUS_DATA, MANIFEST as REFERENCE_MANIFEST, RF_MANIFEST,
    RADAR_ARCHIVE, RADAR_COLUMNS, RADAR_PIN, TAKES, digests, replace_bytes, write_json,
)


DESTINATION = Path("D:/datasets/RoboLoc_G/round40")
MANIFEST = ROOT / "results/physical_cycles/40/aop_acquisition.json"
SOURCE = PREVIOUS_DATA / RADAR_ARCHIVE


def acquire(source, destination, manifest):
    radar_directory = json.loads(REFERENCE_MANIFEST.read_bytes())["radar_archive_directory_only"]
    previous_archive = json.loads(RF_MANIFEST.read_bytes())["archive"]
    payload = source.read_bytes()
    archive_hashes = digests(payload)
    if (len(payload), hashlib.md5(payload).hexdigest()) != RADAR_PIN:
        raise ValueError(f"Source size or release MD5 mismatch: {source}")
    if any(previous_archive[key] != value for key, value in archive_hashes.items()):
        raise ValueError(f"Source differs from the verified round 39 archive: {source}")

    members = {}
    with ZipFile(source) as archive:
        if len(archive.infolist()) != radar_directory["zip_entry_count"]:
            raise ValueError("Published ZIP directory entry count differs from the reference index")
        for take in TAKES:
            name = f"SENSORS_MEASUREMENTS_CSV/AOP/{take}/radar_scan.csv"
            entry = archive.getinfo(name)
            metadata = {
                "size": entry.file_size,
                "compressed_size": entry.compress_size,
                "zip_local_header_offset": entry.header_offset,
                "compression_type": entry.compress_type,
                "crc32": f"{entry.CRC:08x}",
            }
            if metadata != radar_directory["member_metadata"][name]:
                raise ValueError(f"Published ZIP metadata differs for {name}")
            data = archive.read(entry)
            hashes = digests(data)
            if len(data) != metadata["size"] or hashes["crc32"] != metadata["crc32"]:
                raise ValueError(f"Published member size or CRC mismatch for {name}")
            header = BytesIO(data).readline().decode("utf-8-sig")
            columns = next(csv.reader([header]))
            if len(columns) != len(RADAR_COLUMNS) or set(columns) != RADAR_COLUMNS:
                raise ValueError(f"Unexpected radar CSV columns in {name}: {columns}")
            path = destination / name
            if not path.is_file() or path.read_bytes() != data:
                replace_bytes(path, data)
            members[name] = {"path": path.as_posix(), **metadata, **hashes, "columns": columns}

    write_json(manifest, {
        "record": RECORD,
        "api": API,
        "doi": DOI,
        "release": "v2",
        "archive": previous_archive | {"path": source.as_posix()},
        "radars": ("AOP",),
        "takes": TAKES,
        "members": members,
    })
    print(f"Verified {len(members)} AOP CSV member hashes and original headers", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=SOURCE)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    acquire(args.archive.resolve(), args.destination.resolve(), args.manifest.resolve())


if __name__ == "__main__":
    main()
