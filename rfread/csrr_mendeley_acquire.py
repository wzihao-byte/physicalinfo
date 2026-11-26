"""Acquire the pinned Barcelona CSRR release without opening spectral CSVs."""

from __future__ import annotations

import argparse
from hashlib import md5, sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile
from time import sleep
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import requests


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "output" / "csrr_mendeley_cache"
MANIFEST = ROOT / "results" / "physical_cycles" / "55" / "acquisition.json"
ID = "25569r4vdn"
VERSION = 1
DOI = f"10.17632/{ID}.{VERSION}"
SITE = "https://data.mendeley.com"
DATASET_URL = f"{SITE}/datasets/{ID}/{VERSION}"
SNAPSHOT_URL = f"{SITE}/public-api/datasets/{ID}/snapshot/{VERSION}"
ARCHIVE_URL = f"{SITE}/public-api/zip/{ID}/download/{VERSION}"
AUTHOR_PAPER = "https://diposit.ub.edu/items/b432a528-a6c7-46b2-b997-792849fe52b4"
SNAPSHOT_BYTES = 4_608
SNAPSHOT_SHA = "b71dbfe1de72ddc3573fbd08ec57bd740e999f45157a0c24f8ee36bf3554446e"
ARCHIVE_BYTES = 1_184_759
ARCHIVE_ETAG = '"fe6a6a3c88c4fb2efd99289f941494a0"'
ARCHIVE_SHA = "c6ee66eb8268bbbec5d9e47d900f6c9b7f953df81752fb83a7e0cf59e5ae68e1"
ARCHIVE_MODIFIED = "Thu, 05 Mar 2026 15:36:37 GMT"
ZIP_INDEX_START = 1_112_862
ZIP_INDEX_SHA = "bb9ef85d85cd7a2bfb8ef4db0475eb180716898a2bbb37533a1bff6a085e6222"
PREFIX = ("Ethanol-Water mixtures S_21 magnitude measurements", "ethanolWater_Publish")
SESSIONS = ("20241217_1500", "20241217_1700", "20241218_1100", "20241218_1855", "20241219_1438")
LEVELS = (10, 20, 30, 40, 50, 60, 70, 80, 96)
SAMPLE_NAME = re.compile(r"x(\d{2})_v(\d{2})_(\d{8})(?:_(\d+))?\.csv")
ORDER_LABEL = re.compile(r"x(\d{2})")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def serialise(payload):
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def publish(path, contents):
    if path.is_file():
        require(path.read_bytes() == contents, f"Recreated bytes differ from archive {path.name}.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        stage = Path(output.name)
        output.write(contents)
    try:
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)


def fetch(url, size, headers):
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(10, 35), headers={"Accept-Encoding": "identity"}) as response:
                response.raise_for_status()
                require(response.status_code == 200 and all(response.headers.get(key) == val for key, val in headers.items()),
                        f"Unexpected response status or source identity at {url}.")
                contents = bytearray()
                for chunk in response.iter_content(64 * 1024):
                    contents.extend(chunk)
                    require(len(contents) <= size, f"Response exceeds pinned size for {url}.")
            if len(contents) != size:
                raise OSError(f"Truncated response for {url}: {len(contents)} of {size} bytes.")
            return bytes(contents)
        except (OSError, requests.RequestException):
            if attempt == 2:
                raise
            sleep(attempt + 1)


def source_bytes(path, url, size, offline, headers):
    contents = path.read_bytes() if path.is_file() or offline else fetch(url, size, headers)
    require(len(contents) == size, f"Source {path.name} differs from published size.")
    return contents


def file_proof(path, raw):
    return {"path": path.relative_to(ROOT).as_posix(), "bytes": len(raw), "sha256": sha256(raw).hexdigest()}


def read_snapshot(raw):
    require(sha256(raw).hexdigest() == SNAPSHOT_SHA, "Mendeley snapshot response changed.")
    metadata = json.loads(raw)
    require((metadata["id"], metadata["version"], metadata["doi"]) == (ID, VERSION, DOI)
            and not metadata["is_confidential"] and not metadata["is_metadata_only"],
            "Unexpected Mendeley release identity.")
    return metadata


def classify(path):
    parts = path.parts
    require(len(parts) >= 4 and parts[:2] == PREFIX and parts[2] in SESSIONS and ".." not in parts,
            f"Unexpected published ZIP path {path}.")
    detail = {"session": parts[2]}
    if len(parts) == 4 and path.name in {"randomList.txt", "radnomList.txt"}:
        return detail | {"role": "order"}
    if len(parts) == 4 and path.name == "baseline1p6to3GHz.csv":
        return detail | {"role": "baseline"}
    match = SAMPLE_NAME.fullmatch(path.name)
    require(len(parts) == 5 and parts[3] in {f"x{level}" for level in LEVELS} and match is not None,
            f"Unexpected published sample filename {path}.")
    concentration, vial, file_date, repetition = match.groups()
    return detail | {"role": "sample", "folder_ethanol_percent": int(parts[3][1:]),
                     "prefix_ethanol_percent": int(concentration), "vial": int(vial),
                     "filename_date": file_date, "filename_repetition": repetition}


def verify_index(archive):
    members, orders = {}, {}
    for item in archive.infolist():
        if item.is_dir():
            continue
        name = item.filename
        labels = classify(PurePosixPath(name))
        require(name not in members and item.compress_type in {ZIP_DEFLATED, ZIP_STORED} and not item.flag_bits & 1,
                f"Duplicate or unsupported ZIP member {name}.")
        members[name] = labels | {"bytes": item.file_size, "compressed_bytes": item.compress_size,
                                  "crc32": f"{item.CRC:08x}", "local_header_offset": item.header_offset}
        if labels["role"] == "order":
            orders[labels["session"]] = item
    for session in SESSIONS:
        session_roles = [row["role"] for row in members.values() if row["session"] == session]
        require(session_roles.count("sample") == 90 and session_roles.count("baseline") == 1
                and session_roles.count("order") == 1, f"The expected 90/1/1 archive split changed for {session}.")
    return members, orders


def read_order_lists(archive, items):
    receipts = {}
    for session, item in items.items():
        raw = archive.read(item)
        labels = [row.strip() for row in raw.decode("utf-8-sig").splitlines() if row.strip()]
        require(len(labels) == 90, f"Unexpected number of author order rows at {session}.")
        matches = [ORDER_LABEL.fullmatch(label) for label in labels]
        path = CACHE / "orders" / f"{session}.txt"
        publish(path, raw)
        receipts[session] = file_proof(path, raw) | {"member": item.filename, "crc32": f"{item.CRC:08x}",
                    "vial_ids": [int(match[1]) if match is not None else None for match in matches],
                    "invalid_labels": [{"position": i, "label": label} for i, (label, match) in
                                       enumerate(zip(labels, matches), 1) if match is None]}
    return receipts


def acquire(offline=False):
    snapshot_path = CACHE / "source_snapshot.json"
    snapshot = source_bytes(snapshot_path, SNAPSHOT_URL, SNAPSHOT_BYTES, offline, {})
    release = read_snapshot(snapshot)
    archive_path = CACHE / "source_archive.zip"
    archive_pin = {"ETag": ARCHIVE_ETAG, "Last-Modified": ARCHIVE_MODIFIED, "Content-Length": str(ARCHIVE_BYTES)}
    source = source_bytes(archive_path, ARCHIVE_URL, ARCHIVE_BYTES, offline, archive_pin)
    require(sha256(source).hexdigest() == ARCHIVE_SHA, "Published ZIP SHA-256 changed.")
    require(sha256(source[ZIP_INDEX_START:]).hexdigest() == ZIP_INDEX_SHA, "Published ZIP central directory changed.")
    with ZipFile(BytesIO(source)) as archive:
        members, orders = verify_index(archive)
        order_receipts = read_order_lists(archive, orders)

    publish(snapshot_path, snapshot)
    publish(archive_path, source)
    index_path = CACHE / "archive_index.json"
    index = serialise({"members": members})
    publish(index_path, index)
    receipt = {
        "doi": DOI, "dataset_id": ID, "version": VERSION, "dataset_url": DATASET_URL, "author_paper_url": AUTHOR_PAPER,
        "license": release["licence"]["short_name"], "published": release["publish_date"], "sessions": list(SESSIONS),
        "snapshot": file_proof(snapshot_path, snapshot) | {"url": SNAPSHOT_URL},
        "archive": file_proof(archive_path, source) | {"url": ARCHIVE_URL, "etag": ARCHIVE_ETAG,
                    "last_modified": ARCHIVE_MODIFIED, "md5": md5(source).hexdigest(),
                    "central_directory_and_end_sha256": ZIP_INDEX_SHA,
                    "central_directory_and_end_range": [ZIP_INDEX_START, ARCHIVE_BYTES]},
        "member_index": file_proof(index_path, index) | {"file_members": len(members)},
        "order_lists": order_receipts,
        "scope": "Opaque ZIP, central index and author order texts. Only author order members decompressed and CRC-verified.",
    }
    raw = serialise(receipt)
    publish(MANIFEST, raw)
    return {"archive_sha256": receipt["archive"]["sha256"], "receipt_sha256": sha256(raw).hexdigest(),
            "file_members": len(members), "orders_read": len(order_receipts), "spectral_members_read": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Verify the local archive and reproduce the receipt.")
    args = parser.parse_args()
    print(json.dumps(acquire(offline=args.offline), sort_keys=True))


if __name__ == "__main__":
    main()
