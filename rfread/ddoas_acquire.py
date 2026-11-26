"""Cache the four pinned Round 53 DDOAS workbooks as opaque originals."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

import requests


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "output" / "ddoas_cache"
MANIFEST = ROOT / "results" / "physical_cycles" / "53" / "acquisition.json"
RECORD = "https://zenodo.org/records/3819912"
RECORD_API = "https://zenodo.org/api/records/3819912"
DOI = "10.5281/zenodo.3819912"
PAPER = "https://essd.copernicus.org/articles/12/3481/2020/"
WORKBOOK_KEYS = ("BV.xls", "AK2.xls", "TM.xls", "SI.xls")
READ_ME = "readme.txt"
PINNED_FILES = {
    "BV.xls": (5_684_224, "dd567dce3938aad74f8308e32b5df76f"),
    "AK2.xls": (3_885_056, "f1d9ec76b0aabf49dd24577ce06e844c"),
    "TM.xls": (8_473_088, "21c7e15bb179b3096300050917eddd5c"),
    "SI.xls": (6_214_656, "2e942b3c556a47821c3b84fcf91635d2"),
    READ_ME: (1_011, "e0214284f058e20f7d3975e05568c2ce"),
}
CHUNK_BYTES = 1024 * 1024


def verify_stream(chunks, key, destination=None):
    expected_size, expected_md5 = PINNED_FILES[key]
    checksum, digest, size = md5(), sha256(), 0
    for chunk in chunks:
        size += len(chunk)
        if size > expected_size:
            raise ValueError(f"Source {key} exceeds its published size of {expected_size} bytes.")
        checksum.update(chunk)
        digest.update(chunk)
        if destination is not None:
            destination.write(chunk)
    if size != expected_size:
        raise OSError(f"Truncated source {key}: received {size} of {expected_size} bytes.")
    if checksum.hexdigest() != expected_md5:
        raise ValueError(f"Source {key} differs from its published MD5.")
    return digest.hexdigest()


def download(key, url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        stage = None
        try:
            with requests.get(url, stream=True, timeout=(10, 45), headers={"Accept-Encoding": "identity"}) as response:
                response.raise_for_status()
                with NamedTemporaryFile(dir=path.parent, delete=False) as output:
                    stage = Path(output.name)
                    digest = verify_stream(response.iter_content(CHUNK_BYTES), key, output)
            stage.replace(path)
            return digest
        except (OSError, requests.RequestException):
            if attempt == 2:
                raise
            sleep(attempt + 1)
        finally:
            if stage is not None:
                stage.unlink(missing_ok=True)


def acquire_file(key, offline):
    path = CACHE / key
    url = f"{RECORD}/files/{key}?download=1"
    if path.is_file() or offline:
        with path.open("rb") as source:
            digest = verify_stream(iter(lambda: source.read(CHUNK_BYTES), b""), key)
    else:
        digest = download(key, url, path)
    size, checksum = PINNED_FILES[key]
    return {"path": path.relative_to(ROOT).as_posix(), "url": url, "bytes": size,
            "md5": checksum, "sha256": digest}


def publish_receipt(raw):
    if MANIFEST.is_file():
        if MANIFEST.read_bytes() != raw:
            raise ValueError("Reconstructed DDOAS receipt differs from the archived receipt.")
        return
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=MANIFEST.parent, delete=False) as output:
        stage = Path(output.name)
        output.write(raw)
    try:
        stage.replace(MANIFEST)
    finally:
        stage.unlink(missing_ok=True)


def acquire(offline=False):
    keys = (*WORKBOOK_KEYS, READ_ME)
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = {key: pool.submit(acquire_file, key, offline) for key in keys}
        files = {key: pending[key].result() for key in keys}
    receipt = {
        "doi": DOI,
        "version": "v2",
        "license": "CC BY 4.0",
        "record_url": RECORD,
        "record_api_url": RECORD_API,
        "paper_url": PAPER,
        "workbook_keys": list(WORKBOOK_KEYS),
        "readme_key": READ_ME,
        "scope": "Opaque original workbook bytes and published README. No workbook cells parsed.",
        "files": files,
    }
    raw = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
    publish_receipt(raw)
    return {"files": len(files), "workbooks": len(WORKBOOK_KEYS),
            "source_bytes": sum(row["bytes"] for row in files.values()), "receipt_sha256": sha256(raw).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Verify local originals and reproduce the receipt.")
    args = parser.parse_args()
    print(json.dumps(acquire(offline=args.offline), sort_keys=True))


if __name__ == "__main__":
    main()
