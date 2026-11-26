"""Acquire the pinned Round 54 Wasatch CSV without parsing its measurements."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from zipfile import ZipFile

import requests


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "output" / "eidc_wasatch_cache"
MANIFEST = ROOT / "results" / "physical_cycles" / "54" / "acquisition.json"
RECORD = "3912c291-3199-445a-8da4-d5cf2efbc7ca"
DOI = f"10.5285/{RECORD}"
CATALOGUE = f"https://catalogue.ceh.ac.uk/documents/{RECORD}"
PACKAGE = f"https://data-package.ceh.ac.uk/data/{RECORD}.zip"
SUPPORT = f"https://data-package.ceh.ac.uk/sd/{RECORD}.zip"
WASATCH = "8_wasatch_soil.csv"
CRATE = "ro-crate-metadata.json"
DOCS = "dielectric_supporting_documentation_v2.docx"
PINNED = {
    WASATCH: (PACKAGE, f"data/{WASATCH}", 21_081, "d1e3e681e59215c5e72d119f0f93b26ee4593782662474470a54d19b32136e58"),
    CRATE: (SUPPORT, CRATE, 9_449, "8881851304b40e7e17df727d06e9a328891e77b4b3066463423ba2e480af7a80"),
    DOCS: (SUPPORT, f"supporting-documents/{DOCS}", 50_865, "5a5ad405d6851fb99cac947541fe695ebdfe8c11cab21320e26a9058994727dd"),
}
MAX_PACKAGE_BYTES = 512 * 1024


def verify_bytes(key, contents):
    _, _, size, digest = PINNED[key]
    if len(contents) != size or sha256(contents).hexdigest() != digest:
        raise ValueError(f"Published length or SHA-256 does not match {key}.")


def verify_crate(contents):
    _, member, size, digest = PINNED[WASATCH]
    [item] = [item for item in json.loads(contents)["@graph"] if item.get("@id") == member]
    if (item["encodingFormat"], item["contentUrl"], item["bytes"], item["sha256"]) != ("text/csv", member, size, digest):
        raise ValueError("Official RO-Crate does not match the pinned Wasatch member.")
    return item["lastModified"]


def fetch_package(url):
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(10, 30), headers={"Accept-Encoding": "identity"}) as response:
                response.raise_for_status()
                package = bytearray()
                for chunk in response.iter_content(64 * 1024):
                    package.extend(chunk)
                    if len(package) > MAX_PACKAGE_BYTES:
                        raise ValueError(f"EIDC archive exceeds the bounded transfer limit: {url}")
            return BytesIO(package)
        except (OSError, requests.RequestException):
            if attempt == 2:
                raise
            sleep(attempt + 1)


def selected_bytes(keys, url, offline):
    contents = {}
    needed = []
    for key in keys:
        path = CACHE / key
        if path.is_file() or offline:
            contents[key] = path.read_bytes()
        else:
            needed.append(key)
    if needed:
        with fetch_package(url) as package, ZipFile(package) as archive:
            for key in needed:
                _, member, expected_size, _ = PINNED[key]
                info = archive.getinfo(member)
                if info.file_size != expected_size or sum(item.filename == member for item in archive.infolist()) != 1:
                    raise ValueError(f"Duplicate member or unexpected archive size for {member}.")
                contents[key] = archive.read(info)
    for key, content in contents.items():
        verify_bytes(key, content)
    return contents


def publish(path, contents):
    if path.is_file():
        if path.read_bytes() != contents:
            raise ValueError(f"Reconstructed bytes differ from the archived file {path}.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        stage = Path(output.name)
        output.write(contents)
    try:
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)


def acquire(offline=False):
    contents = selected_bytes((CRATE, DOCS), SUPPORT, offline)
    source_modified = verify_crate(contents[CRATE])
    contents.update(selected_bytes((WASATCH,), PACKAGE, offline))

    files = {}
    for key, data in contents.items():
        path = CACHE / key
        publish(path, data)
        url, member, size, digest = PINNED[key]
        files[key] = {"path": path.relative_to(ROOT).as_posix(), "package_url": url,
                      "member": member, "bytes": size, "sha256": digest}
    receipt = {
        "doi": DOI,
        "catalogue_url": CATALOGUE,
        "catalogue_json_url": CATALOGUE + "?format=json",
        "publication_date": "2024-05-10",
        "license": "Open Government Licence v3.0",
        "data_version": None,
        "csv_key": WASATCH,
        "csv_ro_crate_last_modified": source_modified,
        "scope": "One opaque measurement CSV and its official RO-Crate and documentation. No measurement values parsed.",
        "files": files,
    }
    raw = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
    publish(MANIFEST, raw)
    return {"csv_files": 1, "retained_bytes": sum(row["bytes"] for row in files.values()),
            "receipt_sha256": sha256(raw).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Verify local originals and reproduce the receipt.")
    args = parser.parse_args()
    print(json.dumps(acquire(offline=args.offline), sort_keys=True))


if __name__ == "__main__":
    main()
