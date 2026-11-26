"""Acquire only the frozen EdgeRadar session clips and verify their published hashes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = Path("D:/datasets/EdgeRadar/round43")
MANIFEST = ROOT / "results/physical_cycles/43/acquisition.json"
REPOSITORY = "starbelt/er-fmcw-dataset"
COMMIT = "7c02f4d24218ed0dc56756b1bce36562eea3a169"
TREE_URL = f"https://api.github.com/repos/{REPOSITORY}/git/trees/{COMMIT}?recursive=1"
SELECTION_SHA256 = "2073edcd13a6203daa6bde7a5c509e1ec8afed71e1b8fb8f783441ece31f5678"
CLIP = re.compile(
    r"DataSet/([^/]+)/FilteredCSV/(\d{4}-\d{6})_truedist([0-9]+\.[0-9]{3})_calcdist[^/]+_img([1-9][0-9]*)\.csv"
)
DOCS = ("README.md", "FMCW_Bulk_Data_Export.py", "EdgeRadar.pdf")
EMPTY_INDICES = (1, 50, 100, 150, 200, 250, 300)
EXPECTED_BANDS = {
    "0.37-0.52": 12, "0.67-0.82": 12, "0.98-1.13": 12,
    "1.28-1.43": 12, "1.59-1.74": 12, "no_object": 1,
}


def encoded_json(value):
    return json.dumps(value, indent=2, ensure_ascii=True).encode("ascii") + b"\n"


def replace_bytes(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_bytes(content)
    temporary.replace(path)


def file_pins(destination, offline):
    tree_path = destination / "source" / "pinned_tree.json"
    if tree_path.is_file():
        tree = json.loads(tree_path.read_bytes())
    else:
        if offline:
            raise FileNotFoundError(tree_path)
        with urlopen(TREE_URL, timeout=25) as response:
            tree = json.load(response)
    if tree["sha"] != COMMIT or tree["truncated"]:
        raise ValueError("GitHub returned a different or incomplete source directory")
    elements = {}
    first_clip_sessions = {}
    empty_clips = set()
    for item in tree["tree"]:
        name = item["path"]
        if item["type"] != "blob":
            continue
        if name not in DOCS:
            matched = CLIP.fullmatch(name)
            if matched is None:
                continue
            band, session, distance, clip_text = matched.groups()
            clip = int(clip_text)
            if clip != 1 and not (band == "no_object" and clip in EMPTY_INDICES):
                continue
            if clip == 1:
                if session in first_clip_sessions:
                    raise ValueError(f"Repeated first clip session: {session}")
                first_clip_sessions[session] = band
            if band == "no_object":
                empty_clips.add((session, clip))
                if float(distance) != 0:
                    raise ValueError("Empty filename has a nonzero target label")
        elements[name] = (item["size"], item["sha"])
    canonical = [(name, *elements[name]) for name in sorted(elements)]
    encoded = json.dumps(canonical, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    if hashlib.sha256(encoded).hexdigest() != SELECTION_SHA256:
        raise ValueError("Selected source paths, sizes or SHA-1 pins differ from the frozen directory")
    if Counter(first_clip_sessions.values()) != EXPECTED_BANDS:
        raise ValueError("First-clip session coverage differs from the frozen directory")
    if len({s for s, _ in empty_clips}) != 1 or {i for _, i in empty_clips} != set(EMPTY_INDICES):
        raise ValueError("Frozen clips from the one empty session differ")
    if len({sha1 for _, sha1 in elements.values()}) != len(elements):
        raise ValueError("Repeated source Git blobs")
    if not tree_path.is_file():
        replace_bytes(tree_path, encoded_json(tree))
    return elements


def opaque_id(kind, identifier):
    return hashlib.sha256(f"EdgeRadar {kind}\0{identifier}".encode("ascii")).hexdigest()[:24]


def retrieve(name, path, size, source_sha1, offline):
    url = f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{quote(name, safe='/')}"
    local = path.is_file()
    if not local and offline:
        raise FileNotFoundError(path)
    if local:
        content = path.read_bytes()
    else:
        with urlopen(url, timeout=30) as response:
            content = response.read(size + 1)
    git_sha1 = hashlib.sha1(f"blob {size}\0".encode("ascii") + content).hexdigest()
    if len(content) != size or git_sha1 != source_sha1:
        raise ValueError(f"Content extent or pinned Git blob mismatch: {path}")
    sha256 = hashlib.sha256(content).hexdigest()
    if not local:
        replace_bytes(path, content)
    file = {"path": path.as_posix(), "bytes": size, "git_blob_sha1": git_sha1, "sha256": sha256}
    source = {"original_path": name, "url": url}
    return file, source


def column_header(path):
    with path.open("rb") as source:
        line = source.readline(512).decode("utf-8-sig")
    header = tuple(value.strip() for value in next(csv.reader([line])))
    if header != ("Time Since Start (s)", "Frequency (Hz)", "Magnitude (dBFS)", "Range (m)"):
        raise ValueError(f"Unexpected published CSV header: {path}")
    return header


def acquire(destination, manifest, offline):
    pins = file_pins(destination, offline)
    spectral_files = {}
    references = {}
    sources = {}
    documents = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        work = {}
        for name, (size, sha1) in sorted(pins.items()):
            clip_id = opaque_id("clip", sha1)
            is_document = name in DOCS
            path = destination / ("source" if is_document else "clips") / (name if is_document else f"{clip_id}.csv")
            work[name] = (clip_id, path, pool.submit(retrieve, name, path, size, sha1, offline))
        for name, (clip_id, path, task) in work.items():
            file, source = task.result()
            if name in DOCS:
                documents[name] = file | source
                continue
            header = column_header(path)
            band, timestamp, distance, clip = CLIP.fullmatch(name).groups()
            empty = band == "no_object"
            spectral_files[clip_id] = file
            references[clip_id] = {
                "session_id": opaque_id("session", timestamp),
                "day": timestamp[:4],
                "publication_session_timestamp": timestamp,
                "range_band": band,
                "target_range_m": None if empty else float(distance),
                "is_empty": empty,
                "clip_index": int(clip),
            }
            sources[clip_id] = source
    if len(spectral_files) != 67 or len({v["sha256"] for v in spectral_files.values()}) != 67:
        raise ValueError("Selected spectral file coverage is incomplete or content is duplicated")
    replace_bytes(manifest, encoded_json({
        "repository": f"https://github.com/{REPOSITORY}",
        "commit": COMMIT,
        "git_tree_api": TREE_URL,
        "selection_sha256": SELECTION_SHA256,
        "documents": documents,
        "columns": header,
        "retained_input_columns": header[:3],
        "members": dict(sorted(spectral_files.items())),
        "references": dict(sorted(references.items())),
        "original_sources": dict(sorted(sources.items())),
        "first_clip_sessions": 61,
        "independent_empty_sessions": 1,
        "total_csv_bytes": sum(row["bytes"] for row in spectral_files.values()),
    }))
    print(f"Verified {len(spectral_files)} opaque CSV files and {len(documents)} publisher documents", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    acquire(args.destination.resolve(), args.manifest.resolve(), args.offline)


if __name__ == "__main__":
    main()
