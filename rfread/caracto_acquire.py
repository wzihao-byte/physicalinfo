"""Acquire the pinned CaRaCTO-3D release without decoding radar arrays."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = Path("D:/datasets/CaRaCTO-3D/round44")
MANIFEST = ROOT / "results/physical_cycles/44/acquisition.json"
DATASET = "dfki-av/CaRaCTO-3D"
REVISION = "6f508d0acfce61ecfe8687c6be2ca127b0261bbf"
LOADER_REVISION = "5902f2140262ba2b91be2dbde4c8e19bedc83edd"
SELECTION_SHA256 = "f18ba52cce36222ed1f114732f0d620043f7b0f039b7da5ae98a9734bc9b6c0a"
CHRONOLOGY_SHA256 = "e212c8359c13f9abd5517a7f4a7a4811502edf58b0d21e6635c966c2a263e738"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET}"
TREE_URL = f"https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}?recursive=true"
RAW_LOADER_URL = f"https://raw.githubusercontent.com/{DATASET}/{LOADER_REVISION}"
POSITION = re.compile(
    r"(Position_\d{2})/(ground_truth\.json|radar\.npz|camera/frame_timestamps_ms\.json)"
)
TIMESTAMP_FILE = "frame_timestamps_ms.json"
METADATA = {
    "README.md", "LICENSE", "positions.json", "calibration/axis_convention.json",
    "calibration/radar_rig_markers.json", "calibration/camera_intrinsics.json",
}
LOADER = {
    "caracto/dataset/caracto_dataset.py": (9038, "205633e6fa6fb5987629c9b448951b7f05c3af11"),
    "caracto/dataset/file_readers.py": (1831, "628feb56d777e93ae626b9916a4486c26fb7b483"),
}


def git_blob_sha1(content):
    return hashlib.sha1(f"blob {len(content)}\0".encode("ascii") + content).hexdigest()


def replace_bytes(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_bytes(content)
    temporary.replace(path)


def write_json(path, value):
    replace_bytes(path, json.dumps(value, indent=2, ensure_ascii=True).encode("ascii") + b"\n")


def selected_pins(destination, offline):
    pin_path = destination / "source" / "release_pins.json"
    chronology_path = destination / "source" / "chronology_pins.json"
    have_pins = pin_path.is_file() and chronology_path.is_file()
    if have_pins:
        pins = json.loads(pin_path.read_bytes())
        chronology = json.loads(chronology_path.read_bytes())
    else:
        if offline:
            raise FileNotFoundError(pin_path if not pin_path.is_file() else chronology_path)
        pins = []
        chronology = []
        page = TREE_URL
        while page:
            with urlopen(page, timeout=20) as response:
                for row in json.load(response):
                    name = row["path"]
                    if name in METADATA or POSITION.fullmatch(name):
                        collection = chronology if name.endswith("/" + TIMESTAMP_FILE) else pins
                        collection.append(row)
                link = response.headers.get("Link", "")
            next_page = re.search(r'<([^>]+)>; rel="next"', link)
            page = next_page[1] if next_page else None
    verify_selection(pins, SELECTION_SHA256)
    verify_selection(chronology, CHRONOLOGY_SHA256)
    if not have_pins:
        write_json(pin_path, sorted(pins, key=lambda pin: pin["path"]))
        write_json(chronology_path, sorted(chronology, key=lambda pin: pin["path"]))
    return sorted(pins + chronology, key=lambda pin: pin["path"])


def verify_selection(pins, expected_digest):
    canonical = sorted(
        (pin["path"], pin["size"], pin["oid"], pin.get("lfs", {}).get("oid")) for pin in pins
    )
    encoding = json.dumps(canonical, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    if hashlib.sha256(encoding).hexdigest() != expected_digest:
        raise ValueError("Release file list, size or hash differs from the fixed revision")
    for pin in pins:
        if "lfs" in pin:
            lfs = pin["lfs"]
            pointer = (
                f"version https://git-lfs.github.com/spec/v1\noid sha256:{lfs['oid']}\nsize {lfs['size']}\n"
            ).encode("ascii")
            if lfs["size"] != pin["size"] or len(pointer) != lfs["pointerSize"] or git_blob_sha1(pointer) != pin["oid"]:
                raise ValueError(f"Git LFS pointer differs from the published blob: {pin['path']}")


def retrieve(path, url, size, blob, offline, lfs=None):
    local = path.is_file()
    if not local and offline:
        raise FileNotFoundError(path)
    if local:
        content = path.read_bytes()
    else:
        with urlopen(url, timeout=30) as response:
            content = response.read(size + 1)
    sha256 = hashlib.sha256(content).hexdigest()
    check = sha256 == lfs if lfs else git_blob_sha1(content) == blob
    if len(content) != size or not check:
        raise ValueError(f"File does not match the published hash and size: {path}")
    if not local:
        replace_bytes(path, content)
    return {"path": path.as_posix(), "bytes": size, "sha256": sha256, "git_blob_sha1": blob, "lfs_sha256": lfs}


def opaque_position(position):
    return hashlib.sha256(f"CaRaCTO-3D placement\0{REVISION}\0{position}".encode("ascii")).hexdigest()[:24]


def camera_clock(path):
    values = json.loads(Path(path).read_bytes())
    if (
        not isinstance(values, list)
        or not values
        or any(type(value) is not int or value <= 0 for value in values)
        or any(previous > current for previous, current in zip(values, values[1:]))
    ):
        raise ValueError(f"Invalid chronological camera sequence: {path}")
    return {
        "first_camera_timestamp_ms": values[0],
        "last_camera_timestamp_ms": values[-1],
        "camera_frame_count": len(values),
    }


def acquire(destination, manifest, offline):
    pins = selected_pins(destination, offline)
    references = {}
    members = {}
    chronological_metadata = {}
    metadata = {}
    loader = {}
    original_sources = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        work = []
        for pin in pins:
            source = pin["path"]
            matched = POSITION.fullmatch(source)
            position, name = matched.groups() if matched else (None, None)
            key = opaque_position(position) if position else source
            if name == "radar.npz":
                collection = members
                target = destination / "rf" / f"{key}.npz"
            elif name == f"camera/{TIMESTAMP_FILE}":
                collection = chronological_metadata
                target = destination / "chronology" / f"{key}.json"
            elif position:
                collection = references
                target = destination / "references" / f"{key}.json"
            else:
                collection = metadata
                target = destination / "source" / source
            url = f"{DATASET_URL}/resolve/{REVISION}/{quote(source, safe='/')}"
            result = pool.submit(
                retrieve, target, url, pin["size"], pin["oid"], offline, pin.get("lfs", {}).get("oid")
            )
            work.append((collection, key, position, source, url, result))
        for source, (size, blob) in LOADER.items():
            url = f"{RAW_LOADER_URL}/{source}"
            target = destination / "author_loader" / source
            work.append((loader, source, None, source, url, pool.submit(retrieve, target, url, size, blob, offline)))
        for collection, key, position, source, url, result in work:
            info = result.result()
            if collection is references:
                info["position_source"] = position
            elif collection is chronological_metadata:
                info.update(camera_clock(info["path"]))
                info["url"] = url
            if position:
                original_sources.setdefault(key, {})[Path(source).name] = {"path": source, "url": url}
            else:
                info["url"] = url
            collection[key] = info

    if len(members) != 40 or members.keys() != references.keys() or members.keys() != chronological_metadata.keys():
        raise ValueError("Radar, optical and timestamp placement ID sets differ from the 40 planned placements")
    if len({v["sha256"] for v in members.values()}) != 40 or not all(v["lfs_sha256"] for v in members.values()):
        raise ValueError("The 40 radar LFS payload pins are incomplete or duplicated")
    write_json(manifest, {
        "dataset": DATASET_URL,
        "revision": REVISION,
        "tree_api": TREE_URL,
        "selection_sha256": SELECTION_SHA256,
        "chronology_selection_sha256": CHRONOLOGY_SHA256,
        "chronology_scope": "Camera acquisition order only, without RF timestamps or frame alignment",
        "placements": len(references),
        "metadata": metadata,
        "members": dict(sorted(members.items())),
        "references": dict(sorted(references.items())),
        "chronological_metadata": dict(sorted(chronological_metadata.items())),
        "original_sources": dict(sorted(original_sources.items())),
        "author_loader": {
            "repository": f"https://github.com/{DATASET}",
            "revision": LOADER_REVISION,
            "members": loader,
        },
    })
    print(f"Verified radar, optical and camera timestamp files for {len(members)} placements", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--destination", type=Path, default=DESTINATION)
    cli.add_argument("--manifest", type=Path, default=MANIFEST)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    acquire(args.destination.resolve(), args.manifest.resolve(), args.offline)


if __name__ == "__main__":
    main()
