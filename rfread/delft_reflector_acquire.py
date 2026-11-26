"""Verify the Delft right-node calibration pair and inspect headers without decoding ADC."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = Path("D:/datasets/Delft_FMCW/round42")
MANIFEST = ROOT / "results/physical_cycles/42/acquisition.json"
DATA_REPO = "mwendelm/Dataset-Nov-2025"
DATA_COMMIT = "f88cec1c6e393c79232dd0e559b5af04b49cc601"
PARSER_REPO = "Dopplium/dopplium-parser"
PARSER_COMMIT = "00590b91979baafe29e9b02e4155a78fb57b61a0"
DATA = {
    "reflector": ("Calibration_2_2_rightNode.bin", 60_827_840, "e62f9d157e196636135aff123d904b60cee7e5fc"),
    "empty": ("Calibration_emptyRoom_rightNode.bin", 63_132_808, "08b951c2e2ec5d84f19c283801cef68790bc850d"),
}
PARSER = {
    "README.md": (4518, "6fa9623a7c406c35ae3bd194ff5cbc298176be0e"),
    "python_parser/__init__.py": (2965, "7bc1f456930d60b4a33f14fee1a126b409499ee0"),
    "python_parser/_verbose.py": (453, "2c1dfb1c7d2836b02e291f1e958955e468729915"),
    "python_parser/example_parse.py": (2279, "caccd87e8c1e462a0f3520de7248e66897b3fbd3"),
    "python_parser/parse_dopplium.py": (9724, "4e6f7e75a129dc9f13b465ff6cbabc0a131326e3"),
    "python_parser/parse_dopplium_blobs.py": (21130, "96bacd3e909aa8f148c6aced8de24d88078c0fc4"),
    "python_parser/parse_dopplium_detections.py": (17554, "575015f9ca61948d4e480c710b75336adb6b6b7b"),
    "python_parser/parse_dopplium_header.py": (7537, "6893f666e6fe0e1809de65ca6b6f7b79761eb08e"),
    "python_parser/parse_dopplium_radarcube.py": (28143, "0d8abac0afe7a11032fa4026deb4d3569fa0daf8"),
    "python_parser/parse_dopplium_raw.py": (34431, "a84499656334ab30a3240864c2315576dcc53914"),
    "python_parser/parse_dopplium_rdch.py": (18695, "7763e25f21aebf698414590a7aef20e2c4b394ca"),
    "python_parser/parse_dopplium_tracks.py": (28603, "81794c182725c0e8972083966cba59b549a20a64"),
}


def digests(path, expected_size):
    sha1 = hashlib.sha1(f"blob {expected_size}\0".encode("ascii"))
    sha256 = hashlib.sha256()
    bytes_read = 0
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            bytes_read += len(block)
            sha1.update(block)
            sha256.update(block)
    return bytes_read, sha1.hexdigest(), sha256.hexdigest()


def retrieve(repository, commit, name, path, size, git_blob, offline):
    url = f"https://raw.githubusercontent.com/{repository}/{commit}/{name}"
    if not path.is_file():
        if offline:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        with urlopen(url, timeout=45) as response, temporary.open("wb") as output:
            copied = 0
            while block := response.read(1024 * 1024):
                copied += len(block)
                if copied > size:
                    raise ValueError(f"Source exceeded pinned size: {name}")
                output.write(block)
        if digests(temporary, size)[:2] != (size, git_blob):
            raise ValueError(f"Downloaded size or pinned Git blob differs: {name}")
        temporary.replace(path)
    actual_size, actual_blob, sha256 = digests(path, size)
    if (actual_size, actual_blob) != (size, git_blob):
        raise ValueError(f"Local size or pinned Git blob differs: {path}")
    return {"path": path.as_posix(), "url": url, "bytes": size, "git_blob_sha1": git_blob, "sha256": sha256}


def read_headers(path, read_file, read_body, read_frame):
    file, endian = read_file(str(path))
    if (file.version, file.node_id, file.message_type, file.compression) != (3, "rightNode", 1, 0):
        raise ValueError(f"Unexpected recording type or node: {path}")

    with path.open("rb") as source:
        source.seek(file.file_header_size)
        config = read_body(source, endian)
        origin = file.file_header_size + file.body_header_size
        stride = file.frame_header_size + config.bytes_per_frame
        count, trailing = divmod(path.stat().st_size - origin, stride)
        if (
            source.tell() != origin
            or config.config_magic != "RCFG"
            or config.body_header_size != file.body_header_size
            or config.frame_header_size != file.frame_header_size
            or config.total_frame_size != stride
            or count < 2
        ):
            raise ValueError(f"Inconsistent header configuration or record length: {path}")

        def frame_at(index, payload_size):
            source.seek(origin + index * stride)
            header = read_frame(source, endian)
            if (header.frame_number, header.frame_header_size, header.frame_payload_size) != (
                index, file.frame_header_size, payload_size
            ):
                raise ValueError(f"Inconsistent frame header at {path}:{index}")
            return header

        frames = [frame_at(index, config.bytes_per_frame) for index in range(count)]
        partial_payload = max(0, trailing - file.frame_header_size)
        terminal = asdict(frame_at(count, partial_payload)) if trailing >= file.frame_header_size else None
        timestamps = [frame.frame_timestamp_utc_ticks for frame in frames]
        tick_differences = [end - start for start, end in zip(timestamps, timestamps[1:])]
        if (
            file.total_frames_written != count + int(terminal is not None)
            or file.total_payload_bytes != count * config.bytes_per_frame + partial_payload
            or min(tick_differences) <= 0
        ):
            raise ValueError(f"Inconsistent file payload accounting or frame order: {path}")

    configuration = asdict(config)
    configuration["channel_order"] = config.channel_order.tolist()
    configuration["_reserved3"] = config._reserved3.hex()
    return {
        "endian_prefix": endian,
        "file": asdict(file),
        "configuration": configuration,
        "framing": {
            "first_frame_offset": origin,
            "record_bytes": stride,
            "complete_frame_count": count,
            "first_complete_index": 0,
            "last_complete_index": count - 1,
            "first_complete_frame_header": asdict(frames[0]),
            "last_complete_frame_header": asdict(frames[-1]),
            "trailing_bytes": trailing,
            "terminal_partial_frame_header": terminal,
            "terminal_partial_payload_bytes": partial_payload,
            "terminal_missing_payload_bytes": config.bytes_per_frame - partial_payload if terminal else 0,
            "complete_frames_consecutive": True,
            "frame_timestamp_step_ticks": {
                "min": min(tick_differences), "median": median(tick_differences), "max": max(tick_differences),
            },
        },
    }


def acquire(destination, manifest, offline):
    parser_path = destination / "official_parser"
    parser_members = {
        name: retrieve(PARSER_REPO, PARSER_COMMIT, name, parser_path / name, *pin, offline)
        for name, pin in PARSER.items()
    }
    sys.path.insert(0, str(parser_path))
    from python_parser.parse_dopplium_header import parse_file_header
    from python_parser.parse_dopplium_raw import _read_body_header, _read_frame_header

    members = {}
    for label, (name, size, blob) in DATA.items():
        path = destination / name
        member = retrieve(DATA_REPO, DATA_COMMIT, f"data/{name}", path, size, blob, offline)
        member["header"] = read_headers(path, parse_file_header, _read_body_header, _read_frame_header)
        members[label] = member
    if members["reflector"]["header"]["configuration"] != members["empty"]["header"]["configuration"]:
        raise ValueError("Reflector and empty-room configurations differ")

    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest.with_suffix(manifest.suffix + ".part")
    temporary.write_text(json.dumps({
        "dataset": {
            "repository": f"https://github.com/{DATA_REPO}",
            "commit": DATA_COMMIT,
            "doi": "https://doi.org/10.4121/169cadca-e5dd-46e7-a9c5-91a4c9b1ff28",
            "calibration": f"https://github.com/{DATA_REPO}/blob/{DATA_COMMIT}/README.md#calibration",
            "author_example": f"https://github.com/{DATA_REPO}/blob/{DATA_COMMIT}/load_calibration.m",
        },
        "geometry": {
            "node": "rightNode",
            "reflector_grid_position": [2, 2],
            "laser_range_m": 4.1,
            "empty_reference": "same-node room without the calibration reflector",
        },
        "official_parser": {
            "repository": f"https://github.com/{PARSER_REPO}", "commit": PARSER_COMMIT,
            "path": parser_path.as_posix(), "members": parser_members,
        },
        "members": members,
    }, indent=2) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(manifest)
    print(f"Verified pinned source blobs and native headers for {len(members)} recordings")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    acquire(args.destination.resolve(), args.manifest.resolve(), args.offline)


if __name__ == "__main__":
    main()
