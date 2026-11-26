"""Acquire only the pinned ZF FRGen21 navigation reference and shared extrinsic."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import zlib

import numpy as np
import requests

from .operanet_acquire import BLOCK_BYTES, FigshareZip, write_member


ROOT = Path(__file__).resolve().parents[1]
DATA = Path("D:/datasets/ZF_FRGen21/round38")
MANIFEST = ROOT / "results/physical_cycles/38/reference_acquisition.json"
ARCHIVE_MANIFEST = MANIFEST.with_name("archive_acquisition.json")
RECORD = "https://zenodo.org/records/21318976"
API = "https://zenodo.org/api/records/21318976"
DOI = "10.5281/zenodo.21318976"
DOCS = "https://github.com/kyleretan/zf-frgen21-automotive-radar-dataset"
ARCHIVES = {
    "zf_01": (156_420_054, "4d672e0c3ac0eeb1dd1107a58e388e45", 5_208),
    "zf_02": (201_242_323, "9431014a401012d45d6431c89ccd5187", 10_917),
    "zf_03": (206_455_263, "f95473372db12b16e7e9620186c480f3", 7_551),
    "zf_04": (354_869_376, "22038b727591bbfc12fba7f7daaf25d3", 14_974),
    "zf_05": (426_781_986, "1709fb57531c08af1bb1ddbf7d27a7d4", 17_720),
    "zf_06": (493_757_035, "9be15aa6eb5261a7967170a2ad977a39", 21_646),
}
RF_ARCHIVES = ("zf_03", "zf_06")
# Expanded size, compressed size, local ZIP header offset, CRC32, SHA-256.
REFERENCES = {
    "zf_01": (1_252_921, 523_980, 155_343_948, 0x1F9A84D7,
              "35c6c6756dc9d164826b4fcd71657f8b8f5a210ac104cfb3598dde89654625ea"),
    "zf_02": (2_634_876, 1_054_100, 199_030_943, 0xB3074707,
              "9418db01c9d6264108544bd0c11e59af686672e58ab21d19cc7fa72fda85dc18"),
    "zf_03": (1_829_596, 778_725, 204_876_054, 0xF8425D37,
              "a38c4768a3c150eb76cd7f9fced7cc1beeb379fd26108c618f6a1a579a14fd0c"),
    "zf_04": (3_633_074, 1_458_702, 351_823_352, 0x20AF3550,
              "db689f031a9dcc21fb89d264fe31de506463839ec777f03b31d12bceea342bd4"),
    "zf_05": (4_299_751, 1_765_519, 423_138_069, 0x982E9550,
              "351a815a298e98fcfd6eff868b5afcb50f986afef490b62c0e08c8d64c5f0f6e"),
    "zf_06": (5_277_608, 2_114_975, 489_347_506, 0x8DC9F09A,
              "55fa500c78e551c0c660a8e275381556a6b497ccc5b8f8543212483ee62d392a"),
}
EXTRINSIC = (
    192, "ea3d01132eeaba4122e658c07e09bafc",
    "45f9c19569a0adb9f06616a8e8054a54b4fc042925a2a64d07055fdae38da082",
)
TRANSFORM_COLUMNS = tuple(f"T{row}{col}" for row in range(3) for col in range(4))
REFERENCE_COLUMNS = ("t", *TRANSFORM_COLUMNS, "vx", "vy", "vz", "wx", "wy", "wz")


def file_url(name):
    return f"{API}/files/{name}/content"


def verify_release():
    response = requests.get(API, timeout=(12, 30))
    response.raise_for_status()
    release = response.json()
    if release["id"] != 21318976 or release["doi"] != DOI:
        raise ValueError("Unexpected Zenodo record identity.")
    files = {entry["key"]: entry for entry in release["files"]}
    expected = {f"{seq}.zip": entry[:2] for seq, entry in ARCHIVES.items()}
    expected["extrinsics.csv"] = EXTRINSIC[:2]
    for name, (size, md5) in expected.items():
        entry = files[name]
        if (entry["size"], entry["checksum"], entry["links"]["self"]) != (size, f"md5:{md5}", file_url(name)):
            raise ValueError(f"Zenodo release metadata differs for {name}.")


def read_csv(path, columns):
    with path.open(encoding="utf-8") as stream:
        if tuple(stream.readline().rstrip("\r\n").split(",")) != columns:
            raise ValueError(f"Unexpected CSV columns in {path}.")
        data = np.loadtxt(stream, delimiter=",", ndmin=2)
    if data.shape[1] != len(columns) or not len(data) or not np.isfinite(data).all():
        raise ValueError(f"Unexpected CSV shape or values in {path}.")
    return data


def acquire_reference(sequence, destination, offline):
    archive_name = f"{sequence}.zip"
    archive_bytes, archive_md5, entry_count = ARCHIVES[sequence]
    source = {
        "name": archive_name, "download_url": file_url(archive_name), "size": archive_bytes,
        "zenodo_md5": archive_md5, "zip_entry_count": entry_count,
    }
    size, compressed, offset, crc, sha = REFERENCES[sequence]
    name = f"{sequence}/ground_truth.csv"
    path = destination / name
    if not path.is_file():
        if offline:
            raise FileNotFoundError(path)
        with FigshareZip(source) as remote, ZipFile(remote) as archive:
            entry = archive.getinfo(name)
            if (entry.file_size, entry.compress_size, entry.header_offset, entry.CRC) != (size, compressed, offset, crc):
                raise ValueError(f"ZIP directory differs for {name}.")
            if len(archive.infolist()) != entry_count:
                raise ValueError(f"ZIP directory entry count differs for {archive_name}.")
            if write_member(remote, entry, path) != sha:
                raise ValueError(f"SHA-256 mismatch for {name}.")
    payload = path.read_bytes()
    if (len(payload), zlib.crc32(payload), hashlib.sha256(payload).hexdigest()) != (size, crc, sha):
        raise ValueError(f"Local reference member differs for {name}.")
    times = read_csv(path, REFERENCE_COLUMNS)[:, 0]
    steps = np.diff(times)
    if len(times) != entry_count - 3 or times[0] != 0.0 or not np.all(steps > 0):
        raise ValueError(f"Reference frame count or timestamps differ for {name}.")
    print(f"Verified {sequence}: {len(times)} reference rows.", flush=True)
    return {
        "archive": source,
        "ground_truth": {
            "member": name, "path": path.as_posix(), "bytes": size, "compressed_bytes": compressed,
            "zip_local_header_offset": offset, "crc32": f"{crc:08x}", "sha256": sha, "rows": len(times),
            "first_t_s": float(times[0]), "last_t_s": float(times[-1]),
            "step_s_min_median_max": [round(float(value), 9) for value in (steps.min(), np.median(steps), steps.max())],
        },
    }


def acquire_extrinsic(destination, offline):
    name = "extrinsics.csv"
    path = destination / name
    size, md5, sha = EXTRINSIC
    missing = not path.is_file()
    if missing:
        if offline:
            raise FileNotFoundError(path)
        response = requests.get(file_url(name), timeout=(12, 30))
        response.raise_for_status()
        payload = response.content
    else:
        payload = path.read_bytes()
    if (len(payload), hashlib.md5(payload).hexdigest(), hashlib.sha256(payload).hexdigest()) != (size, md5, sha):
        raise ValueError(f"Shared extrinsic file differs: {path}.")
    if missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".csv.part")
        temporary.write_bytes(payload)
        temporary.replace(path)
    matrix = read_csv(path, TRANSFORM_COLUMNS).reshape(3, 4)
    return {
        "path": path.as_posix(), "download_url": file_url(name), "bytes": size,
        "zenodo_md5": md5, "sha256": sha, "crc32": f"{zlib.crc32(payload):08x}",
        "columns": list(TRANSFORM_COLUMNS), "sensor_to_vehicle_3x4": matrix.tolist(),
    }


def archive_digests(blocks, expected_size, expected_md5, name, target=None):
    written, md5, sha = 0, hashlib.md5(), hashlib.sha256()
    for block in blocks:
        written += len(block)
        if written > expected_size:
            raise ValueError(f"Received excess bytes for {name}.")
        if target is not None:
            target.write(block)
        md5.update(block)
        sha.update(block)
    if (written, md5.hexdigest()) != (expected_size, expected_md5):
        raise ValueError(f"Full archive size or Zenodo MD5 mismatch for {name}.")
    return sha.hexdigest()


def acquire_archive(sequence, destination, offline):
    name = f"{sequence}.zip"
    url = file_url(name)
    size, md5, entry_count = ARCHIVES[sequence]
    path = destination / name
    if path.is_file():
        with path.open("rb") as stream:
            sha = archive_digests(iter(lambda: stream.read(BLOCK_BYTES), b""), size, md5, name)
    elif offline:
        raise FileNotFoundError(path)
    else:
        print(f"Retrieving {name} ({size:,} bytes).", flush=True)
        destination.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".zip.part")
        try:
            with requests.get(url, headers={"Accept-Encoding": "identity"}, stream=True, timeout=(12, 60)) as response:
                response.raise_for_status()
                if response.status_code != 200 or response.headers.get("Content-Range"):
                    raise ValueError(f"Expected a complete archive for {name}.")
                with temporary.open("wb") as target:
                    sha = archive_digests(response.iter_content(BLOCK_BYTES), size, md5, name, target)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    pattern = f"{sequence}/radar/frame_%06d.pcd"
    with ZipFile(path) as archive:
        directory = archive.infolist()
        frame_names = sorted(entry.filename for entry in directory if entry.filename.endswith(".pcd"))
        if len(directory) != entry_count or frame_names != [pattern % row for row in range(entry_count - 3)]:
            raise ValueError(f"Unexpected PCD member index for {name}.")
        ref = archive.getinfo(f"{sequence}/ground_truth.csv")
        if (ref.file_size, ref.compress_size, ref.header_offset, ref.CRC) != REFERENCES[sequence][:4]:
            raise ValueError(f"Archive reference metadata disagrees for {name}.")
    print(f"Verified {name}: {len(frame_names)} indexed PCD files.", flush=True)
    return {
        "archive": name, "path": path.as_posix(), "download_url": url, "bytes": size, "zenodo_md5": md5,
        "sha256": sha, "zip_entry_count": entry_count, "radar_frame_count": len(frame_names),
        "radar_member_pattern": pattern, "first_radar_member": frame_names[0], "last_radar_member": frame_names[-1],
    }


def write_manifest(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.part")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def acquire_archives(sequences, destination, manifest, offline):
    with ThreadPoolExecutor(max_workers=len(sequences)) as workers:
        jobs = {sequence: workers.submit(acquire_archive, sequence, destination, offline) for sequence in sequences}
        archives = {sequence: jobs[sequence].result() for sequence in sorted(jobs)}
    write_manifest(manifest, {
        "record": RECORD, "api": API, "doi": DOI,
        "scope": "Full binary checksums and ZIP directory verification. No PCD members opened.",
        "archives": archives,
    })


def acquire(destination, manifest, offline):
    if not offline:
        verify_release()
    extrinsic = acquire_extrinsic(destination, offline)
    with ThreadPoolExecutor(max_workers=4) as workers:
        jobs = {sequence: workers.submit(acquire_reference, sequence, destination, offline) for sequence in ARCHIVES}
        sequences = {sequence: job.result() for sequence, job in jobs.items()}
    payload = {
        "record": RECORD, "api": API, "doi": DOI, "documentation": DOCS,
        "scope": "Standalone extrinsic and six ground-truth CSVs. ZIP checksums come from Zenodo metadata. "
                 "Only the selected members were extracted and verified.",
        "reference_schema": {
            "columns": list(REFERENCE_COLUMNS),
            "row_alignment": "Row i matches frame_%06i.pcd; t is the corresponding radar frame time relative to frame 0.",
            "time_unit": "s", "linear_velocity_units": "m/s", "angular_velocity_units": "rad/s",
            "body_frame_origin": "Center of rear axle, OxTS navigation solution.",
            "pose_direction": "vehicle to world", "extrinsic_direction": "radar to vehicle",
        },
        "extrinsics": extrinsic, "sequences": sequences,
    }
    write_manifest(manifest, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DATA)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--archives", nargs="+", choices=RF_ARCHIVES, help="Also acquire these complete ZIP files.")
    parser.add_argument("--archive-manifest", type=Path, default=ARCHIVE_MANIFEST)
    parser.add_argument("--offline", action="store_true", help="Verify only the pinned local copies.")
    args = parser.parse_args()
    if args.archives and len(set(args.archives)) != len(args.archives):
        parser.error("Archive sequence IDs must be distinct.")
    destination = args.destination.resolve()
    acquire(destination, args.manifest.resolve(), args.offline)
    if args.archives:
        acquire_archives(args.archives, destination, args.archive_manifest.resolve(), args.offline)


if __name__ == "__main__":
    main()
