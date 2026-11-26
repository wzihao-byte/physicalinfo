"""Download selected RadarScenes sequences by verified ZIP64 ranges."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from .operanet_acquire import FigshareZip, write_member


ROOT = Path(__file__).resolve().parents[1]
SOURCE = {
    "record": "https://zenodo.org/records/4559821",
    "download_url": "https://zenodo.org/records/4559821/files/RadarScenes.zip",
    "size": 11128859838,
    "md5": "db4874b43e45faa0d635bafc58d56579",
}
MEMBER_ROOT = "RadarScenes/data/"
SEQUENCE_IDS = (4, 17, 31, 49, 54, 81, 90, 96, 103, 116, 121, 158)


def acquire_member(member, destination):
    relative = member.filename.removeprefix(MEMBER_ROOT)
    path = destination / relative
    with FigshareZip(SOURCE) as remote:
        checksum = write_member(remote, member, path)
    print(f"Verified {relative}", flush=True)
    return {
        "member": member.filename,
        "path": path.as_posix(),
        "size": member.file_size,
        "compressed_size": member.compress_size,
        "crc32": f"{member.CRC:08x}",
        "sha256": checksum,
    }


def acquire(destination, manifest, sequence_ids=SEQUENCE_IDS):
    files = {"sensors": "sensors.json", "sequences": "sequences.json"}
    files.update({str(sequence): f"sequence_{sequence}/radar_data.h5" for sequence in sequence_ids})
    with FigshareZip(SOURCE) as remote, ZipFile(remote) as archive:
        members = {label: archive.getinfo(MEMBER_ROOT + relative) for label, relative in files.items()}
    with ThreadPoolExecutor(max_workers=4) as workers:
        pending = {label: workers.submit(acquire_member, member, destination)
                   for label, member in members.items()}
        verified = {label: future.result() for label, future in pending.items()}
    payload = {"source": SOURCE, "sequence_ids": sequence_ids, "members": verified}
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path("D:/datasets/RadarScenes/round32"))
    parser.add_argument("--manifest", type=Path, default=ROOT / "results/physical_cycles/32/acquisition.json")
    parser.add_argument("--sequences", nargs="+", type=int, default=SEQUENCE_IDS,
                        help="Sequence IDs to request (default: the fixed Round 32 subset)")
    args = parser.parse_args()
    if any(sequence < 1 or sequence > 158 for sequence in args.sequences):
        parser.error("RadarScenes sequence IDs must be in [1, 158]")
    if len(set(args.sequences)) != len(args.sequences):
        parser.error("Sequence IDs must be distinct")
    acquire(args.destination.resolve(), args.manifest.resolve(), args.sequences)


if __name__ == "__main__":
    main()
