"""Acquire the official Ulm CFAR 10/12 radar targets and RTK trajectory members."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from .operanet_acquire import FigshareZip, write_member


ROOT = Path(__file__).resolve().parents[1]
SOURCE = {
    "record": "https://doi.org/10.21227/wwt7-w739",
    "download_url": "https://mwt-www.e-technik.uni-ulm.de/public/researchdata/Schlichenmaier2022/cfar_10_12_pe.zip",
    "size": 538865766,
}
MEMBER_IDS = tuple(range(1, 19))
DESTINATION = Path("D:/datasets/Ulm/round35")
MANIFEST = ROOT / "results/physical_cycles/35/acquisition.json"


def acquire_member(member, destination):
    path = destination / member.filename
    with FigshareZip(SOURCE) as remote:
        checksum = write_member(remote, member, path)
    print(f"Verified {path.name}", flush=True)
    return {
        "member": member.filename,
        "path": path.as_posix(),
        "size": member.file_size,
        "compressed_size": member.compress_size,
        "crc32": f"{member.CRC:08x}",
        "sha256": checksum,
    }


def acquire(destination, manifest, members=MEMBER_IDS):
    with FigshareZip(SOURCE) as remote, ZipFile(remote) as archive:
        files = {i: archive.getinfo(f"20200624_Car2_Kreise_{i}.mat") for i in members}
    with ThreadPoolExecutor(max_workers=4) as workers:
        pending = {key: workers.submit(acquire_member, member, destination)
                   for key, member in files.items()}
        verified = {key: future.result() for key, future in pending.items()}
    payload = {"source": SOURCE, "variant": "cfar_10_12_pe", "member_ids": members, "members": verified}
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest.with_suffix(".json.part")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--members", nargs="+", type=int, default=MEMBER_IDS,
                        help="Archive member IDs, default 1 to 18")
    args = parser.parse_args()
    if any(member not in MEMBER_IDS for member in args.members) or len(set(args.members)) != len(args.members):
        parser.error("member IDs must be distinct integers between 1 and 18")
    acquire(args.destination.resolve(), args.manifest.resolve(), args.members)


if __name__ == "__main__":
    main()
