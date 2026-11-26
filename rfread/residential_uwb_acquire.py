"""Retrieve the two published target-CIR slices designated for Round 29."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .operanet_acquire import BLOCK_BYTES, FigshareZip


ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = "https://ndownloader.figshare.com/files/37457527"
SOURCE_BYTES = 2_479_720_895
HEADER_BYTES = 4096
SLICES = {
    "early": (180_902_120, 263_990_811),
    "late": (1_329_670_679, 1_384_985_015),
}


def source_reader():
    return FigshareZip({"download_url": SOURCE_URL, "size": SOURCE_BYTES})


def read_header():
    with source_reader() as remote:
        prefix = remote.read(HEADER_BYTES)
    header, terminator, _ = prefix.partition(b"\n")
    if not terminator or not header.startswith(b"Timestamp,CIR1,CIR2,"):
        raise ValueError("The official source did not return its expected CSV header")
    return header + terminator


def write_slice(path, header, start, last):
    """Copy verified bytes, retaining only CSV records within both boundaries."""
    digest = hashlib.sha256(header)
    source_digest = hashlib.sha256()
    remaining = b""
    total_bytes = row_count = 0
    first_row = last_row = b""
    discard_start = True
    with TemporaryDirectory(dir=path.parent, prefix=f"{path.stem}-") as scratch:
        temporary = Path(scratch) / path.name
        with (source_reader() as remote,
              remote.range(start, last + 1) as response,
              temporary.open("wb") as out):
            content_range = response.headers["Content-Range"]
            out.write(header)
            for block in response.iter_content(BLOCK_BYTES):
                total_bytes += len(block)
                source_digest.update(block)
                # At a nonzero offset the beginning of the first record is unknown.
                if discard_start:
                    _, separator, block = block.partition(b"\n")
                    if not separator:
                        continue
                    discard_start = False
                complete, separator, remaining = (remaining + block).rpartition(b"\n")
                if not separator:
                    continue
                if not first_row:
                    first_row = complete.split(b"\n", 1)[0]
                last_row = complete.rsplit(b"\n", 1)[-1]
                row_count += complete.count(b"\n") + 1
                data = complete + separator
                out.write(data)
                digest.update(data)
        if total_bytes != last - start + 1 or not row_count:
            raise OSError(f"Expected a complete response with CSV rows for {start}-{last}")
        temporary.replace(path)
    return {
        "path": path.as_posix(),
        "requested_bytes": [start, last],
        "content_range": content_range,
        "source_range_sha256": source_digest.hexdigest(),
        "sha256": digest.hexdigest(),
        "complete_rows": row_count,
        "first_timestamp": first_row.split(b",", 1)[0].decode("ascii"),
        "last_timestamp": last_row.split(b",", 1)[0].decode("ascii"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path("D:/datasets/residential_uwb/round29"))
    parser.add_argument("--manifest", type=Path, default=ROOT / "results/physical_cycles/29/acquisition.json")
    args = parser.parse_args()
    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    header = read_header()
    with ThreadPoolExecutor(max_workers=len(SLICES)) as pool:
        jobs = {name: pool.submit(write_slice, destination / f"{name}.csv", header, *bounds)
                for name, bounds in SLICES.items()}
        slices = {name: job.result() for name, job in jobs.items()}
    payload = {"source_url": SOURCE_URL, "source_bytes": SOURCE_BYTES,
               "header_requested_bytes": [0, HEADER_BYTES - 1],
               "header_sha256": hashlib.sha256(header).hexdigest(), "slices": slices}
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.manifest.parent) as scratch:
        temporary = Path(scratch) / args.manifest.name
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.manifest)
    for name, entry in slices.items():
        print(f"{name}: {entry['complete_rows']:,} rows "
              f"({entry['first_timestamp']}–{entry['last_timestamp']})", flush=True)


if __name__ == "__main__":
    main()
