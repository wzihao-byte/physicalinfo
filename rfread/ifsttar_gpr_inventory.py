"""Pin the public IFSTTAR archive and inventory the selected MALÅ headers only."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import requests


URL = "https://zenodo.org/records/1211173/files/remotesensing-278532-supplementary.zip?download=1"
ARCHIVE_MD5 = "5992698cdbb99464cd58b81b4715bb56"
ARCHIVE_BYTES = 200_679_334
CACHE = Path("output/ifsttar_gpr_cache/remotesensing-278532-supplementary.zip")
OUTPUT = Path("results/physical_cycles/50/acquisition.json")
PROFILE_SUFFIXES = {
    "limestone": ("LIMESTONE", "_Limestone_2_rev", 2),
    "gneiss14": ("GNEISS14-20", "_gneiss14-20_2_rev", 2),
    "gneiss0": ("GNEISS0-20", "_gneiss0-20_1_rev", 1),
}
BASELINES_M = {500: .18, 800: .14}


def verify(path):
    md5, sha = hashlib.md5(), hashlib.sha256()
    if path.stat().st_size != ARCHIVE_BYTES:
        raise ValueError("Unexpected size of the IFSTTAR archive")
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            md5.update(block)
            sha.update(block)
    if md5.hexdigest() != ARCHIVE_MD5:
        raise ValueError("IFSTTAR archive checksum differs from the official version")
    return sha.hexdigest()


def acquire(path, offline):
    if path.is_file():
        return verify(path)
    if offline:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stage:
        temporary = Path(stage.name)
        try:
            with requests.get(URL, stream=True, timeout=(15, 90),
                              headers={"Accept-Encoding": "identity"}) as response:
                response.raise_for_status()
                if response.status_code != 200 or response.headers.get("Content-Encoding", "identity") != "identity":
                    raise ValueError("Expected the complete unencoded Zenodo file")
                count = 0
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    count += len(chunk)
                    if count > ARCHIVE_BYTES:
                        raise ValueError("Zenodo transferred more than the pinned archive size")
                    stage.write(chunk)
            stage.close()
            digest = verify(temporary)
            temporary.replace(path)
            return digest
        finally:
            stage.close()
            temporary.unlink(missing_ok=True)


def inventory(path):
    profiles = []
    with ZipFile(path) as archive:
        for host, (folder, suffix, line) in PROFILE_SUFFIXES.items():
            for frequency, baseline in BASELINES_M.items():
                stem = f"Database_2018/{folder}/{frequency}MHz{suffix}"
                raw_member = archive.getinfo(f"{stem}.rd3")
                header_name = f"{stem}.rad"
                header = archive.read(header_name)
                fields = {key.strip(): value.strip() for key, value in (
                    row.split(":", 1) for row in header.decode("latin-1").splitlines() if ":" in row
                )}
                samples = int(fields["SAMPLES"])
                n_traces, residue = divmod(raw_member.file_size, 2 * samples)
                if samples <= 0 or n_traces <= 0 or residue:
                    raise ValueError(f"Unexpected raw extent for {raw_member.filename}")
                profiles.append({
                    "host": host, "frequency_mhz": frequency, "line": line, "reversed": True,
                    "bistatic_baseline_m_from_article": baseline,
                    "header_member": header_name, "header_sha256": hashlib.sha256(header).hexdigest(), "fields": fields,
                    "raw_member": raw_member.filename, "raw_member_crc32": f"{raw_member.CRC:08x}",
                    "raw_member_bytes": raw_member.file_size, "traces_from_raw_extent": n_traces,
                })
    return profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    sha = acquire(CACHE, args.offline)
    result = {"doi": "10.5281/zenodo.1211173", "url": URL, "archive_bytes": ARCHIVE_BYTES,
              "archive_md5": ARCHIVE_MD5, "archive_sha256": sha, "archive_path": CACHE.as_posix(),
              "waveforms_opened": False, "profiles": inventory(CACHE)}
    receipt = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.offline and OUTPUT.exists() and OUTPUT.read_text(encoding="utf-8") != receipt:
        raise ValueError("Rebuilt IFSTTAR metadata does not match the recorded file")
    OUTPUT.write_text(receipt, encoding="utf-8")
    print(f"Verified {len(result['profiles'])} MALÅ profile headers in {OUTPUT}")


if __name__ == "__main__":
    main()
