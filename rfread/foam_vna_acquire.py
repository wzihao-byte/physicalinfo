"""Acquire and inventory the fixed R48 foam VNA exports without reading RF ordinates."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from decimal import Decimal, InvalidOperation
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import requests


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "output" / "foam_vna_cache"
MANIFEST = ROOT / "results" / "physical_cycles" / "48" / "acquisition.json"
RECORD = "https://zenodo.org/records/15212022"
DOI = "10.5281/zenodo.15212022"
VERSION = "v1"
ARCHIVES = {
    "EPE3": (1_240_951, "60e1c894711ad9a20a63b32fcc692b78", "Gray EPE 3lb"),
    "EPS1": (1_242_185, "2f737d3a3af24c572b33f178322e6de9", "white EPS 1lb"),
    "EPS3": (1_251_727, "f3454443e6cf5154fee0b4cf4d2411e0", "white EPS 3lb"),
}
MEMBER_NAME = re.compile(
    r"(?P<window>t[23])(?P<bare>wo)?\s*(?P<sample>Gray EPE 3lb|white EPS [13]lb) "
    r"(?P<plane>MRPback|MRPbk|MRPfr)"
    r"(?: (?P<setup>[0-9]+p[0-9]+|[0-9]{8}))? (?P<run>[0-9]+)\.s1p"
)
CALIBRATION_HEADER = b"!Correction: S11(Full 1 Port(1))"
OPTIONS = ["#", "s", "s", "ri", "r", "50"]


def atomic_write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        file.write(data)
        temporary_path = Path(file.name)
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def acquire_archive(material, offline):
    expected_bytes, expected_md5, _ = ARCHIVES[material]
    local = CACHE / f"{material}.zip"
    url = f"{RECORD}/files/{local.name}?download=1"
    if local.is_file():
        content = local.read_bytes()
    elif offline:
        raise FileNotFoundError(local)
    else:
        with requests.get(url, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            content = response.raw.read(expected_bytes + 1)

    if len(content) != expected_bytes or hashlib.md5(content).hexdigest() != expected_md5:
        raise ValueError(f"Zenodo archive {material} differs from the pinned version")
    if not local.is_file():
        atomic_write(local, content)
    receipt = {
        "path": local.relative_to(ROOT).as_posix(),
        "url": url,
        "bytes": expected_bytes,
        "archive_md5": expected_md5,
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    return receipt, content


def member_role(material, member):
    path = PurePosixPath(member)
    if path.parts != (material, path.name):
        raise ValueError(f"Unexpected member path in {material}: {member}")
    name = path.name
    if name.startswith("twowhite ") and material == "EPS3" and " MRPbk " in name:
        name = "t2wo " + name[len("two") :]
    match = MEMBER_NAME.fullmatch(name)
    if match is None or match["sample"] != ARCHIVES[material][2]:
        raise ValueError(f"Cannot assign an acquisition role to {member}")

    plane = "front" if match["plane"] == "MRPfr" else "back"
    window = match["window"]
    run_id = int(match["run"])
    setup = match["setup"]
    if (
        (plane == "back" and window != "t2")
        or (plane == "front" and (setup is None or "p" not in setup))
    ):
        raise ValueError(f"Inconsistent VNA window and reference plane: {member}")

    condition = "bare" if match["bare"] else "foam"
    return (plane, window, run_id), setup, condition


def read_axis(lines, member):
    # The first token alone is the time coordinate. Ignore both following RF ordinates.
    coordinates = []
    for line in lines:
        if not line.strip() or line.lstrip().startswith(b"!"):
            continue
        try:
            coordinate = Decimal(line.split(None, 1)[0].decode("ascii"))
        except (InvalidOperation, UnicodeDecodeError) as error:
            raise ValueError(f"Invalid time-axis coordinate in {member}") from error
        if not coordinate.is_finite():
            raise ValueError(f"Non-finite time-axis coordinate in {member}")
        coordinates.append(coordinate)
    if len(coordinates) < 2:
        raise ValueError(f"VNA export has no sampled time axis: {member}")
    steps = [after - before for before, after in zip(coordinates, coordinates[1:])]
    if min(steps) <= 0:
        raise ValueError(f"VNA time axis is not strictly increasing: {member}")
    return {
        "unit": "s",
        "samples": len(coordinates),
        "first_seconds": str(coordinates[0]),
        "last_seconds": str(coordinates[-1]),
        "span_seconds": str(coordinates[-1] - coordinates[0]),
        "min_step_seconds": str(min(steps)),
        "max_step_seconds": str(max(steps)),
        "coordinate_sha256": hashlib.sha256(
            ("\n".join(map(str, coordinates)) + "\n").encode("ascii")
        ).hexdigest(),
    }


def inspect_export(member, info, content):
    lines = iter(BytesIO(content))
    comments = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(b"!"):
            comments.append(stripped)
        elif stripped.startswith(b"#"):
            if stripped.decode("ascii").lower().split() != OPTIONS:
                raise ValueError(f"Unexpected VNA data option line in {member}")
            break
        elif stripped:
            raise ValueError(f"Found data before VNA option line in {member}")
    else:
        raise ValueError(f"Missing VNA option line in {member}")

    dates = [line.removeprefix(b"!Date: ") for line in comments if line.startswith(b"!Date: ")]
    if len(dates) != 1 or CALIBRATION_HEADER not in comments:
        raise ValueError(f"Missing acquisition time or full one-port calibration: {member}")
    acquired = datetime.strptime(dates[0].decode("ascii"), "%A, %B %d, %Y %H:%M:%S")
    return {
        "member": member,
        "bytes": info.file_size,
        "sha256": hashlib.sha256(content).hexdigest(),
        "instrument_time": acquired.isoformat(),
        "time_axis": read_axis(lines, member),
    }


def inventory(material, content):
    pairs = {}
    with ZipFile(BytesIO(content)) as archive:
        for info in archive.infolist():
            member = info.filename
            if info.is_dir():
                continue
            if member in {f"{material}/.DS_Store", f"{material}/._.DS_Store"}:
                continue
            key, setup, condition = member_role(material, member)
            pair = pairs.setdefault(key, {"setup": setup})
            if pair["setup"] != setup or condition in pair:
                raise ValueError(f"Ambiguous or repeated trial member: {member}")
            pair[condition] = inspect_export(member, info, archive.read(info))

    expected_keys = set()
    for plane, window in (("back", "t2"), ("front", "t2"), ("front", "t3")):
        runs = (21, 23, 24, 25, 26) if material == "EPE3" and plane == "front" else range(1, 6)
        expected_keys.update((plane, window, run) for run in runs)
    if set(pairs) != expected_keys or any(set(pair) != {"setup", "foam", "bare"} for pair in pairs.values()):
        raise ValueError(f"Expected five foam/bare pairs per plane and window in {material}")

    results = []
    for (plane, window, run), pair in sorted(pairs.items()):
        setup = pair["setup"]
        if plane == "front" and setup != pairs[(plane, "t2", run)]["setup"]:
            raise ValueError(f"Front t2/t3 acquisition labels disagree for {material} run {run}")
        results.append({
            "material": material,
            "plane": plane,
            "window": window,
            "run_id": run,
            "position_token": setup if setup is not None and "p" in setup else None,
            "filename_date_token": setup if setup is not None and "p" not in setup else None,
            "foam": pair["foam"],
            "bare": pair["bare"],
        })
    return results


def acquire(offline=False):
    with ThreadPoolExecutor(max_workers=len(ARCHIVES)) as pool:
        jobs = {name: pool.submit(acquire_archive, name, offline) for name in ARCHIVES}
        downloads = {name: job.result() for name, job in jobs.items()}

    archives = {}
    pairs = []
    for name, (receipt, content) in downloads.items():
        items = inventory(name, content)
        archives[name] = receipt | {"s1p_members": 2 * len(items), "paired_windows": len(items)}
        pairs.extend(items)
    result = {
        "doi": DOI,
        "record": RECORD,
        "version": VERSION,
        "format": {
            "option_line": "# s S RI R 50",
            "independent_axis": "time, seconds",
            "rf_values": "real and imaginary S11 components",
            "calibration": "S11 (Full 1 Port)",
            "instrument_time_zone": None,
            "inventory_evaluation": "Uncompressed data hashes and time-coordinate metadata only",
        },
        "archives": archives,
        "pairs": pairs,
    }
    receipt_bytes = (json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n").encode("utf-8")
    if offline:
        if MANIFEST.read_bytes() != receipt_bytes:
            raise ValueError("Offline VNA inventory differs from the saved receipt")
    else:
        atomic_write(MANIFEST, receipt_bytes)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Reverify all cached files without network calls.")
    args = parser.parse_args()
    result = acquire(offline=args.offline)
    print(f"{len(result['pairs'])} paired windows indexed in {MANIFEST}")


if __name__ == "__main__":
    main()

