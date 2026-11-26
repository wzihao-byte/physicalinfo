"""Lock archive identities, sequence metadata, and common frequencies before scoring RF amplitudes."""

from collections import Counter, defaultdict
import csv
import hashlib
from io import TextIOWrapper
import json
import math
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile


OUT = Path("results/physical_cycles/55")
NOMINAL_LEVELS = (10, 20, 30, 40, 50, 60, 70)
TEST_LEVELS = NOMINAL_LEVELS[1:-1]
SAMPLE_NAME = re.compile(r"x(?P<level>\d{2})_v(?P<vial>\d+)_(?P<day>\d{8})(?:_\d+)?\.csv", re.IGNORECASE)
SWEEP_COLUMNS = ("Freq (Hz)", "Real Part", "Imaginary Part")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verified_path(entry):
    path = Path(entry["path"])
    if path.stat().st_size != entry["bytes"] or sha(path) != entry["sha256"]:
        raise ValueError(f"Original source or custody artifact changed: {path}")
    return path


def read_axis(archive, member):
    """Read the published frequency field of each row, without decoding the magnitude field."""
    raw = []
    with archive.open(member) as binary, TextIOWrapper(binary, encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        if tuple(next(rows)) != SWEEP_COLUMNS:
            raise ValueError(f"Unrecognized released frequency fields in {member}")
        raw.extend(float(row[0]) for row in rows if row)
    if len(raw) < 10 or not all(math.isfinite(x) for x in raw) or any(b <= a for a, b in zip(raw, raw[1:])):
        raise ValueError(f"Unsupported frequency axis for {member}")
    if not (1.e9 <= raw[0] < raw[-1] <= 5.e9):
        raise ValueError(f"Frequency range outside the documented CSRR sweep at {member}")
    return tuple(raw)


def candidate_records(catalog):
    records, excluded, baselines = [], [], defaultdict(list)
    for member, metadata in catalog.items():
        role, session = metadata["role"], metadata["session"]
        if role == "baseline":
            baselines[session].append(member)
        if role != "sample":
            continue
        path = PurePosixPath(member)
        folder = re.fullmatch(r"x(\d{2})", path.parent.name)
        match = SAMPLE_NAME.fullmatch(path.name)
        if folder is None or match is None:
            excluded.append({"member": member, "reason": "unrecognized released vial naming"})
            continue
        day, level = session.split("_")[0], int(folder[1])
        if level not in NOMINAL_LEVELS or int(match["level"]) != level:
            excluded.append({"member": member, "reason": "outside the locked range or filename concentration disagrees",
                             "folder_level": level, "file_level": int(match["level"]), "file_day": match["day"]})
            continue
        records.append({"member": member, "session": session, "day": day, "filename_day": match["day"],
                        "level": level, "vial": int(match["vial"])})
    vial_labels = defaultdict(set)
    checksum_days = defaultdict(set)

    def content_key(row):
        meta = catalog[row["member"]]
        return meta["bytes"], meta["crc32"]

    for row in records:
        vial_labels[row["vial"]].add(row["level"])
        checksum_days[content_key(row)].add(row["day"])
    clear = []
    for row in records:
        if len(vial_labels[row["vial"]]) > 1:
            excluded.append({"member": row["member"], "reason": "vial number conflicts across in-range nominal concentrations"})
        elif len(checksum_days[content_key(row)]) > 1:
            excluded.append({"member": row["member"], "reason": "CRC and size coincide across different release days"})
        else:
            clear.append(row)
    return clear, excluded, baselines


def order_coverage(records, order_lists):
    counts = Counter((row["session"], row["vial"]) for row in records)
    ranks, summary = {}, {}
    for session, order in order_lists.items():
        verified_path(order)
        ids = order["vial_ids"]
        order_counts = Counter(ids)
        ranks[session] = {vial: (index + .5) / len(ids) for index, vial in enumerate(ids)
                          if order_counts[vial] == counts[session, vial] == 1}
        summary[session] = {"order_entries": len(ids), "invalid_order_entries": sum(v is None for v in ids),
                            "ambiguous_order_ids": sorted(v for v, c in order_counts.items() if v is not None and c > 1),
                            "primary_matches": len(ranks[session])}
    return ranks, summary


def physical_plan(out=OUT):
    acquisition_path = out / "acquisition.json"
    acquisition = read(acquisition_path)
    archive_path = verified_path(acquisition["archive"])
    catalog = read(verified_path(acquisition["member_index"]))["members"]
    records, excluded, baselines = candidate_records(catalog)
    sessions = sorted({item["session"] for item in catalog.values() if item["role"] == "sample"})
    with ZipFile(archive_path) as archive:
        by_member = {row["member"]: read_axis(archive, row["member"]) for row in records}
        axes = Counter(by_member.values())
        axis = min(axes, key=lambda key: (-axes[key], key))
        kept = [row for row in records if by_member[row["member"]] == axis]
        excluded.extend({"member": row["member"], "reason": "frequency grid differs from dominant labeled grid"}
                        for row in records if by_member[row["member"]] != axis)
        available = {session: paths[0] for session, paths in baselines.items()
                     if len(paths) == 1 and read_axis(archive, paths[0]) == axis}
    order, order_summary = order_coverage(kept, acquisition["order_lists"])
    for row in kept:
        row["order_fraction"] = order.get(row["session"], {}).get(row["vial"])
    days = sorted({session.split("_")[0] for session in sessions})
    cells = []
    for day in days:
        for level in NOMINAL_LEVELS:
            panel = [row for row in kept if row["day"] == day and row["level"] == level]
            cells.append({"day": day, "level": level, "files": len(panel), "vials": len({row["vial"] for row in panel}),
                          "ordered_vials": len({row["vial"] for row in panel if row["order_fraction"] is not None})})
    date_conflicts = {day: sorted({row["filename_day"] for row in kept if row["day"] == day and row["filename_day"] != day})
                      for day in days}
    plan = {"acquisition_sha256": sha(acquisition_path), "reference_protocol_sha256": sha(out / "reference_protocol.md"),
            "passed": len(days) == 3 and all(row["vials"] >= 8 for row in cells), "days": days, "sessions": sessions,
            "source_files": Counter(record["role"] for record in catalog.values()), "kept_files": len(kept),
            "frequency_axis_hz": axis, "source_sweep_columns": SWEEP_COLUMNS, "tested_levels": TEST_LEVELS, "label_cells": cells,
            "baseline_coverage_complete": set(available) == set(sessions), "baseline_members": available,
            "order_coverage": order_summary, "order_control_ready": all(row["ordered_vials"] >= 8 for row in cells),
            "folder_filename_date_conflicts": {day: stamps for day, stamps in date_conflicts.items() if stamps},
            "sample_members": kept, "excluded": excluded}
    write(out / "reference_preview.json", plan)
    return plan


if __name__ == "__main__":
    values = physical_plan()
    print(json.dumps({key: values[key] for key in ("passed", "days", "kept_files", "baseline_coverage_complete", "order_control_ready")}))
