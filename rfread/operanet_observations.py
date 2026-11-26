"""Align official OPERAnet PWR magnitude spectra with independent Kinect markers."""

import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path
import re
import struct

import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
ROUND = ROOT / "results" / "physical_cycles" / "20"
SOURCE = Path(r"D:\datasets\OPERAnet\selected")
EXPERIMENTS = (18, 29, 30, 31, 32, 33, 56, 57, 58, 59, 60, 61)
PEOPLE = {value: i for i, value in enumerate(("One", "Two", "Three", "Four", "Five", "Six", "Seven"), 1)}
FREQ_HZ = np.arange(1, 201) - 100
PWR_COLS = ("PWR_ch1", "PWR_ch2", "PWR_ch3")
CAMERAS = ("Kinect1_Markers", "Kinect2_Markers")
METADATA_COLS = ("exp_no", "timestamp", "activity", "person_id", "room_no")
CLOCK = re.compile(r"([0-9]{2}):([0-9]{2}):([0-9]{2})\.([0-9]{3})\Z")
MCOS_HEADER = (0xDD000000, 2, 1, 1)
TOLERANCE_MS = 50


def sha256_file(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def scalar_string(cell):
    while isinstance(cell, np.ndarray) and cell.size == 1 and cell.dtype.names is None:
        cell = cell.reshape(-1)[0]
    if not isinstance(cell, (str, np.str_)):
        raise ValueError(f"Expected a scalar MATLAB string, got {type(cell).__name__}")
    return str(cell)


def clock_ms(values):
    times = []
    for text in values:
        match = CLOCK.fullmatch(text)
        if match is None:
            raise ValueError(f"Invalid millisecond clock field: {text!r}")
        hours, minutes, seconds, millis = map(int, match.groups())
        if hours > 23 or minutes > 59 or seconds > 59:
            raise ValueError(f"Clock outside a calendar day: {text!r}")
        times.append(((hours * 60 + minutes) * 60 + seconds) * 1000 + millis)
    ticks = np.array(times, np.int64)
    wraps = np.r_[False, np.diff(ticks) < -(12 * 60 * 60 * 1000)]
    return ticks + wraps.cumsum() * (24 * 60 * 60 * 1000)


def mcos_counts(workspace, labels):
    """Verify the observed scalar-string encoding of this MATLAB data release."""
    counts = {}
    for text in labels:
        payload = text.encode("utf-16-le")
        # String array shape 1×1, character count, and UTF-16 data padded to 8 bytes.
        record = struct.pack("<QQQ", 1, 1, len(text)) + payload + bytes(-len(payload) % 8)
        if count := workspace.count(record):
            counts[text] = count
    return counts


def mcos_index(column, start):
    """Each metadata cell references the corresponding record in the workspace."""
    indices = []
    for cell in column:
        if cell.dtype.names != ("s0", "s1", "s2", "arr") or cell.shape != (1,):
            raise ValueError("Unexpected MATLAB metadata cell")
        if cell["s1"][0] != b"MCOS" or cell["s2"][0] != b"string":
            raise ValueError("Expected a MATLAB MCOS string")
        record = cell["arr"][0].ravel()
        if len(record) != 6 or tuple(record[:4]) != MCOS_HEADER or record[-1] != 1:
            raise ValueError("Invalid MATLAB scalar-string reference")
        indices.append(int(record[4]))
    if indices != list(range(start, start + len(column))):
        raise ValueError("MATLAB identity references did not follow verified row ordering")


def metadata(cells, workspace, exp):
    rows = len(cells)
    mcos_index(cells[:, 3], 1)
    mcos_index(cells[:, 4], rows + 1)
    person_counts = mcos_counts(workspace, PEOPLE)
    room_counts = mcos_counts(workspace, ("1", "2"))
    if list(person_counts.values()) != [rows] or list(room_counts.values()) != [rows]:
        raise ValueError(f"Ambiguous person/room metadata: {person_counts}, {room_counts}")
    person = next(iter(person_counts))
    room = int(next(iter(room_counts)))
    if room != (1 if exp <= 54 else 2):
        raise ValueError(f"Room reported by MAT disagrees with the published mapping for {exp}.")
    experiment = np.array([scalar_string(x) for x in cells[:, 0]])
    if not np.all(experiment == f"exp_{exp:03}"):
        raise ValueError(f"Experiment metadata disagrees with file number {exp}.")
    stamps = [scalar_string(x) for x in cells[:, 1]]
    activity = np.array([scalar_string(x) for x in cells[:, 2]])
    return {
        "person": PEOPLE[person], "person_string": person, "room": room, "time_ms": clock_ms(stamps),
        "activity": activity, "first_stamp": stamps[0], "last_stamp": stamps[-1],
        "person_workspace_references": person_counts, "room_workspace_references": room_counts,
    }


def read_mat(path, variable, exp):
    source = loadmat(path, variable_names=[variable, "__function_workspace__"])
    cells = source[variable]
    if cells.ndim != 2 or len(cells) < 2:
        raise ValueError(f"Expected a nonempty MATLAB cell table: {path}")
    columns = [scalar_string(x) for x in cells[0]]
    if tuple(columns[:5]) != METADATA_COLS or len(set(columns)) != len(columns):
        raise ValueError(f"Unexpected cell table headers: {path}, {columns}")
    identity = metadata(cells[1:], source["__function_workspace__"].tobytes(), exp)
    return cells[1:], columns, identity


def numeric_column(cells, index, shape):
    data = np.full((len(cells), *shape), np.nan, dtype=np.float64)
    invalid_shape = 0
    for i, array in enumerate(cells[:, index]):
        if not isinstance(array, np.ndarray) or array.dtype.kind not in "fiu" or array.shape != shape:
            invalid_shape += 1
            continue
        data[i] = np.where(np.isfinite(array), array, np.nan)
    return data, invalid_shape


def frequency_rms(amplitude, max_hz):
    band = (np.abs(FREQ_HZ) >= 5) & (np.abs(FREQ_HZ) <= max_hz)
    mag = amplitude[..., band]
    valid = (np.isfinite(mag) & (mag >= 0)).all(axis=-1)
    power = mag**2
    energy = power.sum(axis=-1)
    out = np.divide(power @ (FREQ_HZ[band]**2), energy,
                    out=np.full_like(energy, np.nan), where=valid & (energy > 0))
    return np.sqrt(out)


def pwr_signals(cells, names):
    if tuple(names[5:]) != PWR_COLS:
        raise ValueError(f"Unexpected PWR channels: {names[5:]}")
    values, summaries = [], []
    for name in PWR_COLS:
        magnitude, shape_fail = numeric_column(cells, names.index(name), (len(FREQ_HZ), 1))
        magnitude = magnitude[..., 0]
        values.append(magnitude)
        finite = np.isfinite(magnitude)
        lo, hi = (float(np.nanmin(magnitude)), float(np.nanmax(magnitude))) if finite.any() else (None, None)
        summaries.append({
            "name": name, "unexpected_shape_rows": shape_fail, "min_amplitude": lo, "max_amplitude": hi,
            "nonfinite_bins": int((~finite).sum()), "negative_bins": int((magnitude < 0).sum()),
            "all_zero_rows": int((magnitude == 0).all(axis=-1).sum()),
        })
    return np.stack(values, axis=1), summaries


def markers(cells, names):
    if not set(names[5:]) <= set(CAMERAS) or not set(names[5:]):
        raise ValueError(f"Unexpected Kinect marker columns: {names[5:]}")
    values, summaries = [], []
    for name in CAMERAS:
        column_present = name in names
        if column_present:
            data, shape_fail = numeric_column(cells, names.index(name), (19, 3))
        else:
            data, shape_fail = np.full((len(cells), 19, 3), np.nan), 0
        zero = (data == 0).all(axis=(1, 2))
        missing = ~np.isfinite(data).all(axis=(1, 2))
        data[zero | missing] = np.nan
        values.append(data)
        finite = data[~(zero | missing)]
        summaries.append({
            "name": name, "column_present": column_present, "unexpected_shape_rows": shape_fail,
            "all_zero_rows": int(zero.sum()), "nonfinite_rows": int(missing.sum()),
            "valid_rows": len(finite),
            "minimum_xyz": finite.min(axis=(0, 1)).tolist() if len(finite) else None,
            "maximum_xyz": finite.max(axis=(0, 1)).tolist() if len(finite) else None,
        })
    return tuple(values), summaries


def match_rows(pwr, kinect):
    """Find exact keys first, then use each remaining eligible row at most once."""
    if (pwr["person"], pwr["room"]) != (kinect["person"], kinect["room"]):
        raise ValueError("PWR and Kinect identity or room differ")
    selected = np.full(len(pwr["time_ms"]), -1, dtype=np.int64)
    seen = np.zeros(len(kinect["time_ms"]), dtype=bool)
    by_key = defaultdict(deque)
    for i, key in enumerate(zip(kinect["time_ms"], kinect["activity"])):
        by_key[key].append(i)
    for i, key in enumerate(zip(pwr["time_ms"], pwr["activity"])):
        if by_key.get(key):
            row = by_key[key].popleft()
            selected[i], seen[row] = row, True

    candidates = []
    for activity in np.unique(pwr["activity"][selected < 0]):
        leftover = np.flatnonzero((kinect["activity"] == activity) & ~seen)
        leftover = leftover[np.argsort(kinect["time_ms"][leftover], kind="stable")]
        ordered_times = kinect["time_ms"][leftover]
        for i in np.flatnonzero((pwr["activity"] == activity) & (selected < 0)):
            center = pwr["time_ms"][i]
            lo = np.searchsorted(ordered_times, center - TOLERANCE_MS)
            hi = np.searchsorted(ordered_times, center + TOLERANCE_MS, side="right")
            candidates.extend((abs(int(kinect["time_ms"][j] - center)), i, j) for j in leftover[lo:hi])
    for _, i, j in sorted(candidates):
        if selected[i] < 0 and not seen[j]:
            selected[i], seen[j] = j, True
    return selected


def timestamp_audit(meta):
    dt = np.diff(meta["time_ms"])
    return {
        "source_first_timestamp": meta["first_stamp"], "source_last_timestamp": meta["last_stamp"],
        "duration_s": float((meta["time_ms"][-1] - meta["time_ms"][0]) / 1000),
        "diff_ms_min_p01_p50_p99_max": np.quantile(dt, [0, 0.01, 0.5, 0.99, 1]).tolist() if len(dt) else None,
        "repeated_or_reverse_intervals": int((dt <= 0).sum()),
        "intervals_over_200_ms": int((dt > 200).sum()),
    }


def load_experiment(paths, exp, *, inspect_raw=None, read_kinect=None):
    pwr_cells, pwr_names, pwr_meta = read_mat(paths["pwr"], "PWR", exp)
    kin_cells, kin_names, kin_meta = (read_kinect or read_mat)(paths["kinect"], "Kinect", exp)
    amplitude, radar_summary = pwr_signals(pwr_cells, pwr_names)
    kinect, vision_summary = markers(kin_cells, kin_names)
    if inspect_raw is not None:
        inspect_raw(amplitude, kinect, pwr_meta, kin_meta)
    rms = {limit: frequency_rms(amplitude, limit) for limit in (60, 45)}
    row_map = match_rows(pwr_meta, kin_meta)
    valid = row_map >= 0
    delay = np.full(len(row_map), np.nan)
    delay[valid] = kin_meta["time_ms"][row_map[valid]] - pwr_meta["time_ms"][valid]
    paired_marker = [np.full((len(row_map), 19, 3), np.nan) for _ in CAMERAS]
    for output, camera in zip(paired_marker, kinect):
        output[valid] = camera[row_map[valid]]

    data = {
        "time_s": (pwr_meta["time_ms"] - pwr_meta["time_ms"][0]) / 1000,
        "experiment": np.full(len(row_map), exp, np.int16),
        "person": np.full(len(row_map), pwr_meta["person"], np.int8),
        "room": np.full(len(row_map), pwr_meta["room"], np.int8),
        "activity": pwr_meta["activity"],
        "rms60": rms[60], "rms45": rms[45],
        "markers1": paired_marker[0], "markers2": paired_marker[1],
        "kinect_source_row": row_map, "kinect_delta_ms": delay,
    }
    audit = {
        "experiment": exp, "person": pwr_meta["person"], "person_string": pwr_meta["person_string"],
        "room": pwr_meta["room"],
        "paths": {name: str(path) for name, path in paths.items()},
        "source_sha256": {name: sha256_file(path) for name, path in paths.items()},
        "source_pwr_headers": pwr_names, "source_kinect_headers": kin_names,
        "source_rows": {"pwr": len(pwr_cells), "kinect": len(kin_cells)},
        "raw_pwr": radar_summary, "raw_kinect": vision_summary,
        "pwr_timing": timestamp_audit(pwr_meta), "kinect_timing": timestamp_audit(kin_meta),
        "person_identity_workspace_counts": {
            f: table["person_workspace_references"] for f, table in (("pwr", pwr_meta), ("kinect", kin_meta))
        },
        "room_identity_workspace_counts": {
            f: table["room_workspace_references"] for f, table in (("pwr", pwr_meta), ("kinect", kin_meta))
        },
        "pwr_activity_rows": dict(Counter(pwr_meta["activity"])),
        "matched_activity_rows": dict(Counter(pwr_meta["activity"][valid])),
        "exact_paired_rows": int((delay == 0).sum()), "near_paired_rows": int((valid & (delay != 0)).sum()),
        "unpaired_pwr_rows": int((~valid).sum()), "unpaired_kinect_rows": len(kin_cells) - int(valid.sum()),
        "max_absolute_offset_ms": float(np.abs(delay[valid]).max()) if valid.any() else None,
        "rms_missing_rows_by_band_and_channel": {
            str(limit): (~np.isfinite(value)).sum(axis=0).tolist() for limit, value in rms.items()
        },
        "paired_finite_marker_rows_by_camera": [
            int(np.isfinite(marker).all(axis=(1, 2)).sum()) for marker in paired_marker
        ],
    }
    if "source_row_audit" in kin_meta:
        audit["source_kinect_decoding"] = kin_meta["source_row_audit"]
    return data, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=ROUND)
    parser.add_argument("--protocol", type=Path, default=ROUND / "observations_protocol.md")
    parser.add_argument("--digest", type=Path, default=ROUND / "observations_protocol.sha256")
    args = parser.parse_args()
    protocol = sha256_file(args.protocol)
    if protocol != args.digest.read_text(encoding="ascii").strip():
        raise ValueError("Observation protocol no longer matches its locked digest")

    collected, audits, absent = [], [], []
    for exp in EXPERIMENTS:
        paths = {"pwr": args.source / "pwr" / f"PWR_exp_{exp:03}.mat",
                 "kinect": args.source / "kinect" / f"Kinect_exp_{exp:03}.mat"}
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            absent.append({"experiment": exp, "missing": missing})
            continue
        rows, audit = load_experiment(paths, exp)
        collected.append(rows)
        audits.append(audit)
        print(f"exp{exp:03}: {len(rows['time_s'])} rows, person {audit['person']}, room {audit['room']}", flush=True)
    if not collected:
        raise ValueError("No complete PWR and Kinect file pairs are available")

    cache = {name: np.concatenate([rows[name] for rows in collected]) for name in collected[0]}
    cache["freq_hz"] = FREQ_HZ
    summary = {
        "protocol_sha256": protocol, "requested_experiments": list(EXPERIMENTS),
        "experiments": audits, "missing_experiments": absent, "cached_rows": len(cache["time_s"]),
        "frequency_axis_hz": FREQ_HZ.tolist(), "rms_bands_hz": [[5, 60], [5, 45]],
        "pwr_channel_mapping": dict(zip(PWR_COLS, ("rx2", "rx3", "rx4"))),
        "pwr_power_convention": "squared released linear amplitude (author plotting uses 20 log10)",
        "kinect_marker_convention": "raw 19×3 positions from the two Kinect cameras, no spatial transform",
        "time_match_tolerance_ms": TOLERANCE_MS,
        "time_note": "common first PWR timestamp origin per experiment, actual recorded time differences",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "observations.npz", **cache)
    (args.out / "observations_qa.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(cache['time_s'])} rows from {len(audits)}/{len(EXPERIMENTS)} requested experiments", flush=True)


if __name__ == "__main__":
    main()
