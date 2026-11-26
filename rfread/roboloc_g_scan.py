"""Read native Doppler returns and exact ROS scan stamps from RoboLoc-G v2."""

from collections import Counter
import csv
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
import struct
from typing import NamedTuple

import numpy as np


SECOND_NS = 1_000_000_000
INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1
INTEGER = re.compile(r"[+-]?[0-9]+")
NATIVE_FLOATS = struct.Struct("<4d")
STAMP_FIELDS = ("header.stamp.sec", "header.stamp.nanosec")
POINT_FIELDS = ("returns.range", "returns.azimuth", "returns.elevation", "returns.doppler_velocity")


class Scans(NamedTuple):
    time_ns: np.ndarray
    offsets: np.ndarray
    spherical: np.ndarray
    diagnostics: dict


@dataclass
class _Scan:
    points: list = field(default_factory=list)
    indexed_points: dict = field(default_factory=dict)
    bundle_times: set = field(default_factory=set)


def _integer(value):
    return int(value) if INTEGER.fullmatch(value) else None


def _header_ns(seconds, nanoseconds):
    seconds, nanoseconds = _integer(seconds), _integer(nanoseconds)
    if seconds is None or nanoseconds is None or not 0 <= nanoseconds < SECOND_NS:
        return None
    stamp = seconds * SECOND_NS + nanoseconds
    return stamp if INT64_MIN <= stamp <= INT64_MAX else None


def _bundle_ns(token, header_ns):
    """Interpret the auxiliary timestamp as integer nanoseconds or decimal seconds."""
    integer = _integer(token)
    if integer is not None and INT64_MIN <= integer <= INT64_MAX:
        seconds = integer * SECOND_NS
        if INT64_MIN <= seconds <= INT64_MAX and abs(seconds - header_ns) < abs(integer - header_ns):
            return seconds, "s"
        return integer, "ns"
    try:
        value = Decimal(token)
    except InvalidOperation:
        return None, None
    if not value.is_finite() or abs(value) > INT64_MAX:
        return None, None
    candidates = []
    for units, converted in (("ns", value), ("s", value * SECOND_NS)):
        if INT64_MIN <= converted <= INT64_MAX and converted == converted.to_integral_value():
            candidates.append((int(converted), units))
    if not candidates:
        return None, None
    return min(candidates, key=lambda candidate: abs(candidate[0] - header_ns))


def _summary(values):
    if not len(values):
        return None
    return {"min": int(min(values)), "median": float(np.median(values)), "max": int(max(values))}


def read_scan_csv(path):
    """Return scans sorted by exact header stamp, with native (range, az, el, Doppler).

    Each dated row creates or joins a scan, including an explicit no-return row.
    Identical returns that share a nonnegative array index at the same header
    stamp are deduplicated. Different returns at that index are retained and
    counted. Within a scan, indexed returns are sorted by index, with CSV order
    breaking ties and unindexed returns last. An unavailable point field leaves
    the row out of the point array; a numeric NaN or infinity is preserved.

    The auxiliary CSV timestamp is kept for timing diagnostics. If both seconds
    and integer nanoseconds are plausible, the interpretation closer to the ROS
    header is used. It never changes the scan timestamp or creates a scan.
    """
    frames, frame_ids, bundle_units = {}, set(), Counter()
    counters = Counter()
    last_stamp = None
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        columns = tuple(name.strip() for name in next(rows, ()))
        if len(set(columns)) != len(columns) or not set((*STAMP_FIELDS, *POINT_FIELDS)) <= set(columns):
            raise ValueError(f"Unexpected RoboLoc-G RadarScan CSV columns in {path}.")
        indices = {name: index for index, name in enumerate(columns)}

        def cell(row, name):
            index = indices.get(name, len(row))
            return row[index].strip() if index < len(row) else ""

        for row in rows:
            counters["input_rows"] += 1
            stamp = _header_ns(*(cell(row, name) for name in STAMP_FIELDS))
            if stamp is None:
                counters["undated_rows"] += 1
                continue
            if last_stamp is not None and stamp < last_stamp:
                counters["backward_header_rows"] += 1
            last_stamp = stamp
            if stamp not in frames:
                frames[stamp] = _Scan()
            scan = frames[stamp]
            if frame := cell(row, "header.frame_id"):
                frame_ids.add(frame)
            token = cell(row, "timestamp")
            if token:
                record_ns, units = _bundle_ns(token, stamp)
                if record_ns is None:
                    counters["invalid_bundle_timestamp_rows"] += 1
                elif record_ns not in scan.bundle_times:
                    scan.bundle_times.add(record_ns)
                    bundle_units[units] += 1

            raw_point = tuple(cell(row, name) for name in POINT_FIELDS)
            if not any(raw_point):
                counters["explicit_empty_rows"] += 1
                continue
            try:
                point = tuple(map(float, raw_point))
            except ValueError:
                counters["invalid_return_rows"] += 1
                continue
            index = _integer(cell(row, "array_index"))
            if index is None or index < 0:
                index = None
                counters["unindexed_return_rows"] += 1
            else:
                packed = NATIVE_FLOATS.pack(*point)
                earlier = scan.indexed_points.setdefault(index, set())
                if packed in earlier:
                    counters["duplicate_return_rows"] += 1
                    continue
                if earlier:
                    counters["conflicting_return_indices"] += 1
                earlier.add(packed)
            scan.points.append((index, point))

    if not frames:
        raise ValueError(f"RoboLoc-G RadarScan CSV has no valid ROS header timestamps: {path}.")
    stamps = sorted(frames)
    offsets = [0]
    values, bundle_delays = [], []
    for stamp in stamps:
        scan = frames[stamp]
        ordered = sorted(scan.points, key=lambda item: (item[0] is None, item[0] or 0))
        values.extend(point for _, point in ordered)
        offsets.append(len(values))
        bundle_delays.extend(record_ns - stamp for record_ns in sorted(scan.bundle_times))
    spherical = np.asarray(values, dtype=np.float64).reshape(-1, 4)
    counts = np.diff(offsets)
    diagnostics = {
        **{name: counters[name] for name in (
            "input_rows", "undated_rows", "backward_header_rows", "invalid_bundle_timestamp_rows",
            "explicit_empty_rows", "invalid_return_rows", "unindexed_return_rows",
            "duplicate_return_rows", "conflicting_return_indices",
        )},
        "frames": len(stamps), "returns": len(spherical), "empty_frames": int(np.count_nonzero(counts == 0)),
        "frame_ids": sorted(frame_ids), "first_header_ns": stamps[0], "last_header_ns": stamps[-1],
        "nonfinite_returns": int(np.count_nonzero(~np.isfinite(spherical).all(axis=1))),
        "returns_per_frame": _summary(counts),
        "header_step_ns": _summary([later - earlier for earlier, later in zip(stamps, stamps[1:])]),
        "record_minus_header_ns": _summary(bundle_delays),
        "bundle_timestamp_units": dict(sorted(bundle_units.items())),
        "bundles": len(bundle_delays),
        "frames_without_bundle_time": sum(not scan.bundle_times for scan in frames.values()),
        "frames_with_multiple_bundle_times": sum(len(scan.bundle_times) > 1 for scan in frames.values()),
    }
    return Scans(np.asarray(stamps, dtype=np.int64), np.asarray(offsets, dtype=np.int64), spherical, diagnostics)
