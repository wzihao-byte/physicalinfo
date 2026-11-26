"""Decode the native ASCII radar point clouds in ZF FRGen21 sequence archives."""

from io import BytesIO
from typing import NamedTuple
from zipfile import ZipFile

import numpy as np


FIELDS = ("x", "y", "z", "range", "azimuth", "elevation", "velocity", "rcs", "power", "snr")
METADATA = ("timestamp_ns", "velocity_ambiguity")


class Frame(NamedTuple):
    timestamp_ns: int
    period: float
    xyz: np.ndarray
    doppler: np.ndarray
    range_m: np.ndarray
    azimuth_rad: np.ndarray
    elevation_rad: np.ndarray


def read_header(stream):
    comments = {}
    schema = {}
    for raw in stream:
        line = raw.strip().decode("ascii")
        if not line:
            continue
        if line.startswith("#"):
            tokens = line[1:].split()
            if not tokens or tokens[0] not in METADATA:
                continue
            key, *values = tokens
            destination = comments
        else:
            key, *values = line.split()
            destination = schema
        if key in destination:
            raise ValueError(f"Duplicate PCD header field {key}")
        destination[key] = tuple(values)
        if key == "DATA":
            break
    return comments, schema


def parse_stream(stream):
    meta, header = read_header(stream)
    timestamp, = meta.get("timestamp_ns", ())
    period, = meta.get("velocity_ambiguity", ())
    timestamp_ns = int(timestamp)
    period = float(period)
    if timestamp_ns < 0 or not (np.isfinite(period) and period > 0):
        raise ValueError("Expected a Unix nanosecond timestamp and a positive finite Doppler period")
    if header.get("FIELDS") != FIELDS:
        raise ValueError(f"Unexpected PCD field layout {header.get('FIELDS')!r}")
    if header.get("DATA") != ("ascii",):
        raise ValueError("Expected ASCII PCD point data")
    field_count = len(FIELDS)
    sizes = header.get("SIZE", ())
    if (header.get("TYPE") != ("F",) * field_count
            or header.get("COUNT", ("1",) * field_count) != ("1",) * field_count
            or len(sizes) != field_count
            or any(size not in ("4", "8") for size in sizes)):
        raise ValueError("Expected scalar floating-point PCD fields")
    width, = header.get("WIDTH", ())
    height, = header.get("HEIGHT", ())
    points, = header.get("POINTS", ())
    width, height, points = int(width), int(height), int(points)
    if width < 0 or height < 1 or points != width * height:
        raise ValueError("Inconsistent PCD dimensions")

    payload = stream.read()
    if payload.strip():
        values = np.loadtxt(BytesIO(payload), dtype=np.float64, ndmin=2, comments=None)
    else:
        values = np.empty((0, field_count), dtype=np.float64)
    if values.shape != (points, field_count):
        raise ValueError(f"Expected {(points, field_count)} PCD values, got {values.shape}")
    return Frame(timestamp_ns, period, values[:, :3], values[:, 6], values[:, 3], values[:, 4], values[:, 5])


def read_frame(archive: ZipFile, sequence: str, index: int) -> Frame:
    """Read one scan without filtering points or changing its Doppler values."""
    member = f"{sequence}/radar/frame_{index:06d}.pcd"
    with archive.open(member) as stream:
        try:
            return parse_stream(stream)
        except ValueError as error:
            raise ValueError(f"{member}: {error}") from error
