"""Freeze CaRaCTO-3D geometry pairs from optical reference and camera timing."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
import json
from math import atan2, degrees, dist, hypot, isfinite
from pathlib import Path
from statistics import correlation, median

import networkx as nx
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "physical_cycles" / "44"
MIN_ELEVATION_MATCHED_PAIRS = 10


@dataclass(frozen=True)
class Position:
    slot: str
    source: str
    index: int
    xyz: tuple[float, float, float]
    range_m: float
    azimuth_deg: float
    elevation_deg: float
    available_markers: int
    camera_start_ms: int
    camera_end_ms: int

    def public_fields(self) -> dict:
        return {
            "position_source": self.source,
            "position_index": self.index,
            "camera_start_ms": self.camera_start_ms,
            "camera_end_ms": self.camera_end_ms,
            "xyz_m": self.xyz,
            "range_m": self.range_m,
            "azimuth_deg": self.azimuth_deg,
            "elevation_deg": self.elevation_deg,
            "available_target_markers": self.available_markers,
        }


@dataclass(frozen=True)
class Pair:
    first: Position
    second: Position
    delta_range_m: float
    delta_azimuth_deg: float
    delta_elevation_deg: float


@dataclass(frozen=True)
class Panel:
    maximum_range_m: float | None = None
    minimum_range_m: float | None = None
    maximum_azimuth_deg: float | None = None
    minimum_azimuth_deg: float | None = None
    maximum_elevation_deg: float | None = None
    nuisance: str = "delta_range_m"

    def eligible(self, pair: Pair) -> bool:
        dr, da, de = abs(pair.delta_range_m), abs(pair.delta_azimuth_deg), abs(pair.delta_elevation_deg)
        return all((
            self.maximum_range_m is None or dr <= self.maximum_range_m,
            self.minimum_range_m is None or dr >= self.minimum_range_m,
            self.maximum_azimuth_deg is None or da <= self.maximum_azimuth_deg,
            self.minimum_azimuth_deg is None or da >= self.minimum_azimuth_deg,
            self.maximum_elevation_deg is None or de <= self.maximum_elevation_deg,
        ))


def verified_json(entry: dict) -> dict | list:
    path = Path(entry["path"])
    if not path.is_absolute():
        path = ROOT / path
    data = path.read_bytes()
    if sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"Digest mismatch for optical metadata {path}")
    return json.loads(data)


def vector3(values) -> tuple[float, float, float]:
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError("Expected an optical XYZ vector")
    if not all(isinstance(value, (float, int)) and isfinite(value) for value in values):
        raise ValueError("Expected finite numeric coordinates")
    x, y, z = values
    return float(x), float(y), float(z)


def count_available_markers(rows: list) -> int:
    if len(rows) != 4:
        raise ValueError("Expected four published marker slots")
    count = 0
    for row in rows:
        try:
            vector3(row)
        except ValueError:
            continue
        count += 1
    return count


def read_positions(manifest: dict) -> list[Position]:
    references = manifest["references"]
    camera_timestamps = manifest["chronological_metadata"]
    required = {f"Position_{index:02}" for index in range(1, 41)}
    if {entry["position_source"] for entry in references.values()} != required or len(references) != 40:
        raise ValueError("Expected each of the 40 fixed-rig positions once")
    if camera_timestamps.keys() != references.keys():
        raise ValueError("Expected published camera timestamps for every optical reference")

    positions = []
    for slot, entry in references.items():
        source = entry["position_source"]
        optical = verified_json(entry)
        x, y, z = vector3(optical["target_center_xyz"])
        if x <= 0:
            raise ValueError(f"{source} is outside the forward optical reference frame")
        stamps = verified_json(camera_timestamps[slot])
        if not stamps or not all(isinstance(value, int) and value > 0 for value in stamps):
            raise ValueError(f"{source} lacks finite integer camera timestamps")
        positions.append(Position(
            slot, source, int(source.rsplit("_", 1)[1]), (x, y, z),
            hypot(x, y, z), degrees(atan2(y, x)), degrees(atan2(z, hypot(x, y))),
            count_available_markers(optical["target_markers_xyz"]), min(stamps), max(stamps),
        ))
    return sorted(positions, key=lambda row: row.index)


def enumerate_pairs(positions: list[Position]) -> list[Pair]:
    return [
        Pair(first, second, second.range_m - first.range_m,
             second.azimuth_deg - first.azimuth_deg, second.elevation_deg - first.elevation_deg)
        for first, second in combinations(positions, 2)
    ]


def match(candidates: list[Pair], nuisance: str) -> list[Pair]:
    # Integer nanounits and one tie bit per edge preserve the stated objective
    # without letting a tie preference outweigh any unit of nuisance.
    multiplier = 1 << len(candidates)
    graph = nx.Graph()
    by_indices = {}
    for index, pair in enumerate(candidates):
        edge = (pair.first.index, pair.second.index)
        by_indices[edge] = pair
        tie_bit = 1 << (len(candidates) - 1 - index)
        cost = round(abs(getattr(pair, nuisance)) * 1_000_000_000)
        graph.add_edge(*edge, weight=-cost * multiplier + tie_bit)
    chosen = nx.max_weight_matching(graph, maxcardinality=True)
    return [by_indices[edge] for edge in sorted(tuple(sorted(edge)) for edge in chosen)]


def direction(delta: float) -> str:
    if delta > 0:
        return "positive"
    if delta < 0:
        return "negative"
    return "zero"


def side(azimuth: float) -> str:
    return {"positive": "left", "negative": "right", "zero": "axis"}[direction(azimuth)]


def utc_date(milliseconds: int) -> str:
    return datetime.fromtimestamp(milliseconds / 1000, timezone.utc).date().isoformat()


def shares_camera_utc_date(pair: Pair) -> bool:
    return utc_date(pair.first.camera_start_ms) == utc_date(pair.second.camera_start_ms)


def pair_record(pair: Pair, number: int) -> dict:
    first, second = pair.first, pair.second
    camera_delta_ms = second.camera_start_ms - first.camera_start_ms
    return {
        "pair_id": number,
        "first_slot": first.slot,
        "second_slot": second.slot,
        "first_position_source": first.source,
        "second_position_source": second.source,
        "first_position_index": first.index,
        "second_position_index": second.index,
        "position_index_gap": second.index - first.index,
        "camera_start_delta_s": camera_delta_ms / 1000,
        "same_camera_utc_date": shares_camera_utc_date(pair),
        "delta_range_m": pair.delta_range_m,
        "delta_azimuth_deg": pair.delta_azimuth_deg,
        "delta_elevation_deg": pair.delta_elevation_deg,
        "first_side": side(first.azimuth_deg),
        "second_side": side(second.azimuth_deg),
    }


def direction_counts(pairs: list[Pair], field: str, chronological: bool = False) -> dict:
    deltas = []
    for pair in pairs:
        value = getattr(pair, field)
        if chronological:
            start_delta = pair.second.camera_start_ms - pair.first.camera_start_ms
            if start_delta == 0:
                continue
            if start_delta < 0:
                value = -value
        deltas.append(value)
    counts = Counter(direction(value) for value in deltas)
    return {label: counts[label] for label in ("positive", "negative", "zero")}


def panel_summary(positions: list[Position], all_pairs: list[Pair], panel: Panel) -> dict:
    candidates = [pair for pair in all_pairs if panel.eligible(pair)]
    matches = match(candidates, panel.nuisance)
    pairs = [pair_record(pair, number) for number, pair in enumerate(matches, 1)]
    slots = {row.slot for pair in matches for row in (pair.first, pair.second)}
    fields = ("delta_range_m", "delta_azimuth_deg", "delta_elevation_deg")
    time_gaps = [abs(row["camera_start_delta_s"]) for row in pairs]
    return {
        "thresholds": {
            "maximum_absolute_delta_range_m": panel.maximum_range_m,
            "minimum_absolute_delta_range_m": panel.minimum_range_m,
            "maximum_absolute_delta_azimuth_deg": panel.maximum_azimuth_deg,
            "minimum_absolute_delta_azimuth_deg": panel.minimum_azimuth_deg,
            "maximum_absolute_delta_elevation_deg": panel.maximum_elevation_deg,
        },
        "nuisance_minimized": panel.nuisance,
        "sum_nuisance_absolute": sum(abs(getattr(pair, panel.nuisance)) for pair in matches),
        "candidate_count": len(candidates),
        "pair_count": len(pairs),
        "unpaired_slots": [row.slot for row in positions if row.slot not in slots],
        "selected_delta_sign_counts_in_position_order": {field: direction_counts(matches, field) for field in fields},
        "selected_delta_sign_counts_in_camera_order": {
            field: direction_counts(matches, field, chronological=True) for field in fields
        },
        "selected_side_transition_counts_in_position_order": dict(sorted(Counter(
            f'{row["first_side"]}_to_{row["second_side"]}' for row in pairs
        ).items())),
        "selected_pair_count_same_camera_utc_date": sum(row["same_camera_utc_date"] for row in pairs),
        "selected_pair_counts_with_start_gap_at_most_s": {
            str(maximum): sum(gap <= maximum for gap in time_gaps)
            for maximum in (300, 1800, 3600)
        },
        "median_absolute_camera_time_gap_s": median(time_gaps) if time_gaps else None,
        "maximum_absolute_camera_time_gap_s": max(time_gaps) if time_gaps else None,
        "pairs": pairs,
    }


def describe_order(positions: list[Position]) -> dict:
    indices = [row.index for row in positions]
    stamps = [row.camera_start_ms for row in positions]
    day_counts = Counter(utc_date(stamp) for stamp in stamps)
    fields = ("range_m", "azimuth_deg", "elevation_deg")
    ranked_times = rankdata(stamps)
    rank_correlations = {}
    for field in fields:
        values = rankdata([getattr(row, field) for row in positions])
        rank_correlations[field] = {
            "position_index": correlation(indices, values),
            "camera_timestamp": correlation(ranked_times, values),
        }
    by_time = sorted(positions, key=lambda row: (row.camera_start_ms, row.index))
    neighbors = list(zip(by_time, by_time[1:]))
    longest_gaps = sorted((
        {
            "first_position_index": a.index,
            "second_position_index": b.index,
            "gap_s": (b.camera_start_ms - a.camera_end_ms) / 1000,
        }
        for a, b in neighbors
    ), key=lambda pair: -pair["gap_s"])
    return {
        "camera_timestamp_role": "Camera burst chronology only; no per-detection time alignment",
        "position_indices_follow_camera_starts": [row.index for row in by_time] == indices and len(set(stamps)) == len(stamps),
        "camera_start_order_as_position_indices": [row.index for row in by_time],
        "position_order_conflicts_with_camera_order": sum(a > b for a, b in combinations(stamps, 2)),
        "camera_start_ties": sum(a == b for a, b in combinations(stamps, 2)),
        "camera_utc_date_counts": dict(sorted(day_counts.items())),
        "camera_start_span_s": (max(stamps) - min(stamps)) / 1000,
        "longest_gaps_between_camera_bursts": longest_gaps[:5],
        "median_adjacent_camera_geometry_change": {
            field: median(abs(getattr(b, field) - getattr(a, field)) for a, b in neighbors) for field in fields
        },
        "spearman_geometry_correlations": rank_correlations,
    }


def build_report(manifest: dict) -> dict:
    metadata = manifest["metadata"]
    axis = verified_json(metadata["calibration/axis_convention.json"])
    if not all(text in axis["published_frame"] for text in ("X forward", "Y left", "Z up", "radar-centered")):
        raise ValueError("Unexpected optical axis convention")
    rig = verified_json(metadata["calibration/radar_rig_markers.json"])
    markers = list(map(vector3, rig["radar_markers_xyz"]))
    if len(markers) != 4:
        raise ValueError("Expected four fixed radar rig markers")
    positions = read_positions(manifest)
    pairs = enumerate_pairs(positions)
    unrestricted = Panel(maximum_range_m=.30, minimum_azimuth_deg=20)
    elevation_matched = replace(unrestricted, maximum_elevation_deg=5)
    angle_unrestricted = panel_summary(positions, pairs, unrestricted)
    angle_elevation_matched = panel_summary(positions, pairs, elevation_matched)
    enforce_elevation = angle_elevation_matched["pair_count"] >= MIN_ELEVATION_MATCHED_PAIRS
    primary = angle_elevation_matched if enforce_elevation else angle_unrestricted
    primary_panel = elevation_matched if enforce_elevation else unrestricted
    elevation_sensitivity = angle_unrestricted if enforce_elevation else angle_elevation_matched
    same_date_pairs = [pair for pair in pairs if shares_camera_utc_date(pair)]
    return {
        "schema_version": 1,
        "release": manifest["dataset"],
        "release_revision": manifest["revision"],
        "placement_count": len(positions),
        "session": "Single fixed-rig capture session as published",
        "reference_axis_convention": axis,
        "reference_coordinate_calculation": "Range = XYZ norm; azimuth = atan2(y,x); elevation = atan2(z,hypot(x,y))",
        "radar_rig_marker_max_radius_m": max(dist((0, 0, 0), row) for row in markers),
        "pose_origin_caveat": "Optical target centroid and radar scattering center need not coincide",
        "optical_incomplete_marker_slots": [row.slot for row in positions if row.available_markers < 4],
        "pair_order": "Published Position_XX index low to high; signed deltas are second minus first",
        "pair_optimization": (
            "No position reuse within each panel; maximize cardinality then minimize total absolute nuisance "
            "rounded per edge to 1e-9 m or degree; break ties by the lexicographically earliest edges by position index"
        ),
        "maximum_elevation_delta_enforced_for_primary": enforce_elevation,
        "minimum_pair_count_to_enforce_elevation": MIN_ELEVATION_MATCHED_PAIRS,
        "elevation_unrestricted_primary_candidate_count": angle_unrestricted["candidate_count"],
        "elevation_unrestricted_primary_pair_count": angle_unrestricted["pair_count"],
        "elevation_matched_primary_candidate_count": angle_elevation_matched["candidate_count"],
        "elevation_matched_primary_pair_count": angle_elevation_matched["pair_count"],
        "position_side_counts": dict(sorted(Counter(side(row.azimuth_deg) for row in positions).items())),
        "position_order_confounding": describe_order(positions),
        "positions": {row.slot: row.public_fields() for row in positions},
        "primary": primary,
        "elevation_sensitivity": elevation_sensitivity,
        "date_sensitivity": {
            "same_camera_utc_date_required": True,
            **panel_summary(positions, same_date_pairs, primary_panel),
        },
        "range_control": panel_summary(positions, pairs, Panel(
            minimum_range_m=1.2, maximum_azimuth_deg=5, maximum_elevation_deg=5,
            nuisance="delta_azimuth_deg",
        )),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=OUT / "acquisition.json")
    parser.add_argument("--output", type=Path, default=OUT / "reference_screen.json")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    report = build_report(manifest)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
