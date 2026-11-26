"""Freeze same-day EdgeRadar pairs using only published physical references."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import correlation, median

import networkx as nx
from scipy.stats import rankdata


@dataclass(frozen=True)
class Reference:
    clip_id: str
    session_id: str
    day: str
    timestamp: str
    second: int
    range_band: str
    range_mm: int | None

    def public_fields(self) -> dict:
        return {
            "session_id": self.session_id,
            "day": self.day,
            "publication_session_timestamp": self.timestamp,
            "seconds_since_midnight": self.second,
            "range_band": self.range_band,
            "target_range_m": self.range_mm / 1000 if self.range_mm is not None else None,
        }


def first_clips(manifest: dict) -> tuple[list[Reference], Reference]:
    references = []
    for clip_id, row in manifest["references"].items():
        if row["clip_index"] != 1:
            continue
        timestamp = row["publication_session_timestamp"]
        date_time = datetime.strptime(timestamp, "%m%d-%H%M%S")
        if row["day"] != date_time.strftime("%m%d"):
            raise ValueError(f"Inconsistent acquisition date for {clip_id}")
        seconds = date_time.hour * 3600 + date_time.minute * 60 + date_time.second
        raw_range = row["target_range_m"]
        if (raw_range is None) != row["is_empty"]:
            raise ValueError(f"Inconsistent physical reference for {clip_id}")
        range_mm = None
        if raw_range is not None:
            millimeters = Decimal(str(raw_range)) * 1000
            if millimeters != millimeters.to_integral_value() or millimeters <= 0:
                raise ValueError(f"Expected positive physical reference in whole mm for {clip_id}")
            range_mm = int(millimeters)
        references.append(
            Reference(clip_id, row["session_id"], row["day"], timestamp, seconds,
                      row["range_band"], range_mm)
        )

    counts = Counter(row.session_id for row in references)
    if any(count != 1 for count in counts.values()):
        raise ValueError("More than one first clip for a session")
    targets = [row for row in references if row.range_mm is not None]
    empty = [row for row in references if row.range_mm is None]
    if len(targets) != 60 or len(empty) != 1:
        raise ValueError("Expected 60 target sessions and one empty session")
    if {row.day for row in targets} != {"0317", "0318"}:
        raise ValueError("Expected target sessions from both release dates")
    bands = Counter(row.range_band for row in targets)
    if len(bands) != 5 or any(count != 12 for count in bands.values()):
        raise ValueError("Expected 12 target sessions in each of the five release bands")
    return sorted(targets, key=lambda row: (row.timestamp, row.clip_id)), empty[0]


def pair_record(earlier: Reference, later: Reference, pair_id: str) -> dict:
    delta_mm = later.range_mm - earlier.range_mm
    return {
        "pair_id": pair_id,
        "day": earlier.day,
        "earlier_clip_id": earlier.clip_id,
        "later_clip_id": later.clip_id,
        "earlier_timestamp": earlier.timestamp,
        "later_timestamp": later.timestamp,
        "earlier_range_m": earlier.range_mm / 1000,
        "later_range_m": later.range_mm / 1000,
        "earlier_range_band": earlier.range_band,
        "later_range_band": later.range_band,
        "delta_m": delta_mm / 1000,
        "absolute_gap_m": abs(delta_mm) / 1000,
        "time_gap_s": later.second - earlier.second,
        "later_is_farther": delta_mm > 0,
    }


def count_matrix(rows: list[tuple[Reference, Reference]], bands: list[str]) -> dict:
    # Rows and columns are the earlier and later bands, respectively.
    counts = Counter((earlier.range_band, later.range_band) for earlier, later in rows)
    return {first: {second: counts[first, second] for second in bands} for first in bands}


def summarize_reference_group(targets: list[Reference]) -> dict:
    seconds = [row.second for row in targets]
    ranges = [row.range_mm for row in targets]
    chronological = [(a, b) for a, b in combinations(targets, 2) if a.second < b.second]
    directions = Counter(
        "farther" if b.range_mm > a.range_mm else "nearer" if b.range_mm < a.range_mm else "equal"
        for a, b in chronological
    )
    return {
        "target_session_count": len(targets),
        "target_session_count_by_band": dict(sorted(Counter(row.range_band for row in targets).items())),
        "first_timestamp": targets[0].timestamp,
        "last_timestamp": targets[-1].timestamp,
        "pearson_time_vs_range": correlation(seconds, ranges) if len(set(seconds)) > 1 and len(set(ranges)) > 1 else None,
        "spearman_time_vs_range": (
            correlation(rankdata(seconds), rankdata(ranges))
            if len(set(seconds)) > 1 and len(set(ranges)) > 1 else None
        ),
        "all_strictly_chronological_pair_direction_counts": {
            key: directions[key] for key in ("farther", "nearer", "equal")
        },
    }


def match_group(
    targets: list[Reference], minimum_gap_mm: int, bands: list[str], pair_prefix: str,
) -> tuple[list[dict], dict]:
    all_pairs = list(combinations(targets, 2))
    eligible = [
        (a, b) for a, b in all_pairs
        if a.second < b.second and abs(b.range_mm - a.range_mm) >= minimum_gap_mm
    ]
    canonical_indices = {row.clip_id: index for index, row in enumerate(targets)}
    graph = nx.Graph()
    graph.add_nodes_from(range(len(targets)))
    time_weight = 1 << len(eligible)
    # The sum of all canonical tie bits is less than one second's weight.
    # Blossom first maximizes pair count, then the integer weight chooses minimum
    # total time gap and, on a tie, the lexicographically earliest set of edges.
    for edge_index, (earlier, later) in enumerate(eligible):
        tie_bit = 1 << (len(eligible) - 1 - edge_index)
        score = -(later.second - earlier.second) * time_weight + tie_bit
        graph.add_edge(canonical_indices[earlier.clip_id], canonical_indices[later.clip_id], weight=score)

    matches = nx.max_weight_matching(graph, maxcardinality=True)
    selected = [(targets[a], targets[b]) for a, b in sorted(tuple(sorted(edge)) for edge in matches)]
    pairs = [pair_record(a, b, f"{pair_prefix}-{i:02d}") for i, (a, b) in enumerate(selected, 1)]
    chosen_clips = {row.clip_id for edge in selected for row in edge}
    later_farther = sum(row["later_is_farther"] for row in pairs)
    later_nearer = len(pairs) - later_farther
    time_gaps = [row["time_gap_s"] for row in pairs]
    return pairs, {
        "possible_pair_count": len(all_pairs),
        "excluded_same_timestamp_count": sum(a.second == b.second for a, b in all_pairs),
        "eligible_pair_count": len(eligible),
        "selected_pair_count": len(pairs),
        "total_selected_time_gap_s": sum(time_gaps),
        "median_selected_time_gap_s": median(time_gaps) if time_gaps else None,
        "max_selected_time_gap_s": max(time_gaps) if time_gaps else None,
        "later_farther_count": later_farther,
        "later_nearer_count": later_nearer,
        "always_predict_later_farther_accuracy": later_farther / len(pairs) if pairs else None,
        "best_constant_chronology_accuracy": max(later_farther, later_nearer) / len(pairs) if pairs else None,
        "unpaired_target_clip_ids": [row.clip_id for row in targets if row.clip_id not in chosen_clips],
        "possible_matrix_by_earlier_and_later_range_band": count_matrix(all_pairs, bands),
        "eligible_matrix_by_earlier_and_later_range_band": count_matrix(eligible, bands),
        "selected_matrix_by_earlier_and_later_range_band": count_matrix(selected, bands),
    }


def screen_threshold(by_day: dict[str, list[Reference]], minimum_gap_mm: int, bands: list[str]) -> dict:
    pairs = []
    per_day = {}
    for day, targets in by_day.items():
        matched, per_day[day] = match_group(targets, minimum_gap_mm, bands, day)
        pairs.extend(matched)
    return {
        "minimum_gap_m": minimum_gap_mm / 1000,
        "selected_pair_count": len(pairs),
        "later_farther_count": sum(row["later_is_farther"] for row in pairs),
        "later_nearer_count": sum(not row["later_is_farther"] for row in pairs),
        "has_at_least_20_total_and_6_per_day": (
            len(pairs) >= 20 and all(data["selected_pair_count"] >= 6 for data in per_day.values())
        ),
        "per_day": per_day,
        "pairs": pairs,
    }


def screen_within_bands(by_day: dict[str, list[Reference]], bands: list[str]) -> dict:
    pairs = []
    per_day_and_band = {}
    minimum_gap_mm = 60
    for day, targets in by_day.items():
        per_day_and_band[day] = {}
        for band in bands:
            group = [row for row in targets if row.range_band == band]
            if not group:
                continue
            matched, counts = match_group(group, minimum_gap_mm, [band], f"{day}-{band}")
            pairs.extend(matched)
            per_day_and_band[day][band] = {**summarize_reference_group(group), **counts}
    matched_bands = {row["earlier_range_band"] for row in pairs}
    farther = sum(row["later_is_farther"] for row in pairs)
    nearer = len(pairs) - farther
    return {
        "minimum_gap_m": minimum_gap_mm / 1000,
        "restriction": "Both members share their published date and release range band",
        "selected_pair_count": len(pairs),
        "later_farther_count": farther,
        "later_nearer_count": nearer,
        "distinct_bands": len(matched_bands),
        "matched_bands": [band for band in bands if band in matched_bands],
        "has_at_least_4_bands_6_farther_and_6_nearer": len(matched_bands) >= 4 and min(farther, nearer) >= 6,
        "per_day_and_band": per_day_and_band,
        "pairs": pairs,
    }


def build_report(manifest: dict) -> dict:
    targets, empty = first_clips(manifest)
    by_day = {day: [row for row in targets if row.day == day] for day in sorted({row.day for row in targets})}
    bands = sorted({row.range_band for row in targets}, key=lambda band: float(band.split("-", 1)[0]))
    target_fields = {row.clip_id: row.public_fields() for row in targets}
    empty_fields = {empty.clip_id: empty.public_fields()}
    reference_text = json.dumps([target_fields, empty_fields], sort_keys=True, separators=(",", ":"))
    return {
        "schema_version": 1,
        "release": manifest["repository"],
        "release_commit": manifest["commit"],
        "first_clip_reference_sha256": sha256(reference_text.encode()).hexdigest(),
        "reference_units": "Author physical distance, released to 0.001 m",
        "author_distance_measurement_uncertainty_m": 0.025,
        "calendar_date_format": "MMDD as published",
        "pair_direction": "Ordered by the published recording timestamp; signed delta equals later minus earlier",
        "pair_selection": (
            "First clip per session; within date and distinct timestamps; exact integer-millimeter cutoff; "
            "maximum cardinality, then minimum sum of integer-second time gaps, then lexicographically "
            "earliest edge set ordered by timestamp and opaque clip ID"
        ),
        "target_count": len(targets),
        "targets": target_fields,
        "empty_reference": empty_fields,
        "time_range_confounding": {day: summarize_reference_group(rows) for day, rows in by_day.items()},
        "primary": screen_threshold(by_day, 225, bands),
        "diagnostic": screen_threshold(by_day, 375, bands),
        "within_band": screen_within_bands(by_day, bands),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("results/physical_cycles/43/acquisition.json"))
    parser.add_argument("--output", type=Path, default=Path("results/physical_cycles/43/reference_screen.json"))
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    report = build_report(manifest)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
