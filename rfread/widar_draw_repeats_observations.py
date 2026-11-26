"""Build the unused Room 3 Draw-O repeats and check support against round 18."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from .widar_draw_rooms_observations import ANALYSIS_WINDOWS, CAPTURES, extract_capture
from .widar_holdout import paired_cohort
from .widar_observations import RAW, RESULTS


ROUND = RESULTS / "19"
PEOPLE = (7, 8, 9)
CAPTURE = dict(CAPTURES[2], name="room3_repeat34", people=PEOPLE, repetitions=(3, 4))


def paired_support(data):
    first = data["valid"][:, :, :ANALYSIS_WINDOWS]
    indices, _, _ = paired_cohort(dict(data, valid=first))
    indices = indices[np.isin(data["subject"][indices], PEOPLE)]
    columns = [data[name][indices].tolist() for name in ("subject", "position", "orientation")]
    counts = Counter(zip(*columns))
    if set(counts.values()) != {2}:
        raise ValueError("Expected two complete recordings for each selected condition")
    return set(counts), indices


def compare(recent, previous):
    for name in ("freq_hz", "centers_s", "receiver_xy_m", "transmitter_xy_m", "receiver_id"):
        np.testing.assert_array_equal(recent[name], previous[name], err_msg=name)
    prior_persons = np.isin(previous["subject"], PEOPLE)
    for cache, people in ((recent, np.ones(len(recent["subject"]), bool)), (previous, prior_persons)):
        for key, expected in (("room", 3), ("gesture", 5), ("session", "20181211")):
            if not np.all(cache[key][people] == expected):
                raise ValueError(f"Unexpected room, gesture, or date: {key}")
    if set(previous["repetition"][prior_persons]) != {1, 2} or set(recent["repetition"]) != {3, 4}:
        raise ValueError("Unexpected repeats for the two observation groups")
    if set(recent["subject"]) != set(PEOPLE):
        raise ValueError("New observations do not cover the selected three users")
    if np.intersect1d(recent["event_id"], previous["event_id"]).size:
        raise ValueError("One recorded event appears in both observation groups")

    old_groups, old_rows = paired_support(previous)
    new_groups, new_rows = paired_support(recent)
    common = old_groups & new_groups
    return {
        "prior_paired_events": len(old_rows),
        "new_paired_events": len(new_rows),
        "prior_matched_groups": len(old_groups),
        "new_matched_groups": len(new_groups),
        "common_groups": len(common),
        "common_paired_events_per_batch": 2 * len(common),
        "common_groups_by_subject": {
            str(p): sum(group[0] == p for group in common) for p in PEOPLE
        },
        "common_subject_position_orientation": sorted(common),
        "prior_only_groups": sorted(old_groups - new_groups),
        "new_only_groups": sorted(new_groups - old_groups),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=RAW.parent / "CSI")
    parser.add_argument("--prior", type=Path, default=RESULTS / "18" / "room3drawo.npz")
    parser.add_argument("--out", type=Path, default=ROUND)
    parser.add_argument("--protocol", type=Path, default=ROUND / "observations_protocol.md")
    parser.add_argument("--digest", type=Path, default=ROUND / "observations_protocol.sha256")
    args = parser.parse_args()
    protocol = hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    if protocol != args.digest.read_text(encoding="ascii").strip():
        raise ValueError("Observation protocol no longer matches its locked digest")
    cache, audit = extract_capture(args.archives, CAPTURE)
    with np.load(args.prior, allow_pickle=False) as prior:
        coverage = compare(cache, {name: prior[name] for name in prior.files})

    args.out.mkdir(parents=True, exist_ok=True)
    name = CAPTURE["name"]
    np.savez_compressed(args.out / f"{name}.npz", **cache)
    audit["protocol_sha256"] = protocol
    audit_name = f"{name}_audit.json"
    (args.out / audit_name).write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    summary = {
        **{key: value for key, value in audit.items() if key != "source_members"},
        "source_member_audit": audit_name,
        "analysis_n_windows": ANALYSIS_WINDOWS,
        "prior_cache_sha256": hashlib.sha256(args.prior.read_bytes()).hexdigest(),
        "disjoint_recorded_events": True,
        "cross_batch_coverage": coverage,
    }
    (args.out / "observations_qa.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{coverage['new_paired_events']} new paired events and {coverage['common_groups']} groups "
          f"shared with round 18, saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
