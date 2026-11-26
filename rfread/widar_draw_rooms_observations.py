"""Build date-verified horizontal Draw-O caches directly from official Widar ZIP members."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import Path as ZipPath, ZipFile

import numpy as np

from .widar_holdout import paired_cohort
from .widar_observations import (
    CENTERS_MS, FREQ_HZ, N_RX, RAW, RECEIVERS, REPETITIONS, RESULTS, TRANSMITTER,
    event_specs, link_observations,
)


ROUND = RESULTS / "18"
TARGET_GESTURE = 5
ANALYSIS_WINDOWS = 4
CAPTURES = (
    {
        "name": "room1drawo_bridge", "room": 1, "date": "20181121", "people": (3,), "source_gesture": 2,
        "archive": "20181121/user3.zip", "flat_layout": True,
    },
    {
        "name": "room2drawo_bridge", "room": 2, "date": "20181205", "people": (3,), "source_gesture": 2,
        "archive": "20181205.zip", "flat_layout": False,
    },
    {
        "name": "room3drawo", "room": 3, "date": "20181211", "people": (3, 7, 8, 9), "source_gesture": 5,
        "archive": "20181211.zip", "flat_layout": False,
    },
)


def member_index(archive, specs):
    expected = {path.as_posix() for _, paths in specs for path in paths}
    selected = {}
    for member in archive.infolist():
        if member.filename not in expected:
            continue
        if member.filename in selected:
            raise ValueError(f"Duplicate member {member.filename} in {archive.filename}")
        selected[member.filename] = member
    return selected, sorted(expected.difference(selected))


def extract_capture(archive_root, capture):
    people = tuple((capture["date"], person) for person in capture["people"])
    specs = list(event_specs(Path(), people, repetitions=capture.get("repetitions", REPETITIONS),
                            gestures=(capture["source_gesture"],), flat_layout=capture["flat_layout"]))
    archive_path = archive_root / capture["archive"]
    events, audits, rejected = [], [], []
    with ZipFile(archive_path) as archive:
        by_name, missing = member_index(archive, specs)
        for metadata, paths in specs:
            absent = [path.as_posix() for path in paths if path.as_posix() in missing]
            if absent:
                rejected.append({"event_id": metadata["event_id"], "missing_members": absent})
                continue
            obs, records = [], []
            for path in paths:
                path_name = path.as_posix()
                member = by_name[path_name]
                if member.file_size <= 0:
                    raise ValueError(f"Empty official archive member: {path_name}")
                provenance = {
                    "zip_name": capture["archive"], "member": path_name,
                    "uncompressed_bytes": member.file_size, "crc32": f"{member.CRC:08x}",
                }
                link, audit = link_observations(ZipPath(archive, at=path_name), provenance)
                obs.append(link)
                records.append(audit)
            values = {key: np.stack([item[key] for item in obs]) for key in obs[0]}
            metadata.update({
                "gesture": TARGET_GESTURE,
                "archive_gesture": capture["source_gesture"],
                "room": capture["room"],
            })
            events.append(metadata | values)
            audits.append({"event_id": metadata["event_id"], "receivers": records})
            if len(events) % 20 == 0:
                print(f"{capture['name']}: decoded {len(events)}/{len(specs)} events", flush=True)
    if not events:
        raise ValueError(f"No complete official events for {capture['name']}")

    cache = {key: np.stack([event[key] for event in events]) for key in events[0]}
    cache.update({
        "centers_s": CENTERS_MS / 1000,
        "freq_hz": FREQ_HZ,
        "transmitter_xy_m": TRANSMITTER,
        "receiver_xy_m": RECEIVERS,
        "receiver_id": np.arange(1, N_RX + 1),
        "geometry_nominal_only": np.array(True),
        "analysis_n_windows": np.array(ANALYSIS_WINDOWS),
    })
    first = cache["valid"][:, :, :ANALYSIS_WINDOWS]
    matched, _, groups = paired_cohort(dict(cache, valid=first))
    complete = first.all(axis=(1, 2))
    counts = {
        str(subject): {
            "decoded_events": int((cache["subject"] == subject).sum()),
            "first_four_valid_events": int((complete & (cache["subject"] == subject)).sum()),
            "paired_events": int((cache["subject"][matched] == subject).sum()),
        }
        for subject in capture["people"]
    }
    audit = {
        "capture": capture,
        "archive_root": str(archive_root),
        "archive_size_bytes": archive_path.stat().st_size,
        "candidate_events": len(specs),
        "decoded_events": len(events),
        "rejected_events": rejected,
        "source_members": audits,
        "archive_members_length_and_crc32_verified": sum(len(event["receivers"]) for event in audits),
        "valid_receiver_windows_all_five": int(cache["valid"].sum()),
        "valid_receiver_windows_by_center": cache["valid"].sum(axis=(0, 1)).tolist(),
        "valid_receiver_windows_first_four": int(first.sum()),
        "first_four_receiver_windows": first.size,
        "first_four_valid_events": int(complete.sum()),
        "first_four_paired_events": len(matched),
        "first_four_paired_groups": len(np.unique(groups)),
        "first_four_coverage_by_subject": counts,
        "geometry_source": "official nominal deployment, not independently verified per room and date",
        "alignment": "receiver-specific relative first packet, no externally calibrated absolute time",
    }
    return cache, audit


def room_support(data, person):
    complete = data["valid"][:, :, :ANALYSIS_WINDOWS].all(axis=(1, 2))
    take = complete & (data["subject"] == person)
    return set(zip(data["position"][take].tolist(), data["orientation"][take].tolist(),
                   data["repetition"][take].tolist()))


def common_bridge(caches):
    available = {name: room_support(cache, 3) for name, cache in caches.items()}
    shared = set.intersection(*available.values())
    repetitions = Counter(key[:2] for key in shared)
    groups = sorted(key for key, count in repetitions.items() if count == 2)
    retained = sorted(key for key in shared if key[:2] in groups)
    return {
        "participant": 3,
        "first_four_available_keys_per_session": {name: sorted(keys) for name, keys in available.items()},
        "first_four_common_keys": sorted(shared),
        "first_four_common_paired_keys": retained,
        "first_four_common_paired_conditions": groups,
        "first_four_common_paired_events_per_session": len(retained),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=RAW.parent / "CSI")
    parser.add_argument("--out", type=Path, default=ROUND)
    parser.add_argument("--protocol", type=Path, default=ROUND / "observations_protocol.md")
    parser.add_argument("--digest", type=Path, default=ROUND / "observations_protocol.sha256")
    args = parser.parse_args()
    protocol = hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    if protocol != args.digest.read_text(encoding="ascii").strip():
        raise ValueError("Observation protocol no longer matches its locked digest")

    args.out.mkdir(parents=True, exist_ok=True)
    caches = {}
    summary = {"protocol_sha256": protocol, "analysis_n_windows": ANALYSIS_WINDOWS, "captures": {}}
    for capture in CAPTURES:
        data, audit = extract_capture(args.archives, capture)
        name = capture["name"]
        caches[name] = data
        np.savez_compressed(args.out / f"{name}.npz", **data)
        audit["protocol_sha256"] = protocol
        (args.out / f"{name}_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        summary["captures"][name] = {key: value for key, value in audit.items() if key != "source_members"}
    summary["bridge"] = common_bridge(caches)
    (args.out / "observations_qa.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(caches)} verified observation caches to {args.out}", flush=True)


if __name__ == "__main__":
    main()
