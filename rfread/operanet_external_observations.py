"""Build the unscored OPERAnet recording set and audit reuse with round 20."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .operanet_acquire import DEFAULT_DATA, COLLECTION
from .operanet_observations import EXPERIMENTS as ROUND20_EXPERIMENTS
from .operanet_observations import (
    CAMERAS, FREQ_HZ, METADATA_COLS, PWR_COLS, ROOT,
    load_experiment, markers, metadata, read_mat, scalar_string, sha256_file,
)


ROUND = ROOT / "results" / "physical_cycles" / "21"
PRIOR = ROUND.parent / "20"
EXPERIMENTS = (*range(2, 18), *range(20, 28))
SIGNALS = ("pwr_all", "pwr_rx2", "pwr_rx3", "pwr_rx4", "kinect1", "kinect2")
MODALITIES = ("pwr", "kinect")
MIXED_KINECT_ROWS = {9: (852, 2446), 10: (2976, 0)}


def source_pairs(manifest, selected):
    info = json.loads(manifest.read_text(encoding="utf-8"))
    if info["collection"] != COLLECTION or set(info["experiments_requested"]) != set(selected):
        raise ValueError(f"Unexpected OPERAnet manifest scope in {manifest}.")
    files = {}
    for modality in MODALITIES:
        for member in info["archives"][modality]["members"]:
            number = member["experiment"]
            key = (number, modality)
            if key in files or number not in selected:
                raise ValueError(f"Unexpected or duplicated {modality} source file: {member['member']}.")
            files[key] = member
    return files


def fingerprints(values):
    """Hash exact complete float64 rows, omitting nonfinite and all-zero placeholders."""
    rows = np.ascontiguousarray(values.reshape(len(values), -1), dtype="<f8")
    usable = np.isfinite(rows).all(axis=1) & (rows != 0).any(axis=1)
    signature = np.empty(len(rows), dtype="S16")
    signature[:] = b""
    signature[usable] = [
        hashlib.blake2b(memoryview(rows[i]).cast("B"), digest_size=16).digest()
        for i in np.flatnonzero(usable)
    ]
    return signature


def read_external_kinect(path, variable, exp):
    if exp not in MIXED_KINECT_ROWS:
        return read_mat(path, variable, exp)
    mat = loadmat(path, variable_names=[variable, "__function_workspace__"])
    cells = mat[variable]
    labelled, unlabelled = MIXED_KINECT_ROWS[exp]
    if cells.shape != (labelled + unlabelled, 7):
        raise ValueError(f"Unexpected mixed-heading member shape: {path}")
    if tuple(scalar_string(cell) for cell in cells[0, 5:]) != CAMERAS:
        raise ValueError(f"Camera identities cannot be verified in {path}.")
    if not all(isinstance(cell, np.ndarray) and cell.size == 0 for cell in cells[labelled:, :5].flat):
        raise ValueError(f"Expected all five labels to be absent in the tail of {path}.")
    names = [*METADATA_COLS, *CAMERAS]
    data = cells[:labelled]
    meta = metadata(data, mat["__function_workspace__"].tobytes(), exp)
    meta["source_row_audit"] = {
        "mixed_header_row": 0,
        "published_rows": len(cells),
        "rows_with_verified_metadata": labelled,
        "unlabelled_tail_rows_excluded_from_alignment": unlabelled,
        "first_row_valid_markers": False,
    }
    if unlabelled:
        meta["unlabelled_camera_rows"], _ = markers(cells[labelled:], names)
    return data, names, meta


def capture_evidence(amplitude, cameras, pwr, kinect):
    if "unlabelled_camera_rows" in kinect:
        cameras = tuple(np.concatenate((head, tail)) for head, tail in zip(cameras, kinect["unlabelled_camera_rows"]))
    return {
        "person": pwr["person"],
        "room": pwr["room"],
        "clocks": {name: table["time_ms"] for name, table in zip(MODALITIES, (pwr, kinect))},
        "activities": {name: table["activity"] for name, table in zip(MODALITIES, (pwr, kinect))},
        "fingerprints": dict(zip(SIGNALS, [fingerprints(x) for x in (
            amplitude, amplitude[:, 0], amplitude[:, 1], amplitude[:, 2], *cameras,
        )])),
    }


def prepare(files, numbers, *, keep_arrays):
    evidence, data, audits, exclusions = {}, [], [], []
    for number in numbers:
        members = {modality: files.get((number, modality)) for modality in MODALITIES}
        missing = [name for name, val in members.items() if not val or "path" not in val]
        if missing:
            exclusions.append({"experiment": number, "missing_members": missing})
            continue
        paths = {name: Path(m["path"]) for name, m in members.items()}
        absent_paths = [str(path) for path in paths.values() if not path.is_file()]
        if absent_paths:
            exclusions.append({"experiment": number, "missing_paths": absent_paths})
            continue
        callback = lambda pwr, kinect, pmeta, kmeta: evidence.update({
            number: capture_evidence(pwr, kinect, pmeta, kmeta),
        })
        rows, audit = load_experiment(paths, number, inspect_raw=callback, read_kinect=read_external_kinect)
        for name, path in paths.items():
            if audit["source_sha256"][name] != members[name]["sha256"] or path.stat().st_size != members[name]["bytes"]:
                raise ValueError(f"Extracted MAT fails the CRC-verified archive manifest: {path}.")
        camera = audit["paired_finite_marker_rows_by_camera"]
        print(f"exp{number:03}: {len(rows['time_s'])} rows; person {audit['person']}, room {audit['room']}; "
              f"valid camera rows {camera}", flush=True)
        audits.append(audit)
        if not any(camera):
            exclusions.append({"experiment": number, "reason": "No usable Kinect rows after alignment"})
        elif keep_arrays:
            data.append(rows)
    return evidence, data, audits, exclusions


def clock_overlap(new, old):
    """Compare the released clocks without equating times from undocumented dates."""
    comparisons = []
    for new_number, new_row in new.items():
        for old_number, old_row in old.items():
            for modality in MODALITIES:
                lhs, rhs = new_row["clocks"][modality], old_row["clocks"][modality]
                lo = int(max(lhs.min(), rhs.min()))
                hi = int(min(lhs.max(), rhs.max()))
                if lo > hi:
                    continue
                lkeys = set(zip(lhs.tolist(), new_row["activities"][modality].tolist()))
                rkeys = set(zip(rhs.tolist(), old_row["activities"][modality].tolist()))
                comparisons.append({
                    "new_experiment": new_number, "round20_experiment": old_number, "modality": modality,
                    "same_person": new_row["person"] == old_row["person"],
                    "same_room": new_row["room"] == old_row["room"],
                    "clock_overlap_start_ms": lo, "clock_overlap_stop_ms": hi,
                    "clock_overlap_span_ms": hi - lo,
                    "identical_millisecond_count": int(np.intersect1d(lhs, rhs).size),
                    "identical_millisecond_activity_count": len(lkeys & rkeys),
                })
    return comparisons


def duplication(new, old, stream):
    """Find exact shared rows and consecutive copied spans in either capture order."""
    old_index = defaultdict(list)
    old_valid = 0
    for experiment, rows in old.items():
        for i, key in enumerate(rows["fingerprints"][stream]):
            if key:
                old_index[bytes(key)].append((experiment, i))
                old_valid += 1

    pairs, new_with_duplicate, new_valid = 0, 0, 0
    n_longest, longest = 0, None
    by_experiment_pair = defaultdict(int)
    for experiment, rows in new.items():
        active = {}
        for i, key in enumerate(rows["fingerprints"][stream]):
            if not key:
                active = {}
                continue
            new_valid += 1
            matches = old_index.get(bytes(key), ())
            new_with_duplicate += bool(matches)
            pairs += len(matches)
            next_active = {}
            for other_experiment, j in matches:
                by_experiment_pair[experiment, other_experiment] += 1
                span = active.get((other_experiment, j - 1), 0) + 1
                next_active[other_experiment, j] = span
                if span > n_longest:
                    n_longest = span
                    longest = {
                        "new_experiment": experiment, "round20_experiment": other_experiment,
                        "new_source_row": i + 1 - span, "round20_source_row": j + 1 - span,
                        "contiguous_rows": span,
                    }
            active = next_active
    return {
        "new_valid_rows": new_valid, "round20_valid_rows": old_valid,
        "new_rows_with_exact_match": new_with_duplicate,
        "total_cross_batch_exact_matches": pairs, "longest_reused_consecutive_rows": n_longest,
        "longest_run": longest,
        "row_matches_by_experiment_pair": [
            {"new": pair[0], "round20": pair[1], "exact_row_pairs": count,
             "same_person": new[pair[0]]["person"] == old[pair[1]]["person"]}
            for pair, count in sorted(by_experiment_pair.items())
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROUND / "operanet_acquisition.json")
    parser.add_argument("--prior-manifest", type=Path, default=PRIOR / "operanet_acquisition.json")
    parser.add_argument("--out", type=Path, default=ROUND)
    parser.add_argument("--protocol", type=Path, default=ROUND / "observations_protocol.md")
    parser.add_argument("--digest", type=Path, default=ROUND / "observations_protocol.sha256")
    parser.add_argument("--decode-addendum", type=Path, default=ROUND / "observations_decode_addendum.md")
    parser.add_argument("--decode-digest", type=Path, default=ROUND / "observations_decode_addendum.sha256")
    args = parser.parse_args()
    protocol = sha256_file(args.protocol)
    if protocol != args.digest.read_text(encoding="ascii").strip():
        raise ValueError("Observation protocol no longer matches its locked digest")
    addendum = sha256_file(args.decode_addendum)
    if addendum != args.decode_digest.read_text(encoding="ascii").strip():
        raise ValueError("Kinect decode addendum no longer matches its locked digest")

    raw, prior_raw = source_pairs(args.manifest, EXPERIMENTS), source_pairs(args.prior_manifest, ROUND20_EXPERIMENTS)
    new, collected, audits, excluded = prepare(raw, EXPERIMENTS, keep_arrays=True)
    old, _, prior_audits, prior_excluded = prepare(prior_raw, ROUND20_EXPERIMENTS, keep_arrays=False)
    if not collected:
        raise ValueError(f"No aligned optical data in the nominated {DEFAULT_DATA.name} files")
    if set(new) & set(old):
        raise ValueError("Formal and unscored cohorts share an experiment ID")
    cache = {name: np.concatenate([row[name] for row in collected]) for name in collected[0]}
    cache["freq_hz"] = FREQ_HZ
    identical = []
    for candidate in audits:
        for previous in prior_audits:
            for modality in MODALITIES:
                if candidate["source_sha256"][modality] == previous["source_sha256"][modality]:
                    identical.append({"modality": modality, "new_experiment": candidate["experiment"],
                                      "round20_experiment": previous["experiment"]})
    new_people = sorted({row["person"] for row in new.values()})
    old_people = sorted({row["person"] for row in old.values()})
    if set(cache["room"]) != {1}:
        raise ValueError("A nominated external observation belongs to a different room")

    summary = {
        "protocol_sha256": protocol, "requested_experiments": list(EXPERIMENTS),
        "decode_addendum_sha256": addendum,
        "acquisition_manifest_sha256": sha256_file(args.manifest),
        "prior_acquisition_manifest_sha256": sha256_file(args.prior_manifest),
        "cached_rows": len(cache["time_s"]), "experiments": audits, "excluded_experiments": excluded,
        "prior_excluded_experiments": prior_excluded,
        "frequency_axis_hz": FREQ_HZ.tolist(), "rms_bands_hz": [[5, 60], [5, 45]],
        "pwr_channel_mapping": dict(zip(PWR_COLS, ("rx2", "rx3", "rx4"))),
        "source_clock_and_copy_audit": {
            "new_people": new_people, "round20_people": old_people,
            "shared_people": sorted(set(new_people) & set(old_people)),
            "whole_file_sha256_matches": identical, "time_of_day_overlaps": clock_overlap(new, old),
            "time_note": "Published local HH:MM:SS.mmm; no verified calendar date. Clock overlap alone is ambiguous.",
            "row_fingerprint_definition": "Exact finite, nonzero float64 source rows, before time alignment.",
            "unlabelled_tail_note": "exp009 tail included in Kinect fingerprints only, without clock or labels.",
            "exact_copy_by_signal": {name: duplication(new, old, name) for name in SIGNALS},
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "observations.npz", **cache)
    (args.out / "observations_qa.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(cache['time_s'])} unscored rows from {len(np.unique(cache['experiment']))} experiments.", flush=True)


if __name__ == "__main__":
    main()
