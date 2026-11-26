"""Replicate radar ego-motion on reference-selected validation sequences."""

import argparse
import json

import h5py
import numpy as np

from .operanet_observations import sha256_file
from .radarscenes_motion import (HELD_MODELS, SEQUENCES as PRIOR, WINDOW_US, boot, evaluate,
                                 load_json, member, select, windows, write_trials)
from .widar_fixed_term import RESULTS

OUT = RESULTS / "33"
CANDIDATES = (19, 24, 42, 48, 58, 63, 68, 73, 89, 93, 99, 107, 130, 135, 138, 147, 148, 155)


def setup():
    protocol = sha256_file(OUT / "protocol.md")
    if protocol != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol digest mismatch")
    acquisition = OUT / "acquisition.json"
    source = load_json(acquisition)
    if tuple(source["sequence_ids"]) != CANDIDATES:
        raise ValueError("Candidate archive does not match protocol")
    entries = source["members"]
    meta = load_json(member(entries["sequences"]))["sequences"]
    official = tuple(sorted(int(key.split("_")[1]) for key, v in meta.items()
                            if v["category"] == "validation" and v["length"] >= 80
                            and int(key.split("_")[1]) not in PRIOR))
    if official != CANDIDATES:
        raise ValueError("Official validation metadata does not reproduce candidate list")
    return protocol, sha256_file(acquisition), entries


def reference_coverage(path):
    """Read the independent vehicle reference fields, never radar_data."""
    with h5py.File(path) as hf:
        odom = hf["odometry"].fields(["timestamp", "vx", "yaw_rate"])[:]
    ticks = odom["timestamp"]
    if (np.diff(ticks) <= 0).any() or not all(np.isfinite(odom[key]).all() for key in ("vx", "yaw_rate")):
        raise ValueError(f"Invalid odometry in {path}")
    center = np.arange(ticks[0] + WINDOW_US//2, ticks[-1], WINDOW_US)
    right = np.searchsorted(ticks, center, side="right")
    eligible = ticks[right] - ticks[right-1] <= 200_000
    center = center[eligible]
    speed = np.interp(center, ticks, odom["vx"])
    yaw = np.interp(center, ticks, odom["yaw_rate"])
    return {"reference_centers": len(center), "longitudinal": int((abs(speed) >= .5).sum()),
            "positive_yaw": int((yaw >= .06).sum()), "negative_yaw": int((yaw <= -.06).sum())}


def freeze_selection(protocol, archive_hash, entries):
    coverage = {}
    for seq in CANDIDATES:
        record = reference_coverage(member(entries[str(seq)]))
        coverage[seq] = {"sha256": entries[str(seq)]["sha256"], **record}
    groups = {"speed": [seq for seq, c in coverage.items() if c["longitudinal"] >= 40],
              "turn": [seq for seq, c in coverage.items() if c["positive_yaw"] + c["negative_yaw"] >= 40]}
    selection = {"protocol_sha256": protocol, "acquisition_sha256": archive_hash,
                 "reference_counts": coverage, "selected": groups}
    path = OUT / "selection.json"
    serialized = json.dumps(selection, indent=2) + "\n"
    if path.is_file() and path.read_text(encoding="utf-8") != serialized:
        raise ValueError("Reference-only selection changed on rerun")
    path.write_text(serialized, encoding="utf-8")
    (OUT / "selection.sha256").write_text(sha256_file(path) + "\n", encoding="ascii")
    print("Frozen odometry-only selection:", groups, flush=True)


def held_radar_summary(files, cohort, group):
    """Sequence-level interval for unseen radial velocity, conditional on the reference motion."""
    scores = {}
    for seq in cohort:
        bank = files[seq]
        error = bank["held_radar_mae"]
        valid = np.isfinite(error).all(axis=(1, 2))
        if group == "turn":
            take = valid & select(bank, "turn")
        else:
            take = valid & select(bank, "speed") & (abs(bank["odom"][:, 0, 1]) < .015)
        scores[seq] = {"windows": int(take.sum())}
        if take.any():
            by_radar = error[take].mean(axis=0)
            scores[seq]["residual_mps"] = dict(zip(HELD_MODELS, by_radar.mean(axis=0).tolist()))
            scores[seq]["residual_by_radar_mps"] = by_radar.tolist()
    eligible = [s for s, row in scores.items() if row["windows"] >= 20]
    summary, gains, passed = {}, {}, False
    if eligible:
        draw = np.random.default_rng(32091).integers(len(eligible), size=(10000, len(eligible)))
        errors = {key: np.array([scores[s]["residual_mps"][key] for s in eligible]) for key in HELD_MODELS}
        summary = {key: boot(series, draw) for key, series in errors.items()}
        gains = {key: boot(series - errors["full"], draw) for key, series in errors.items() if key != "full"}
        passed = group == "turn" and len(eligible) >= 6 and min(gains[k][1] for k in ("speed_only", "angle_shuffle")) > 0
    return {"summary_mps": summary, "paired_mae_gain_mps": gains, "eligible_sequences": eligible,
            "scored_windows": sum(scores[s]["windows"] for s in eligible), "by_sequence": scores, "passed": passed}


def score(protocol, archive_hash, entries):
    selection_path = OUT / "selection.json"
    seal = sha256_file(selection_path)
    if seal != (OUT / "selection.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Odometry-only selection digest mismatch")
    selection = load_json(selection_path)
    if (selection["protocol_sha256"], selection["acquisition_sha256"]) != (protocol, archive_hash):
        raise ValueError("Selection was computed on different source inputs")
    cohorts = selection["selected"]
    sensors = load_json(member(entries["sensors"]))
    mount = np.zeros((5, 3))
    if {row["id"] for row in sensors.values()} != {1, 2, 3, 4}:
        raise ValueError("Four published radars are required")
    for row in sensors.values():
        mount[row["id"]] = [row["x"], row["y"], row["yaw"]]
    rng = np.random.default_rng(32019)
    quality, files = {}, {}
    for seq in sorted(set(cohorts["speed"] + cohorts["turn"])):
        if selection["reference_counts"][str(seq)]["sha256"] != entries[str(seq)]["sha256"]:
            raise ValueError(f"Selected sequence {seq} SHA mismatch")
        files[seq], quality[seq] = windows(member(entries[str(seq)]), mount, rng, audit_held_out=True)
        print(seq, quality[seq]["paired_windows"], flush=True)
    estimates = {key: evaluate({seq: files[seq] for seq in cohorts[key]}, key) for key in ("speed", "turn")}
    estimates.update({key: evaluate(files, key) for key in ("dynamic", "stationary")})
    ref_diffs = np.concatenate([abs(data["pose"] - data["odom"][:, 0]) for data in files.values()])
    held_radar = OUT / "held_radar.npz"
    groups = {f"{seq}_{key}": file[key] for seq, file in files.items()
              for key in ("held_radar_mae", "stamp", "odom", "paired")}
    np.savez_compressed(held_radar, methods=np.array(HELD_MODELS), **groups)
    result = {
        "protocol_sha256": protocol, "acquisition_sha256": archive_hash, "selection_sha256": seal,
        "windows_sha256": write_trials(files, OUT / "windows.csv"),
        "held_radar_sha256": sha256_file(held_radar), "input_quality": quality,
        "reference_consistency": {"windows": len(ref_diffs),
                                  "speed_yaw_median_difference": np.median(ref_diffs, axis=0).tolist(),
                                  "speed_yaw_p95_difference": np.quantile(ref_diffs, .95, axis=0).tolist()},
        "main": estimates,
        "held_radar": {group: held_radar_summary(files, cohorts[panel], group)
                       for group, panel in (("turn", "turn"), ("straight", "speed"))}
    }
    (OUT / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                      encoding="utf-8")
    for group in ("speed", "turn"):
        row = estimates[group]
        print(group, row["passed"], len(row["eligible_sequences"]), row["summary"].get("mae", {}).get("full"))
    print("held radar turn:", result["held_radar"]["turn"]["passed"],
          result["held_radar"]["turn"]["summary_mps"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select", action="store_true", help="freeze the cohort using only odometry")
    args = parser.parse_args()
    inputs = setup()
    if args.select:
        freeze_selection(*inputs)
    else:
        score(*inputs)


if __name__ == "__main__":
    main()
