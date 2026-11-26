"""Freeze source windows from the independent Rhino positions and RF axes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


DIRECTORY = Path("results/physical_cycles/47")
CALIBRATION = (20, 50, 80, 110, 250, 280, 310, 340)
HOLDOUT = (30, 40, 60, 70, 90, 100, 120, 130, 230, 240, 260, 270, 290, 300, 320, 330)
DOUBLE_OVERLAP = (150, 160, 200, 210)
REVERSE_SCATTER = (0, 10, 350)
FORWARD_SCATTER = (170, 180, 190)
RULES = {
    "main": ("overlap_delay_split_doppler", HOLDOUT, 4),
    "easy": ("separated_both", HOLDOUT, 2),
    "both_overlap": ("overlap_both", DOUBLE_OVERLAP, 2),
    "backscatter": ("overlap_delay_split_doppler", REVERSE_SCATTER, 2),
    "forward_scatter": ("overlap_both", FORWARD_SCATTER, 2),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def opportunities(reference, specifications, eligible):
    starts = reference["starts"]
    angle_indices = {int(angle): i for i, angle in enumerate(reference["angles"])}
    candidates = {}
    for panel, (mask_name, angles, target) in specifications.items():
        for angle in angles:
            rows = np.flatnonzero(eligible & reference[mask_name][:, angle_indices[angle]])
            if len(rows) >= target:
                candidates[panel, angle] = (target, set(starts[rows].tolist()))
    return candidates


def choose(candidates):
    """Cover fixed per-site quotas while minimizing the union of byte ranges."""
    surviving = {key: slots for key, slots in candidates.items()}
    source_starts = sorted(set().union(*(available for _, available in surviving.values())))
    selected, assignments = [], []
    while surviving:
        viable = {start: [key for key, (_, available) in surviving.items() if start in available]
                  for start in source_starts}
        viable = {start: keys for start, keys in viable.items() if keys}
        if not viable:
            raise ValueError("Candidate quota remained after exhausting available windows")
        start = max(viable, key=lambda candidate: (
            len(viable[candidate]),
            min((abs(candidate - previous) for previous in selected), default=0),
            -candidate,
        ))
        selected.append(start)
        source_starts.remove(start)
        for key in viable[start]:
            assignments.append((*key, start))
            quota, available = surviving[key]
            if quota == 1:
                del surviving[key]
            else:
                surviving[key] = (quota - 1, available)
    return assignments


def build(reference):
    starts = reference["starts"]
    half = starts >= 7800
    phase = (starts // 100 % 78) // 6
    calibration_phase = phase % 4 == 0
    rows = []
    for later in (False, True):
        rules = {"calibration": ("overlap_delay_split_doppler", CALIBRATION, 2)}
        calibration = opportunities(reference, rules, (half == later) & calibration_phase)
        held = opportunities(reference, RULES, (half == later) & ~calibration_phase)
        if len(calibration) != len(CALIBRATION) or sum(panel == "main" for panel, _ in held) != len(HOLDOUT):
            raise ValueError("Calibration or main-panel phase groups cannot supply their locked quotas")
        for split, entries in (("calibration", calibration), ("holdout", held)):
            rows.extend({"angle_deg": angle, "start": start, "split": split, "panel": panel,
                         "half": int(later), "phase_group": int((start // 100 % 78) // 6)}
                        for panel, angle, start in choose(entries))
    rows.sort(key=lambda row: (row["panel"], row["angle_deg"], row["start"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DIRECTORY)
    args = parser.parse_args()
    reference_path = args.output / "reference_windows.npz"
    with np.load(reference_path, allow_pickle=False) as file:
        frames = build({key: file[key] for key in file.files})
    if len({(row["angle_deg"], row["start"]) for row in frames}) != len(frames):
        raise ValueError("A frame belongs to more than one plan panel")
    protocol = args.output / "protocol.md"
    plan = {"reference_windows_sha256": digest(reference_path), "protocol_sha256": digest(protocol),
            "frame_symbols": 100, "frames": frames}
    path = args.output / "frame_plan.json"
    path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    (args.output / "frame_plan.sha256").write_text(digest(path) + "\n", encoding="utf-8")
    print(json.dumps({"frames": len(frames), "unique_time_slices": len({row["start"] for row in frames}),
                      "main_frames": sum(row["panel"] == "main" for row in frames)}))


if __name__ == "__main__":
    main()
