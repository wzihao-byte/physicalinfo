"""Select immutable receiver frames from the recorded schedule without opening IQ."""

import argparse
import hashlib
import json
from pathlib import Path


OUT = Path("results/physical_cycles/51")
EMPTY_ROLES = {2: "anchor", 5: "anchor", 8: "template", 11: "template", 14: "template", 17: "sham", 20: "sham"}
REPEAT_POSITIONS = (2, 5, 8, 12, 15)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frame_selection(run, streams):
    frames = []
    for entry in run["frames"]:
        [stream] = entry["active_tx_stream_ids"]
        number, position = entry["position_tx_frame_index"], entry.get("position_index")
        if entry["stage"] == "background_reference":
            role = EMPTY_ROLES.get(number)
        elif entry["stage"] == "target":
            role = "primary" if number == 10 else "repeat" if number == 16 and position in REPEAT_POSITIONS else None
        else:
            raise ValueError("Unknown recording stage")
        if role is not None:
            frames.append({"role": role, "tx": streams.index(stream), "position": position, "run_file": entry["file"],
                           "acquisition_index": entry["acquisition_index"], "frame_index": number})
    for role, expected in (("anchor", 2), ("template", 3), ("sham", 2), ("primary", 16), ("repeat", 5)):
        counts = [sum(frame["role"] == role and frame["tx"] == tx for frame in frames) for tx in range(2)]
        if counts != [expected, expected]:
            raise ValueError(f"Unexpected selected {role} measurement count {counts}")
    if len({frame["run_file"] for frame in frames}) != len(frames):
        raise ValueError("Selected roles share an original receiver frame")
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    proof = args.out / "acquisition.json"
    preflight = args.out / "reference_preview.json"
    metadata = json.loads(proof.read_text(encoding="utf-8"))
    geometry = json.loads(preflight.read_text(encoding="utf-8"))
    run = Path(metadata["files"]["run.json"]["path"])
    if sha(run) != metadata["files"]["run.json"]["sha256"] or not geometry["geometry_usable"]:
        raise ValueError("Independent geometry and original schedule must be verified")
    selected = frame_selection(json.loads(run.read_text(encoding="utf-8")), metadata["geometry"]["tx_stream_ids"])
    payload = {"acquisition_sha256": sha(proof), "reference_sha256": sha(preflight), "protocol_sha256": sha(args.out / "protocol.md"),
               "run_sha256": sha(run), "frames": selected}
    plan_path = args.out / "frame_plan.json"
    plan_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (args.out / "frame_plan.sha256").write_text(sha(plan_path) + "\n", encoding="utf-8")
    print(json.dumps({"empty": sum(f["position"] is None for f in selected), "total": len(selected), "sha256": sha(plan_path)}))


if __name__ == "__main__":
    main()
