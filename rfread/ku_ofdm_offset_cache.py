"""Freeze and acquire the disjoint Round 52 KU Leuven calibration frames."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path

from . import ku_ofdm_raw_cache as original
from .ku_ofdm_metadata import ROOT, RUN_FOLDER, TRANSMITTERS, cache_bytes, json_bytes, require


ROUND51 = original.MANIFEST.parent
OUT = ROUND51.with_name("52")
SOURCE = ROOT / "rfread" / "ku_ofdm_offset_cache.py"
OLD_PLAN_SHA = "06ce84ccb8825d617fbca9dae052ca06f09cb7cbd3154042e5c2e667281622ce"
OLD_EMPTY_SHA = "2aa93d0df9c3c33f5b5a6cbfb24953115099c87fbb2fddd6cec4e8c176a5b2f0"
REFERENCE_SHA = "a7eb7e2c1893fc598b66a86ead9d454e94e6a1c4780a4cf4bb3dde2a223cfec9"
EMPTY_ROLES = {3: "anchor", 6: "anchor", 9: "template", 12: "template", 15: "template", 18: "sham", 19: "sham"}


def verified_bytes(path, expected_sha):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected_sha, f"SHA-256 mismatch for {path}.")
    return data


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def plan_inputs(out):
    protocol_sha = file_sha(out / "protocol.md")
    previous, source = original.locked_inputs(ROUND51 / "frame_plan.json", OLD_PLAN_SHA)
    old_empty = original.checked_json(ROUND51 / "rf_empty_receipt.json", OLD_EMPTY_SHA, "Round 51 empty receipt")
    require(old_empty["plan_sha256"] == OLD_PLAN_SHA
            and [row["run_file"] for row in old_empty["frames"]] == [row["run_file"] for row, _ in previous["empty"]]
            and not (ROUND51 / "rf_target_receipt.json").exists(), "Round 51 scope differs from the empty-only record.")

    metadata = verified_bytes(ROUND51 / "acquisition.json", original.METADATA_SHA256)
    reference = verified_bytes(ROUND51 / "reference_preview.json", REFERENCE_SHA)
    require(json.loads(reference)["geometry_usable"] is True, "Round 51 independent optical geometry did not pass.")
    files = json.loads(metadata)
    run_proof, zip_proof = files["files"]["run.json"], files["index_cache"]
    run = original.checked_json(ROOT / run_proof["path"], source["run_sha256"], "run manifest")
    catalog = original.checked_json(ROOT / zip_proof["path"], source["zip_index_sha256"], "ZIP index")

    new_empty = []
    for native in run["frames"]:
        number = native["position_tx_frame_index"]
        if native["stage"] != "background_reference" or number not in EMPTY_ROLES:
            continue
        [stream] = native["active_tx_stream_ids"]
        name = native["file"]
        member = catalog["members"][name]
        require(member["member"] == f"{RUN_FOLDER}/{name}" and member["compression_method"] == original.ZIP_DEFLATED
                and not member["flags"] & 1 and member["bytes"] > 0 and member["compressed_bytes"] > 0,
                f"Invalid ZIP catalog member {name}.")
        row = {"role": EMPTY_ROLES[number], "tx": TRANSMITTERS.index(stream), "position": None,
               "run_file": name, "acquisition_index": native["acquisition_index"], "frame_index": number}
        new_empty.append((row, member))
    expected = {(tx, number) for tx in range(len(TRANSMITTERS)) for number in EMPTY_ROLES}
    names = {row["run_file"] for row, _ in new_empty}
    require(len(new_empty) == len(names) == len(expected)
            and {(row["tx"], row["frame_index"]) for row, _ in new_empty} == expected
            and names.isdisjoint(row["run_file"] for row in old_empty["frames"]),
            "Round 52 empty selection overlaps Round 51 or the fixed empty roles changed.")

    groups = {"empty": new_empty, "target": previous["target"]}
    rows = sorted((row for group in groups.values() for row, _ in group), key=lambda row: row["acquisition_index"])
    proof = {key: value for key, value in source.items() if key != "plan_sha256"}
    plan = {
        "acquisition_sha256": proof["acquisition_sha256"],
        "reference_sha256": REFERENCE_SHA,
        "protocol_sha256": protocol_sha,
        "run_sha256": proof["run_sha256"],
        "reuse": {"metadata_and_geometry_round": 51, "previous_plan_sha256": OLD_PLAN_SHA,
                  "previous_empty_receipt_sha256": OLD_EMPTY_SHA, "new_empty_members_disjoint": True},
        "frames": rows,
    }
    copies = {"acquisition.json": metadata, "reference_preview.json": reference}
    return groups, proof, json_bytes(plan), copies


def verify_freeze(out, plan_sha):
    freeze_sha = (out / "freeze.sha256").read_text(encoding="ascii").strip().lower()
    freeze = json.loads(verified_bytes(out / "freeze.json", freeze_sha))
    require(freeze["frame_plan_sha256"] == plan_sha, "The freeze does not bind the selected plan.")
    checked = set()
    for name, expected in freeze["inputs"].items():
        path = (ROOT / name).resolve()
        require((path.is_relative_to(ROOT) or path.is_relative_to(out))
                and path.suffix in {".py", ".md", ".json", ".sha256"},
                f"Unexpected pre-acquisition frozen input: {name}.")
        verified_bytes(path, expected)
        checked.add(path)
    required = {SOURCE, out / "protocol.md", out / "frame_plan.json", out / "acquisition.json", out / "reference_preview.json"}
    require({path.resolve() for path in required} <= checked, "The freeze omits required acquisition inputs.")
    return freeze_sha


def verify_positive_empty(out, rows, plan_sha, freeze_sha):
    calibration_raw = (out / "calibration.json").read_bytes()
    calibration = json.loads(calibration_raw)
    require(calibration.get("passed") is True and calibration.get("plan_sha256") == plan_sha
            and calibration.get("freeze_sha256") == freeze_sha,
            "Target access requires a passed calibration for this exact plan and freeze.")
    empty_sha = calibration["empty_receipt_sha256"]
    raw = verified_bytes(out / "rf_empty_receipt.json", empty_sha)
    empty = json.loads(raw)
    require(empty.get("subset") == "empty" and empty.get("round") == 52 and empty.get("plan_sha256") == plan_sha
            and empty.get("freeze_sha256") == freeze_sha and empty.get("frame_count") == len(rows)
            and [{key: item[key] for key in original.FRAME_FIELDS} for item in empty["frames"]] == [row for row, _ in rows],
            "The passed calibration does not name the frozen Round 52 empty frame receipt.")
    model_sha = calibration["blank_model_sha256"]
    verified_bytes(out / "blank_model.npz", model_sha)
    return {"empty_receipt_sha256": empty_sha, "blank_model_sha256": model_sha,
            "calibration_sha256": sha256(calibration_raw).hexdigest()}


def cache_stage(stage, plan_sha=None, *, out=OUT, offline=False, workers=3):
    require(stage in {"plan", "empty", "target"} and 1 <= workers <= 4, "Invalid stage or worker count.")
    out = Path(out).resolve()
    groups, source, raw_plan, copies = plan_inputs(out)
    expected_sha = sha256(raw_plan).hexdigest()
    if stage == "plan":
        for name, value in copies.items():
            cache_bytes(out / name, value)
        cache_bytes(out / "frame_plan.json", raw_plan)
        cache_bytes(out / "frame_plan.sha256", (expected_sha + "\n").encode("ascii"))
        return {"empty": len(groups["empty"]), "target": len(groups["target"]), "sha256": expected_sha}

    require(plan_sha is not None and plan_sha.lower() == expected_sha, "The provided plan fingerprint is absent or does not match.")
    verify_plan = (out / "frame_plan.sha256").read_text(encoding="ascii").strip().lower()
    require(verify_plan == expected_sha and (out / "frame_plan.json").read_bytes() == raw_plan,
            "The archived plan bytes differ from the independently reconstructed selection.")
    for name, value in copies.items():
        require((out / name).read_bytes() == value, f"Round 52 copy differs from archived source for {name}.")
    freeze_sha = verify_freeze(out, expected_sha)
    gate = verify_positive_empty(out, groups["empty"], expected_sha, freeze_sha) if stage == "target" else {}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(original.cache_frame, row, member, offline): index
                for index, (row, member) in enumerate(groups[stage])}
        cached = [None] * len(jobs)
        try:
            for job in as_completed(jobs):
                cached[jobs[job]] = job.result()
        except Exception:
            for job in jobs:
                job.cancel()
            raise

    result = source | gate | {
        "round": 52, "subset": stage, "plan_sha256": expected_sha, "freeze_sha256": freeze_sha,
        "range_convention": "inclusive start, exclusive stop; no ZIP data descriptor",
        "frame_count": len(cached), "frames": cached,
    }
    raw = json_bytes(result)
    cache_bytes(out / f"rf_{stage}_receipt.json", raw)
    return {stage: {"frames": len(cached), "receipt_sha256": sha256(raw).hexdigest()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("plan", "empty", "target"), required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--workers", choices=range(1, 5), default=3, type=int)
    args = parser.parse_args()
    if args.stage != "plan" and not args.plan_sha256:
        parser.error("Transport stages require --plan-sha256.")
    result = cache_stage(args.stage, args.plan_sha256, out=args.out, offline=args.offline, workers=args.workers)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
