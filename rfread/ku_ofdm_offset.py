"""Test independent bistatic path changes after an empty-only timing correction."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import speed_of_light

from . import ku_ofdm as base
from . import ku_ofdm_signal as signal
from .ku_ofdm_geometry import excess_distance_m


OUT = Path("results/physical_cycles/52")
ORIGIN_SAMPLES = 321
ORIGIN_M = ORIGIN_SAMPLES * speed_of_light / signal.SAMPLE_RATE_HZ
DERAMP = np.exp(2j * np.pi * signal.FREQUENCY_HZ * ORIGIN_SAMPLES / signal.SAMPLE_RATE_HZ)


def check_freeze(out, create=False):
    plan_path = out / "frame_plan.json"
    plan_hash = base.sha(plan_path)
    if plan_hash != (out / "frame_plan.sha256").read_text().strip():
        raise ValueError("The R52 frame plan changed")
    plan = base.read(plan_path)
    for key, name in (("protocol", "protocol.md"), ("acquisition", "acquisition.json"),
                      ("reference", "reference_preview.json")):
        if plan[f"{key}_sha256"] != base.sha(out / name):
            raise ValueError(f"The R52 plan no longer describes {name}")
    paths = (*base.SOURCES, Path(__file__).resolve().relative_to(Path.cwd()),
             Path("rfread/ku_ofdm_offset_cache.py"),
             *(out / name for name in ("acquisition.json", "reference_preview.json", "selection.md", "protocol.md",
                                        "frame_plan.json", "frame_plan.sha256")),
             *(base.OUT / name for name in ("audit.json", "freeze.json", "frame_plan.json")))
    root = Path.cwd()
    expected = {"frame_plan_sha256": plan_hash,
                "inputs": {path.resolve().relative_to(root).as_posix(): base.sha(path) for path in paths}}
    path = out / "freeze.json"
    digest_path = out / "freeze.sha256"
    if path.exists() or digest_path.exists():
        if base.read(path) != expected or digest_path.read_text().strip() != base.sha(path):
            raise ValueError("The frozen R52 sources or evidence changed")
    elif create:
        base.json_write(path, expected)
        digest_path.write_text(base.sha(path) + "\n", encoding="ascii")
    else:
        raise ValueError("Freeze R52 before processing raw samples")
    return base.sha(path), plan_hash


def centered_response(frame, ticks, pilot):
    h, f = signal.cfr(Path(frame["path"]), pilot, frame["tx"], expected_ticks=ticks[frame["acquisition_index"]])
    return h * DERAMP, f


def blank(out):
    freeze_hash, plan_hash = check_freeze(out)
    acquisition, ticks, pilot = base.common_data(out)
    rows = base.receipt_rows(out, "empty")
    direct = np.array(acquisition["geometry"]["direct_path_m_by_tx_rx"])
    anchors, templates, floors, shams, links, reports = [], [], [], [], [], []
    for tx in (0, 1):
        frames = [row for row in rows if row["tx"] == tx]
        responses = [centered_response(frame, ticks, pilot)[0] for frame in frames]
        f = pilot.f_hz
        marker = signal.find_anchors([h for frame, h in zip(frames, responses) if frame["role"] == "anchor"], f)
        aligned = [signal.normalize(h, f, marker) for h in responses]
        per_frame = [base.clock_summary(item) for item in aligned]
        quality = np.array([
            [shift is not None and abs(shift) <= base.EMPTY_SHIFT_LIMIT_M and fraction >= base.VALID_SYMBOL_FRACTION
             for shift, fraction in zip(stats["median_shift_m"], stats["valid_fraction"])]
            for stats in per_frame])
        passes = quality.all(axis=0)
        template = np.mean([a.mean for frame, a in zip(frames, aligned) if frame["role"] == "template"], axis=0)
        spectrum = base.power(template, f, passes)
        floor = np.full(4, np.nan)
        floor[passes] = np.maximum(1e-6 * spectrum[passes][:, base.SEARCH].max(axis=1), 1e-12)
        holdout = [base.power(a.mean - template, f, passes) for frame, a in zip(frames, aligned)
                   if frame["role"] == "sham"]
        anchors.append(marker)
        templates.append(template)
        floors.append(floor)
        shams.append(holdout)
        links.append(passes)
        reports.append({"tx": tx, "anchors_m": marker.tolist(), "passing_receivers": passes.tolist(),
                        "apparent_anchors_m": (marker + ORIGIN_M).tolist(),
                        "centered_minus_optical_direct_m": (marker - direct[tx]).tolist(),
                        "frames": [{key: row[key] for key in ("role", "frame_index", "acquisition_index")} | report
                                   for row, report in zip(frames, per_frame)]})
    accepted = sum(bool(links[tx][rx]) for tx, rx in base.SIDE_LINKS)
    model = out / "blank_model.npz"
    np.savez_compressed(model, anchors=anchors, template=templates, floor=floors, shams=shams, valid_links=links)
    status = {"passed": accepted >= 3, "same_side_links_passed": accepted, "origin_samples": ORIGIN_SAMPLES,
              "origin_m": ORIGIN_M, "by_tx": reports, "plan_sha256": plan_hash, "freeze_sha256": freeze_hash,
              "blank_model_sha256": base.sha(model), "empty_receipt_sha256": base.sha(out / "rf_empty_receipt.json")}
    base.json_write(out / "calibration.json", status)
    print(json.dumps({"empty_calibration_passed": status["passed"], "same_side_links_passed": accepted}))


def target_profiles(out, acquisition, ticks, pilot):
    with np.load(out / "blank_model.npz", allow_pickle=False) as fit:
        anchors, valid_links, templates, floor, shams = (fit[key] for key in ("anchors", "valid_links", "template", "floor", "shams"))
    shape = (len(base.METHODS), 16, 2, 4, len(base.GRID_M))
    arrays = {role: np.full(shape, np.nan) for role in ("primary", "repeat")}
    reports = []
    for frame in base.receipt_rows(out, "target"):
        tx, site, role = frame["tx"], frame["position"], frame["role"]
        h, f = centered_response(frame, ticks, pilot)
        aligned = signal.normalize(h, f, anchors[tx])
        valid = valid_links[tx] & (aligned.valid_fraction >= base.VALID_SYMBOL_FRACTION)
        difference = aligned.mean - templates[tx]
        scrambled = np.full_like(difference, np.nan)
        if valid.any():
            scrambled[valid] = base.scramble(difference[valid], (tx, site, frame["frame_index"]))
        for i, value in enumerate((difference, aligned.mean, scrambled)):
            arrays[role][i, site - 1, tx] = base.power(value, f, valid)
        reports.append({key: frame[key] for key in ("tx", "position", "role", "acquisition_index")} |
                       base.clock_summary(aligned))
    coords = acquisition["geometry"]
    excess = excess_distance_m(coords["tx_xy_m"], coords["rx_xy_m"], [row["xy_m"] for row in coords["positions"]])
    np.savez_compressed(out / "delay_profiles.npz", methods=base.METHODS, grid_m=base.GRID_M, excess_m=excess,
                        floor=floor, shams=shams, **arrays)
    base.json_write(out / "target_clock.json", reports)
    return arrays, shams, floor, excess


def score(out):
    freeze_hash, plan_hash = check_freeze(out)
    calibration_path = out / "calibration.json"
    precheck = base.read(calibration_path)
    if (precheck["passed"] is not True or precheck["same_side_links_passed"] < 3 or
            precheck["freeze_sha256"] != freeze_hash or precheck["plan_sha256"] != plan_hash or
            precheck["blank_model_sha256"] != base.sha(out / "blank_model.npz") or
            precheck["empty_receipt_sha256"] != base.sha(out / "rf_empty_receipt.json")):
        raise ValueError("The accepted R52 empty calibration is missing or changed")
    target_receipt = base.read(out / "rf_target_receipt.json")
    bound = {"round": 52, "subset": "target", "freeze_sha256": freeze_hash,
             "calibration_sha256": base.sha(calibration_path), "blank_model_sha256": precheck["blank_model_sha256"],
             "empty_receipt_sha256": precheck["empty_receipt_sha256"]}
    if any(target_receipt[key] != value for key, value in bound.items()):
        raise ValueError("Target receipt does not match the accepted R52 calibration")
    arrays, shams, floor, excess = target_profiles(out, *base.common_data(out))
    groups = base.read(out / "reference_preview.json")["candidate_groups"]
    summary, trials = {}, {}
    for name, panel in groups.items():
        candidates = panel["candidates"]
        estimates = {method: [base.compare(row, arrays["primary"][i], floor, excess) for row in candidates]
                     for i, method in enumerate(base.METHODS)}
        estimates["empty_sham"] = [base.compare(row, shams, floor, excess, sham=True) for row in candidates]
        trials[name] = [candidate | {method: rows[i] for method, rows in estimates.items()}
                        for i, candidate in enumerate(candidates)]
        summary[name] = {method: base.summarise(candidates, rows) for method, rows in estimates.items()}
        repeated = [row for row in candidates if {row["first_position"], row["last_position"]} <= {2, 5, 8, 12, 15}]
        summary[name]["independent_frame_repeat"] = {
            label: base.summarise(repeated, [base.compare(row, values, floor, excess) for row in repeated]) if repeated else None
            for label, values in (("primary_same_subset", arrays["primary"][0]), ("repeat", arrays["repeat"][0]))
        }
    primary = summary["one_bin"]
    observed = primary["subtracted"]
    geometry_db, sham_db = observed["mean_geometry_db"], primary["empty_sham"]["mean_geometry_db"]
    checks = {
        "direction": observed["correct_direction"] >= 13,
        "positive_geometry": geometry_db >= 1.,
        "above_empty_sham": geometry_db - sham_db >= 1. and abs(sham_db) <= max(.75, abs(geometry_db) / 2),
        "leave_each_block_positive": all(row["mean_geometry_db"] is None or row["mean_geometry_db"] > 0.
                                         for row in observed["leave_one_block_out"]),
    }
    base.json_write(out / "trials.json", trials)
    base.json_write(out / "results.json", {"confirmed": all(checks.values()), "checks": checks, "comparisons": summary,
                                         "near_direct_cross_side_diagnostic": base.diagnose_near_direct(arrays["primary"][0], excess)})
    print(json.dumps({"confirmed": all(checks.values()), "checks": checks, "direction_hits": observed["correct_direction"],
                      "geometry_db": geometry_db, "empty_sham_db": sham_db}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("freeze", "blank", "score"), required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.stage == "freeze":
        print(json.dumps({"freeze_sha256": check_freeze(args.out, create=True)[0]}))
    elif args.stage == "blank":
        blank(args.out)
    else:
        score(args.out)


if __name__ == "__main__":
    main()
