"""Evaluate matched optical bistatic path changes in frozen OFDM observations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import ku_ofdm_signal as signal
from .ku_ofdm_geometry import PATH_RESOLUTION_M, excess_distance_m


OUT = Path("results/physical_cycles/51")
SOURCES = tuple(Path(f"rfread/ku_ofdm{part}.py") for part in (
    "", "_geometry", "_metadata", "_reference", "_plan", "_raw_cache", "_signal",
)) + (Path("rfread/operanet_acquire.py"),)
METHODS = ("subtracted", "aligned_only", "phase_scramble")
GRID_M = np.arange(201) / 40.
SEARCH = (GRID_M >= .90) & (GRID_M <= 4.60)
SIDE_LINKS = ((0, 0), (0, 2), (1, 1), (1, 3))
SIDE_RX_SWAP = (2, 3, 0, 1)
VALID_SYMBOL_FRACTION = .90
EMPTY_SHIFT_LIMIT_M = .45
BOOTSTRAP_SEED = 510090
SCRAMBLE_SEED = 510129
BOOTSTRAP_DRAWS = 4096


def sha(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def json_write(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze_inputs(out):
    files = (*SOURCES, *(out / name for name in (
        "acquisition.json", "reference_protocol.md", "reference_preview.json", "selection.md", "protocol.md",
        "frame_plan.json", "frame_plan.sha256", "reference_readout.md",
    )))
    expected = {path.as_posix(): sha(path) for path in files}
    plan = read(out / "frame_plan.json")
    if (plan["protocol_sha256"] != sha(out / "protocol.md")
            or plan["reference_sha256"] != sha(out / "reference_preview.json")
            or plan["acquisition_sha256"] != sha(out / "acquisition.json")
            or sha(out / "frame_plan.json") != (out / "frame_plan.sha256").read_text().strip()):
        raise ValueError("Source selection and scoring protocol do not match the locked frame plan")
    return expected


def lock(out, create=False):
    path = out / "freeze.json"
    expected = freeze_inputs(out)
    if path.exists():
        if read(path) != expected:
            raise ValueError("Frozen source, geometry, or protocol changed")
    elif create:
        json_write(path, expected)
    else:
        raise ValueError("Freeze the algorithm before processing IQ")


def common_data(out):
    acquisition = read(out / "acquisition.json")
    original = acquisition["files"]
    paths = {name: Path(original[name]["path"]) for name in ("run.json", "pilot.npz")}
    if any(sha(path) != original[name]["sha256"] for name, path in paths.items()):
        raise ValueError("Underlying run or transmitted pilot changed")
    run = read(paths["run.json"])
    ticks = {row["acquisition_index"]: row["rx_start_ticks"] for row in run["frames"]}
    return acquisition, ticks, signal.load_pilot(paths["pilot.npz"])


def receipt_rows(out, subset):
    path = out / f"rf_{subset}_receipt.json"
    receipt = read(path)
    plan_path = out / "frame_plan.json"
    if receipt["plan_sha256"] != sha(plan_path) or receipt["acquisition_sha256"] != sha(out / "acquisition.json"):
        raise ValueError("The frame cache belongs to a different plan")
    planned = [row for row in read(plan_path)["frames"] if (row["position"] is None) == (subset == "empty")]
    rows = receipt["frames"]
    if len(rows) != len(planned) or any(any(row[k] != plan[k] for k in plan) for row, plan in zip(rows, planned)):
        raise ValueError("Frame receipt does not reproduce the frozen index selection")
    for row in rows:
        cache = Path(row["path"])
        if cache.stat().st_size != row["bytes"] or sha(cache) != row["sha256"]:
            raise ValueError(f"Changed cached frame {row['run_file']}")
    return rows


def power(h, f_hz, valid):
    spectrum = np.full((h.shape[0], len(GRID_M)), np.nan)
    if np.any(valid):
        spectrum[valid] = signal.delay_power(h[valid], f_hz, GRID_M)
    return spectrum


def clock_summary(aligned):
    return {
        "valid_fraction": aligned.valid_fraction.tolist(),
        "median_shift_m": [float(np.median(v[valid])) if valid.any() else None
                           for v, valid in zip(aligned.shift_m, aligned.valid)],
    }


def blank(out):
    lock(out)
    _, ticks, pilot = common_data(out)
    rows = receipt_rows(out, "empty")
    empty_receipt = out / "rf_empty_receipt.json"
    anchors, template, floors, shams, linked = [], [], [], [], []
    reports = []
    for tx in (0, 1):
        pickup = [row for row in rows if row["tx"] == tx]
        received = []
        for row in pickup:
            h, f = signal.cfr(Path(row["path"]), pilot, tx, expected_ticks=ticks[row["acquisition_index"]])
            received.append(h)
        marker = signal.find_anchors([h for row, h in zip(pickup, received) if row["role"] == "anchor"], f)
        aligned = [signal.normalize(h, f, marker) for h in received]
        per_frame = [clock_summary(item) for item in aligned]
        quality = [
            np.array([shift is not None and abs(shift) <= EMPTY_SHIFT_LIMIT_M and fraction >= VALID_SYMBOL_FRACTION
                      for shift, fraction in zip(stats["median_shift_m"], stats["valid_fraction"])])
            for stats in per_frame
        ]
        passes = np.logical_and.reduce(quality)
        averaged = np.mean([value.mean for row, value in zip(pickup, aligned) if row["role"] == "template"], axis=0)
        spectrum = power(averaged, f, passes)
        path_floor = np.full(4, np.nan)
        path_floor[passes] = np.maximum(1e-6 * spectrum[passes][:, SEARCH].max(axis=1), 1e-12)
        holdout = [power(value.mean - averaged, f, passes) for row, value in zip(pickup, aligned) if row["role"] == "sham"]
        anchors.append(marker)
        template.append(averaged)
        floors.append(path_floor)
        shams.append(holdout)
        linked.append(passes)
        reports.append({"tx": tx, "anchors_m": marker.tolist(), "passing_receivers": passes.tolist(),
                        "frames": [{key: row[key] for key in ("role", "frame_index", "acquisition_index")} | report
                                   for row, report in zip(pickup, per_frame)]})
    allowed = sum(bool(linked[tx][rx]) for tx, rx in SIDE_LINKS)
    fit_path = out / "blank_model.npz"
    np.savez_compressed(fit_path, anchors=anchors, template=template, floor=floors, shams=shams, valid_links=linked)
    status = {"passed": allowed >= 3, "same_side_links_passed": allowed, "by_tx": reports,
              "blank_model_sha256": sha(fit_path), "empty_receipt_sha256": sha(empty_receipt)}
    json_write(out / "calibration.json", status)
    print(json.dumps({"empty_calibration_passed": status["passed"], "same_side_links_passed": allowed}))
    return status["passed"]


def scramble(h, branch):
    rng = np.random.default_rng(np.random.SeedSequence([SCRAMBLE_SEED, *branch]))
    return np.stack([abs(row) * np.exp(1j * rng.permutation(np.angle(row))) for row in h])


def target_power(out, acquisition, ticks, pilot, precheck):
    fit_path = out / "blank_model.npz"
    if sha(fit_path) != precheck["blank_model_sha256"] or sha(out / "rf_empty_receipt.json") != precheck["empty_receipt_sha256"]:
        raise ValueError("The accepted blank calibration artifacts changed")
    with np.load(fit_path, allow_pickle=False) as fit:
        calibration = {key: fit[key] for key in fit.files}
    shape = (len(METHODS), 16, 2, 4, len(GRID_M))
    arrays = {role: np.full(shape, np.nan) for role in ("primary", "repeat")}
    reports = []
    for frame in receipt_rows(out, "target"):
        tx, site, role = frame["tx"], frame["position"], frame["role"]
        h, f = signal.cfr(Path(frame["path"]), pilot, tx, expected_ticks=ticks[frame["acquisition_index"]])
        aligned = signal.normalize(h, f, calibration["anchors"][tx])
        valid = calibration["valid_links"][tx] & (aligned.valid_fraction >= VALID_SYMBOL_FRACTION)
        difference = aligned.mean - calibration["template"][tx]
        complete = np.full_like(difference, np.nan)
        if np.any(valid):
            complete[valid] = scramble(difference[valid], (tx, site, frame["frame_index"]))
        template = (difference, aligned.mean, complete)
        for i, value in enumerate(template):
            arrays[role][i, site - 1, tx] = power(value, f, valid)
        reports.append({key: frame[key] for key in ("tx", "position", "role", "acquisition_index")} | clock_summary(aligned))
    tx_points, rx_points = (acquisition["geometry"][key] for key in ("tx_xy_m", "rx_xy_m"))
    true_points = [row["xy_m"] for row in acquisition["geometry"]["positions"]]
    excess = excess_distance_m(tx_points, rx_points, true_points)
    np.savez_compressed(out / "delay_profiles.npz", methods=METHODS, grid_m=GRID_M, excess_m=excess,
                        floor=calibration["floor"], shams=calibration["shams"], **arrays)
    json_write(out / "target_clock.json", reports)
    return arrays, calibration["shams"], calibration["floor"], excess


def peak(grid_power):
    if not np.isfinite(grid_power).all():
        return None
    return float(GRID_M[SEARCH][np.argmax(grid_power[SEARCH])])


def contrast(a, b, first_geometry, second_geometry, floor):
    if not np.isfinite(floor) or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None
    p = np.maximum(np.interp([first_geometry, second_geometry], GRID_M, a), floor)
    q = np.maximum(np.interp([first_geometry, second_geometry], GRID_M, b), floor)
    return float(5. * (np.log10(p[0]) - np.log10(p[1]) + np.log10(q[1]) - np.log10(q[0])))


def compare(candidate, profiles, floor, excess, sham=False):
    tx, rx = candidate["tx"], candidate["rx"]
    before, after = candidate["first_position"] - 1, candidate["last_position"] - 1
    measured = profiles[tx, :, rx] if sham else profiles[[before, after], tx, rx]
    first, last = (peak(profile) for profile in measured)
    delta = None if first is None or last is None else last - first
    d0, d1 = candidate["first_excess_m"], candidate["last_excess_m"]
    expected = candidate["delta_m"]
    guess_correct = delta is not None and abs(delta) > .10 + 1e-10 and delta * expected > 0.
    alternate = excess[tx, SIDE_RX_SWAP[rx], [before, after]]
    swapped_rx = None
    if np.isfinite(floor[tx, rx]) and np.isfinite(measured).all():
        actual = [np.interp(path, GRID_M, profile) for path, profile in zip((d0, d1), measured)]
        mismatch = [np.interp(path, GRID_M, profile) for path, profile in zip(alternate, measured)]
        swapped_rx = float(np.mean(10. * np.log10(np.maximum(actual, floor[tx, rx]) /
                                                  np.maximum(mismatch, floor[tx, rx]))))
    return {
        "peak_before_m": first, "peak_after_m": last, "peak_delta_m": delta, "correct_direction": guess_correct,
        "delta_absolute_error_m": abs(delta - expected) if delta is not None else None,
        "both_endpoint_peaks_within_half_bin": delta is not None and
        max(abs(first - d0), abs(last - d1)) <= PATH_RESOLUTION_M / 2,
        "paired_geometry_db": contrast(*measured, d0, d1, floor[tx, rx]), "swapped_rx_db": swapped_rx,
    }


def mean_or_none(values):
    return float(np.mean(values)) if values else None


def summarise(candidates, rows):
    blocks = np.array([[(row["first_position"] - 1) // 4, (row["last_position"] - 1) // 4] for row in candidates])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample = rng.integers(4, size=(BOOTSTRAP_DRAWS, 4))
    count = (sample[:, :, None] == np.arange(4)).sum(axis=1)
    w = count[:, blocks[:, 0]] * np.where(blocks[None, :, 0] == blocks[None, :, 1], 1., count[:, blocks[:, 1]])
    w = w[w.sum(axis=1) > 0]
    directional = np.array([row["correct_direction"] for row in rows])
    paired = np.array([0. if row["paired_geometry_db"] is None else row["paired_geometry_db"] for row in rows])
    intervals = [(np.quantile(w @ values / w.sum(axis=1), (.025, .975)).tolist() if len(w) else None)
                 for values in (directional, paired)]
    reduced = []
    for block in range(4):
        kept = (blocks != block).all(axis=-1)
        reduced.append({"removed_block": block + 1, "comparisons": int(kept.sum()),
                        "correct_direction": int(directional[kept].sum()), "mean_geometry_db": mean_or_none(paired[kept].tolist())})
    return {
        "comparisons": len(rows), "correct_direction": int(directional.sum()), "direction_fraction": mean_or_none(directional.tolist()),
        "direction_ci95_by_block": intervals[0], "delta_mae_m": mean_or_none([
            row["delta_absolute_error_m"] for row in rows if row["delta_absolute_error_m"] is not None]),
        "both_endpoint_peaks_within_half_bin": sum(row["both_endpoint_peaks_within_half_bin"] for row in rows),
        "geometry_available": sum(row["paired_geometry_db"] is not None for row in rows),
        "mean_geometry_db": mean_or_none(paired.tolist()), "geometry_ci95_by_block_db": intervals[1],
        "mean_same_side_rx_swap_db": mean_or_none([row["swapped_rx_db"] for row in rows if row["swapped_rx_db"] is not None]),
        "leave_one_block_out": reduced,
    }


def diagnose_near_direct(profiles, true_ranges):
    """Apply the blind peak to cross-side signals as an explicitly limited diagnostic."""
    cells = [(site, tx, rx) for site, tx, rx in np.ndindex(profiles.shape[:3]) if (tx, rx) not in SIDE_LINKS]
    observed = [(peak(profiles[i, tx, rx]), true_ranges[tx, rx, i]) for i, tx, rx in cells]
    return {"cells": len(cells), "available": sum(pred is not None for pred, _ in observed),
            "absolute_peak_error_m": mean_or_none([abs(pred - truth) for pred, truth in observed if pred is not None])}


def score(out):
    lock(out)
    acquisition, ticks, pilot = common_data(out)
    precheck = read(out / "calibration.json")
    if not precheck["passed"]:
        raise ValueError("Empty-reference calibration gate did not pass")
    arrays, shams, floor, excess = target_power(out, acquisition, ticks, pilot, precheck)
    geometry = read(out / "reference_preview.json")["candidate_groups"]
    outputs, trials = {}, {}
    for group, panel in geometry.items():
        candidates = panel["candidates"]
        estimates = {method: [compare(row, arrays["primary"][i], floor, excess) for row in candidates]
                     for i, method in enumerate(METHODS)}
        estimates["empty_sham"] = [compare(row, shams, floor, excess, sham=True) for row in candidates]
        outputs[group] = {name: summarise(candidates, rows) for name, rows in estimates.items()}
        trials[group] = [candidate | {name: rows[i] for name, rows in estimates.items()}
                         for i, candidate in enumerate(candidates)]
        repeated = [candidate for candidate in candidates if
                    {candidate["first_position"], candidate["last_position"]} <= {2, 5, 8, 12, 15}]
        outputs[group]["independent_frame_repeat"] = {
            label: summarise(repeated, [compare(row, values, floor, excess) for row in repeated]) if repeated else None
            for label, values in (("primary_same_subset", arrays["primary"][0]), ("repeat", arrays["repeat"][0]))
        }
    primary = outputs["one_bin"]
    m, sham = primary["subtracted"], primary["empty_sham"]
    geometry_db, sham_db = m["mean_geometry_db"], sham["mean_geometry_db"]
    checks = {
        "direction": m["correct_direction"] >= 13,
        "positive_geometry": geometry_db >= 1.,
        "above_empty_sham": geometry_db - sham_db >= 1. and abs(sham_db) <= max(.75, abs(geometry_db)/2),
        "leave_each_block_positive": all(row["mean_geometry_db"] is None or row["mean_geometry_db"] > 0.
                                         for row in m["leave_one_block_out"]),
    }
    json_write(out / "trials.json", trials)
    json_write(out / "results.json", {"confirmed": all(checks.values()), "checks": checks, "comparisons": outputs,
                                     "near_direct_cross_side_diagnostic": diagnose_near_direct(arrays["primary"][0], excess)})
    print(json.dumps({"confirmed": all(checks.values()), "checks": checks, "direction_hits": m["correct_direction"],
                      "geometry_db": geometry_db, "empty_sham_db": sham_db}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("freeze", "blank", "score", "all"), default="all")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.stage in ("freeze", "all"):
        lock(args.out, create=True)
    if args.stage in ("blank", "all"):
        blank(args.out)
    if args.stage == "score" or (args.stage == "all" and read(args.out / "calibration.json")["passed"]):
        score(args.out)


if __name__ == "__main__":
    main()
