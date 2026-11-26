"""Test paired Doppler intervals using independent FRGen21 vehicle velocity."""

import csv
from collections import Counter
import json
from pathlib import Path
from typing import NamedTuple
from zipfile import ZipFile

import numpy as np

from .empty_scene_calibration import interval
from .operanet_observations import sha256_file
from .zf_frgen21_pcd import read_frame
from .zf_frgen21_reference import OUT, PANELS, bounds, protocol_hash, read_references, write_json

GRID = np.arange(-550, 551)/10
GRID = GRID[np.lexsort((GRID, abs(GRID)))]
METHODS = ("dual", "short_pair", "long_pair", "short_single", "long_single", "dual_long_gap", "time_swap", "center_only")
VIEWS = {"central": (15., 8.), "wide": (45., 12.)}


class Evidence(NamedTuple):
    rays: np.ndarray
    doppler: np.ndarray
    profile: np.ndarray


def wrapped(values, period):
    return (values+period/2) % period - period/2


def profile(rays, doppler, period):
    residual = wrapped(doppler[None, :] + GRID[:, None]*rays[None, :, 0], period)
    return np.minimum(residual**2, .75**2).mean(axis=1)


def estimate(loss):
    return GRID[np.flatnonzero(loss <= loss.min()+1e-12)[0]]


def observe(frame, sequence_id, index, view):
    direction_norm = np.linalg.norm(frame.xyz, axis=1)
    valid = (direction_norm >= 4) & (direction_norm <= 80) & np.isfinite(frame.doppler)
    xyz = frame.xyz[valid]
    az = np.rad2deg(np.arctan2(xyz[:, 1], xyz[:, 0]))
    el = np.rad2deg(np.arctan2(xyz[:, 2], np.linalg.norm(xyz[:, :2], axis=1)))
    extent, elevation = VIEWS[view]
    inside = (abs(el) <= elevation) & (abs(az) <= extent)
    bands = np.digitize(az, [-extent/3, extent/3])
    rng = np.random.default_rng([38011, sequence_id, index, tuple(VIEWS).index(view)])
    selected = []
    for band in range(3):
        usable = np.flatnonzero(inside & (bands == band))
        if len(usable) < 6:
            return None
        selected.append(rng.choice(usable, size=6, replace=False))
    selection = np.concatenate(selected)
    rays = xyz[selection]/direction_norm[valid][selection, None]
    doppler = frame.doppler[valid][selection]
    return Evidence(rays, doppler, profile(rays, doppler, frame.period))


def frame_statistics(frame, counters):
    ranges = np.linalg.norm(frame.xyz, axis=1)
    mask = np.isfinite(ranges) & (ranges > 0) & np.isfinite(frame.doppler)
    mask &= np.isfinite(frame.range_m) & np.isfinite(frame.azimuth_rad) & np.isfinite(frame.elevation_rad)
    azimuth = np.arctan2(frame.xyz[mask, 1], frame.xyz[mask, 0])
    elevation = np.arctan2(frame.xyz[mask, 2], np.linalg.norm(frame.xyz[mask, :2], axis=1))
    err_range = abs(frame.range_m[mask]-ranges[mask])
    err_az = abs(wrapped(frame.azimuth_rad[mask]-azimuth, 2*np.pi))
    err_el = abs(frame.elevation_rad[mask]-elevation)
    counters["points"] += len(ranges)
    counters["comparable_points"] += int(mask.sum())
    counters["bounded_velocity_points"] += int((abs(frame.doppler[mask]) <= frame.period/2 + .005).sum())
    for name, diff in (("range_max_error_m", err_range), ("azimuth_max_error_rad", err_az),
                       ("elevation_max_error_rad", err_el)):
        if len(diff):
            counters[name] = max(counters[name], float(diff.max()))


def read_profiles(archive_path, sequence, indices, ref):
    times, periods, summary = {}, {}, Counter()
    views = {view: {} for view in VIEWS}
    offsets = []
    with ZipFile(archive_path) as archive:
        epoch = read_frame(archive, sequence, 0).timestamp_ns
        for index in indices:
            frame = read_frame(archive, sequence, index)
            time = (frame.timestamp_ns-epoch)/1e9
            offset = abs(time-ref.time[index])*1e3
            times[index], periods[index] = time, frame.period
            offsets.append(offset)
            frame_statistics(frame, summary)
            if offset <= 1:
                for view in VIEWS:
                    evidence = observe(frame, int(sequence[-2:]), index, view)
                    if evidence is not None:
                        views[view][index] = evidence
    ids = np.array(indices)
    close = np.diff(ids) == 1
    steps = np.diff(np.fromiter(times.values(), dtype=float))
    if (steps <= 0).any():
        raise ValueError(f"Non-monotonic point-cloud timestamps in {sequence}")
    pool = sorted(set(periods.values()))
    if len(pool) != 2 or not 30 <= pool[0] <= 35 or not 41 <= pool[1] <= 46:
        raise ValueError(f"Unexpected Doppler modes in {sequence}: {pool}")
    period_array = np.fromiter(periods.values(), dtype=float)
    summary = dict(summary)
    summary.update({
        "planned_frames": len(indices), "pcd_time_error_ms": bounds(np.array(offsets)),
        "pcd_time_passed": bool(max(offsets) <= 1),
        "within_plan_adjacent_pairs": int(close.sum()),
        "within_plan_same_mode_despite_adjacent": int((close & (np.diff(period_array) == 0)).sum()),
        "within_plan_adjacent_step_s": bounds(steps[close]) if close.any() else None,
        "period_histogram": {str(value): int((period_array == value).sum()) for value in pool},
        "frames_with_18_selected": {view: len(value) for view, value in views.items()},
    })
    return times, periods, views, summary


def paired_indices(times, periods, center, per_mode, position):
    t = times[center]
    period = periods[center]
    short, long = sorted(per_mode)
    other = long if period == short else short
    candidates = {}
    for mode, pool in per_mode.items():
        pts = np.array(pool)
        secs = np.array([times[i] for i in pool])
        allowed = abs(secs-t) <= .34+1e-10
        pts = pts[allowed]
        candidates[mode] = sorted(pts.tolist(), key=lambda i: (abs(times[i]-t), i))
    neighbors = {}
    for mode in (short, long):
        pair = tuple(i for i in candidates[mode] if abs(times[i]-t) <= .23+1e-10)[:2]
        if len(pair) != 2 or abs(times[pair[1]]-times[pair[0]]) > .24+1e-10:
            return None
        neighbors[mode] = pair
    possible = candidates[other]
    if not possible or abs(times[possible[0]]-t) > .12+1e-10:
        return None
    opposite = possible[0]
    same_mode_span = max(abs(times[a]-times[b]) for a, b in neighbors.values())
    far = next((j for j in possible if abs(times[j]-t)+1e-10 >= same_mode_span), None)
    if far is None:
        return None
    pool = per_mode[other]
    displaced = pool[(position[opposite]+len(pool)//2) % len(pool)]
    if abs(times[displaced]-t) < 5:
        return None
    return {"dual": (center, opposite), "short_pair": neighbors[short], "long_pair": neighbors[long],
            "short_single": neighbors[short][:1], "long_single": neighbors[long][:1],
            "dual_long_gap": (center, far), "time_swap": (center, displaced), "center_only": (center,)}


def clean_fold_fraction(closing, modes):
    return float(((closing >= modes[1]/2+.50) & (closing <= modes[0]-.50)).mean())


def ray_truth(supported, ref, index, period, modes, predicted):
    doppler_truth = -(supported.rays@ref.sensor_velocity[index])
    closing = -doppler_truth
    half = period/2
    folded = (abs(doppler_truth) > half)
    residual = abs(wrapped(supported.doppler-doppler_truth, period))
    branches = np.rint((doppler_truth-supported.doppler)/period)
    predicted_branches = np.rint((-supported.rays[:, 0]*predicted-supported.doppler)/period)
    return {
        "clean_both": clean_fold_fraction(closing, modes),
        "folded": float(folded.mean()),
        "positive_observed": float((supported.doppler > 0).mean()),
        "circular_median_mps": float(np.median(residual)),
        "circular_below_0p5": float((residual <= .50).mean()),
        "branch_agreement": float((branches == predicted_branches).mean()),
        "ignored_axis_radial_max_mps": float(abs(supported.rays[:, 1:]@ref.sensor_velocity[index, 1:]).max()),
    }


def evaluate_center(row, pairing, lookup, periods, times, ref, class_name, view, central_status):
    if view == "wide" and central_status != "pass":
        return "central_not_common"
    if pairing is None:
        return "temporal_pairing"
    local = sorted({index for method, pair in pairing.items() if method != "time_swap" for index in pair})
    involved = set(local).union(pairing["time_swap"])
    speed = ref.body_velocity[local, 0]
    row["local_reference_speed_span_mps"] = float(np.ptp(speed))
    for name, pair in pairing.items():
        row[name+"_i0"] = pair[0]
        row[name+"_i1"] = pair[1] if len(pair) == 2 else None
        row[name+"_span_s"] = abs(times[pair[0]]-times[pair[-1]])
    row["wrong_time_reference_speed_change_mps"] = abs(ref.body_velocity[pairing["time_swap"][1], 0]-row["ref_vx_mps"])
    if np.ptp(speed) > .50:
        return "reference_motion_changes"
    if not involved.issubset(lookup):
        return "point_or_timestamp_gate"
    modes = sorted(set(periods.values()))
    row["min_clean_both_fraction"] = min(clean_fold_fraction(lookup[i].rays@ref.sensor_velocity[i], modes) for i in local)
    if class_name == "both" and view == "central" and row["min_clean_both_fraction"] < .80:
        return "dual_exceedance_on_rays"
    truth = row["ref_vx_mps"]
    near_mask = abs(GRID-truth) <= 1
    alias_mask = abs(GRID-truth) >= 10
    for name, indices in pairing.items():
        losses = np.array([lookup[i].profile for i in indices]).mean(axis=0)
        row[name+"_vx_mps"] = estimate(losses)
        row[name+"_near_loss"] = float(losses[near_mask].min())
        row[name+"_alternate_loss"] = float(losses[alias_mask].min())
    for i in pairing["dual"]:
        name = "short" if periods[i] == modes[0] else "long"
        fields = ray_truth(lookup[i], ref, i, periods[i], modes, row["dual_vx_mps"])
        row.update({name+"_"+key: value for key, value in fields.items()})
    return "pass"


def sequence_rows(sequence, plan, ref, data):
    times, periods, views, _ = data
    per_mode = {p: [i for i, value in periods.items() if value == p] for p in sorted(set(periods.values()))}
    positions = {value: pos for pool in per_mode.values() for pos, value in enumerate(pool)}
    output = []
    for panel, anchors in plan["anchors"].items():
        for center in anchors:
            pairs = paired_indices(times, periods, center, per_mode, positions)
            central_status = None
            for view, lookup in views.items():
                row = {"sequence": sequence, "panel": panel, "view": view, "center": center,
                       "t_s": times[center], "block": int(np.floor(times[center]/5)),
                       "ref_vx_mps": float(ref.body_velocity[center, 0]), "center_period_mps": periods[center]}
                status = evaluate_center(row, pairs, lookup, periods, times, ref, panel, view, central_status)
                if view == "central":
                    central_status = status
                row["status"] = status
                output.append(row)
    return output


def replay_csv(rows):
    path = OUT / "windows.csv"
    ordered = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", newline="", encoding="utf-8") as handle:
        output = csv.DictWriter(handle, fieldnames=ordered)
        output.writeheader()
        output.writerows(rows)
    return sha256_file(path)


def group_rows(rows):
    by_block = {}
    for row in rows:
        if row["status"] == "pass":
            key = (row["sequence"], row["block"])
            by_block.setdefault(key, []).append(row)
    return [by_block[key] for key in sorted(by_block) if len(by_block[key]) >= 8]


def nofit_by_sequence(rows):
    counts = {seq: Counter(r["status"] for r in rows if r["sequence"] == seq)
              for seq in sorted({row["sequence"] for row in rows})}
    return {name: dict(value) for name, value in counts.items()}


def score_panel(rows, reference_valid):
    groups = group_rows(rows)
    scores = {"opportunities": len(rows), "status_by_sequence": nofit_by_sequence(rows),
              "blocks": len(groups), "block_centers": [len(item) for item in groups],
              "block_ids": [[rows[0]["sequence"], rows[0]["block"]] for rows in groups], "passed": False}
    if not groups:
        return scores
    kept = sum(groups, [])
    errors = {name: [np.array([row[name+"_vx_mps"]-row["ref_vx_mps"] for row in block]) for block in groups]
              for name in METHODS}
    draws = np.random.default_rng(38017).integers(len(groups), size=(10000, len(groups)))
    error_arrays = {key: np.array([abs(e).mean() for e in segments]) for key, segments in errors.items()}
    summary_mae = {name: interval(values, draws) for name, values in error_arrays.items()}
    normal_gain = {name: interval(error_arrays[name]-error_arrays["dual"], draws)
                   for name in ("short_pair", "long_pair", "short_single", "long_single", "time_swap")}
    longer_gain = {name: interval(error_arrays[name]-error_arrays["dual_long_gap"], draws)
                   for name in ("short_pair", "long_pair")}
    per_seq = dict(Counter(row["sequence"] for row in kept))
    scores.update({
        "included": len(kept), "included_by_sequence": per_seq,
        "mae_mps": summary_mae,
        "signed_error_mps": {name: interval(np.array([e.mean() for e in segments]), draws)
                             for name, segments in errors.items()},
        "fraction_within_1mps": {name: interval(np.array([(abs(e) <= 1).mean() for e in segments]), draws)
                                 for name, segments in errors.items()},
        "fraction_large_alias_error": {name: interval(np.array([(abs(e) >= 8).mean() for e in segments]), draws)
                                       for name, segments in errors.items()},
        "dual_mae_gain": normal_gain, "dual_long_gap_mae_gain": longer_gain,
        "actual_pair_span_p50_p90_max_s": {name: bounds(np.array([row[name+"_span_s"] for row in kept])) for name in METHODS},
        "wrong_time_reference_speed_change_mps": bounds(np.array([row["wrong_time_reference_speed_change_mps"] for row in kept])),
        "actual_ray_audit_means": {name: float(np.mean([row[name] for row in kept]))
                                   for name in kept[0] if name.startswith(("short_", "long_")) and name.endswith(
                                       ("clean_both", "folded", "positive_observed", "circular_median_mps",
                                        "circular_below_0p5", "branch_agreement", "ignored_axis_radial_max_mps"))},
    })
    aliases = {key: np.array([row[key+"_alternate_loss"]-row[key+"_near_loss"] for row in kept])
               for key in ("short_single", "long_single", "dual", "short_pair", "long_pair", "dual_long_gap")}
    tie = (abs(aliases["short_single"]) <= .1) & (abs(aliases["long_single"]) <= .1)
    scores["alias_profile"] = {
        "far_minus_near_loss_q10_q50_q90": {name: np.quantile(value, [.1, .5, .9]).tolist() for name, value in aliases.items()},
        "both_single_modes_have_near_alias": int(tie.sum()),
        "dual_within_1mps_on_near_alias": int(sum(ok and abs(row["dual_vx_mps"]-row["ref_vx_mps"]) <= 1
                                                for row, ok in zip(kept, tie))),
    }
    scores["passed"] = bool(reference_valid and len(groups) >= 6 and len(per_seq) >= 2 and summary_mae["dual"][2] <= 1
                            and min(value[1] for value in normal_gain.values()) > 0
                            and min(value[1] for value in longer_gain.values()) > 0)
    return scores


def recorded_inputs():
    protocol = protocol_hash()
    addon = sha256_file(OUT / "pairing_addendum.md")
    if addon != (OUT / "pairing_addendum.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Pairing addendum hash mismatch")
    plan_path, screen_path = OUT / "rf_plan.json", OUT / "reference_screen.json"
    frozen = json.loads(plan_path.read_text(encoding="utf-8"))
    screen = json.loads(screen_path.read_text(encoding="utf-8"))
    planned_sha, screened_sha = sha256_file(plan_path), sha256_file(screen_path)
    if frozen["protocol_sha256"] != protocol or frozen["reference_screen_sha256"] != screened_sha:
        raise ValueError("RF plan does not match frozen reference screening")
    refs, manifest = read_references()
    if screen["reference_acquisition_sha256"] != manifest:
        raise ValueError("Source references changed since screening")
    acquisition_path = OUT / "rf_acquisition.json"
    acquisition = json.loads(acquisition_path.read_text(encoding="utf-8"))
    if acquisition["plan_sha256"] != planned_sha:
        raise ValueError("Acquired radar subset does not match the reference-driven plan")
    sources = {}
    for sequence in frozen["sequences"]:
        source = acquisition["archives"][sequence]
        archive_path = Path(source["path"])
        if sha256_file(archive_path) != source["sha256"]:
            raise ValueError(f"Changed radar archive for {sequence}")
        sources[sequence] = archive_path
    provenance = {
        "protocol_sha256": protocol, "pairing_addendum_sha256": addon, "plan_sha256": planned_sha,
        "reference_screen_sha256": screened_sha, "reference_acquisition_sha256": manifest,
        "rf_acquisition_sha256": sha256_file(acquisition_path),
    }
    return frozen["sequences"], refs, sources, provenance


def main():
    plan, refs, sources, provenance = recorded_inputs()
    qa, rows = {}, []
    for sequence in plan:
        data = read_profiles(sources[sequence], sequence, plan[sequence]["frames"], refs[sequence])
        qa[sequence] = data[-1] | {"reference_passed": refs[sequence].evidence["passed"]}
        rows.extend(sequence_rows(sequence, plan[sequence], refs[sequence], data))
    ref_valid = all(value["reference_passed"] and value["pcd_time_passed"] for value in qa.values())
    panels = {(panel, view): [row for row in rows if row["panel"] == panel and row["view"] == view]
              for panel in PANELS for view in VIEWS}
    summaries = {f"{panel}_{view}": score_panel(panel_rows, ref_valid)
                 for (panel, view), panel_rows in panels.items()}
    by_sequence = {sequence: score_panel([row for row in panels["both", "central"] if row["sequence"] == sequence], ref_valid)
                   for sequence in plan}
    write_json(OUT / "results.json", provenance | {
        "windows_sha256": replay_csv(rows), "reference_valid": ref_valid, "input_quality": qa,
        "panels": summaries, "central_both_by_sequence": by_sequence,
    })
    for name, values in summaries.items():
        means = {key: round(value[0], 4) for key, value in values.get("mae_mps", {}).items()}
        print(name, "blocks", values["blocks"], "included", values.get("included", 0), "passed", values["passed"], means)


if __name__ == "__main__":
    main()
