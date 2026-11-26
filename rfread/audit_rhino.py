"""Audit Rhino geometry, plan membership, and archived scores without opening RF."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "physical_cycles" / "47"
C = 299_792_458.
SYMBOLS = 100
CALIBRATION = (20, 50, 80, 110, 250, 280, 310, 340)
PRIMARY = (30, 40, 60, 70, 90, 100, 120, 130, 230, 240, 260, 270, 290, 300, 320, 330)
RULES = {
    "calibration": ("overlap_delay_split_doppler", CALIBRATION, 2),
    "main": ("overlap_delay_split_doppler", PRIMARY, 4),
    "easy": ("separated_both", PRIMARY, 2),
    "both_overlap": ("overlap_both", (150, 160, 200, 210), 2),
    "backscatter": ("overlap_delay_split_doppler", (0, 10, 350), 2),
    "forward_scatter": ("overlap_both", (170, 180, 190), 2),
}
SHUFFLES = tuple(f"slow_shuffle_{seed}" for seed in (470071, 470072, 470073))
METHODS = {"ordered", "no_static_removal", "doppler_only", "delay_only",
           "reverse_time", "short_aperture", "template", *SHUFFLES}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def source_path(entry):
    path = ROOT / entry["path"]
    require(digest(path) == entry["sha256"], f"Source hash changed for {path.name}.")
    return path


def read_unit(dataset, expected_unit):
    require(dataset.attrs["BaseUnit"] == expected_unit, f"Unexpected unit at {dataset.name}.")
    scale = float(dataset.attrs["UnitScaler"])
    require(np.isfinite(scale) and scale > 0, f"Invalid scale at {dataset.name}.")
    return dataset[...].astype(float) * scale


def get_coordinates(path, moving=False):
    with h5py.File(path, "r") as source:
        poses = source["PoseData"]
        coordinates = np.stack([read_unit(poses["Pos" + dim], "m") for dim in "XYZ"], axis=-1)
        if moving:
            timing = poses["MetaData/Snapshot"]
            return coordinates, timing["Index"][...].ravel(), read_unit(timing["TimeStamp"], "s").ravel()
        return coordinates, read_unit(poses["MetaData/Angle/BistaticAngle"], "deg").ravel()


def finite_slope(values, step):
    # The OLS slope on a uniform grid is a weighted sum of finite differences.
    # Each difference repeats in all subsequent position samples in the slope.
    n = values.shape[-1]
    j = np.arange(1, n)
    weights = j * (n - j)
    return np.sum(np.diff(values, axis=-1) * (weights / weights.sum()), axis=-1) / step


def rebuild_geometry(acquisition, saved):
    sources = acquisition["sources"]
    axis_path = source_path(acquisition["rf_axes"])
    with np.load(axis_path, allow_pickle=False) as axes:
        time, index = [axes[key].ravel() for key in ("time_s", "snapshot_index")]
        frequency, angle = [axes[key].ravel() for key in ("frequency_hz", "angle_deg")]
    require(len(time) == 15600 and np.array_equal(index, np.arange(len(time))), "Native RF indices changed.")
    require(len(frequency) == 1024 and len(angle) == 36, "Native RF axes changed.")
    dt, df = 64e-6, 156250.
    require(np.allclose(np.diff(time), dt, atol=1e-14, rtol=0)
            and np.all(np.diff(frequency) == df), "RF interval changed.")
    tx, _ = get_coordinates(source_path(sources["tx"]))
    rx, rx_angle = get_coordinates(source_path(sources["rx"]))
    require(tx.shape == (1, 3) and rx.shape == (36, 3) and np.array_equal(angle, rx_angle),
            "Reference receiver axes do not match RF settings.")
    raw = [get_coordinates(source_path(sources[name]), moving=True) for name in ("sphere_1", "sphere_2")]
    clocks = []
    for _, sphere_index, sphere_time in raw:
        require(np.array_equal(sphere_index, index), "A sphere has a different snapshot index.")
        require(np.all(np.diff(sphere_time) > 0), "A sphere clock is not strictly increasing.")
        maximum = float(np.max(abs(sphere_time - time)))
        require(maximum < 1e-9, "Recorded position and waveform clocks differ.")
        clocks.append(maximum)
    spheres = np.stack([coordinates for coordinates, _, _ in raw])
    require(spheres.shape == (2, len(time), 3) and np.isfinite(spheres).all(), "Invalid sphere positions.")

    to_tx = spheres - tx[0]
    to_rx = spheres[:, :, None] - rx
    tx_leg = np.linalg.norm(to_tx, axis=-1)
    rx_leg = np.linalg.norm(to_rx, axis=-1)
    propagation = (tx_leg[:, :, None] + rx_leg) / C
    n_windows = len(time) // SYMBOLS
    starts = np.arange(n_windows) * SYMBOLS
    delay_samples = propagation.reshape(2, n_windows, SYMBOLS, len(angle)).transpose(1, 3, 0, 2)
    delay = delay_samples[..., 50]
    carrier = frequency[512]
    doppler = -finite_slope(delay_samples, dt) * carrier
    drift = abs(finite_slope(delay_samples[..., :25], dt)
                - finite_slope(delay_samples[..., -25:], dt)) * carrier
    require(np.array_equal(starts, saved["starts"]) and np.array_equal(angle, saved["angles"]),
            "Archived reference indices do not match native axes.")
    observed = {}
    for name, values, tolerance in (("delay_s", delay, 1e-15),
                                    ("doppler_hz", doppler, 1e-8), ("drift_hz", drift, 1e-8)):
        gap = float(np.max(abs(values - saved[name])))
        require(gap <= tolerance, f"Independent path geometry disagrees in {name}.")
        observed[name] = gap

    delay_bin, doppler_bin = 1. / (len(frequency) * df), 1. / (SYMBOLS * dt)
    delay_gap = abs(delay[..., 1] - delay[..., 0]) / delay_bin
    doppler_gap = abs(doppler[..., 1] - doppler[..., 0]) / doppler_bin
    stable = np.max(drift, axis=-1) / doppler_bin <= .25
    split_doppler = stable & (doppler_gap >= 2.) & (np.min(abs(doppler), axis=-1) / doppler_bin >= .6)
    split_doppler &= np.sign(doppler[..., 0]) != np.sign(doppler[..., 1])
    masks = {
        "overlap_delay_split_doppler": (delay_gap <= .8) & split_doppler,
        "overlap_both": (delay_gap <= .8) & (doppler_gap <= .7) & stable,
        "separated_both": (delay_gap >= 1.3) & split_doppler,
    }
    for name, mask in masks.items():
        require(np.array_equal(mask, saved[name]), f"Independent geometry changes {name} eligibility.")

    midpoint = starts + 50
    v = (spheres[:, midpoint + 1] - spheres[:, midpoint - 1]) / (2 * dt)
    projection_vectors = (
        (to_tx[:, midpoint] / tx_leg[:, midpoint, None])[:, :, None]
        + to_rx[:, midpoint] / rx_leg[:, midpoint, :, None]
    )
    centered_velocity_fd = -np.einsum("swaq,swq->was", projection_vectors, v) * carrier / C
    away_from_endfire = np.minimum(angle % 180, 180 - angle % 180) > 10
    primary = masks["overlap_delay_split_doppler"] & away_from_endfire
    double = masks["overlap_both"] & away_from_endfire
    direct_delay = np.linalg.norm(rx - tx[0], axis=-1) / C
    target_from_direct = (np.min(delay, axis=-1) - direct_delay[None, :]) / delay_bin
    rotation = spheres[0] - spheres[1]
    orientation = np.unwrap(np.arctan2(rotation[:, 1], rotation[:, 0]))
    return {
        "starts": starts, "angles": angle, "delay_ns": delay * 1e9, "doppler_hz": doppler,
        "masks": masks, "summary": {
            "maximum_reference_clock_offsets_s": clocks,
            "carrier_hz": float(carrier),
            "native_delay_ns": delay_bin * 1e9,
            "native_doppler_hz": doppler_bin,
            "rotor_sweep_deg": float(np.rad2deg(orientation[-1] - orientation[0])),
            "maximum_archived_geometry_residual": observed,
            "projected_midpoint_velocity_vs_path_fit_main_hz": np.quantile(
                abs(centered_velocity_fd - doppler)[primary], [.5, .95, 1.],
            ).tolist(),
            "main_geometry_target_from_direct_delay_bins_median": float(np.median(target_from_direct[primary])),
            "double_overlap_target_from_direct_delay_bins_median": float(np.median(target_from_direct[double])),
        },
    }


def expected_plan(geometry):
    start_axis, angle_axis = geometry["starts"], geometry["angles"]
    result = set()
    for half in (0, 1):
        for split in ("calibration", "holdout"):
            candidates = {}
            phase = (start_axis // 100 % 78) // 6
            split_ok = (phase % 4 == 0) == (split == "calibration")
            half_ok = (start_axis // 7800) == half
            for panel, (mask_name, sites, count) in RULES.items():
                if (panel == "calibration") != (split == "calibration"):
                    continue
                for angle in sites:
                    mask = geometry["masks"][mask_name][:, np.flatnonzero(angle_axis == angle)[0]]
                    available = set(start_axis[mask & half_ok & split_ok].tolist())
                    if len(available) >= count:
                        candidates[(panel, angle)] = (count, available)
            prior = []
            while candidates:
                votes = Counter(start for _, options in candidates.values() for start in options if start not in prior)
                require(bool(votes), "The declared plan quota cannot be filled.")
                chosen = min(votes, key=lambda start: (
                    -votes[start],
                    -min((abs(start - used) for used in prior), default=0),
                    start,
                ))
                prior.append(chosen)
                for key, (remaining, options) in list(candidates.items()):
                    if chosen not in options:
                        continue
                    panel, angle = key
                    result.add((angle, chosen, panel, split, half, (chosen // 100 % 78) // 6))
                    if remaining == 1:
                        del candidates[key]
                    else:
                        candidates[key] = (remaining - 1, options)
    return result


def check_plan(directory, geometry, plan):
    require(plan["reference_windows_sha256"] == digest(directory / "reference_windows.npz")
            and plan["protocol_sha256"] == digest(directory / "protocol.md"), "Plan source hash changed.")
    require(plan["frame_symbols"] == SYMBOLS, "Plan window width changed.")
    fields = ("angle_deg", "start", "panel", "split", "half", "phase_group")
    frames = [tuple(row[field] for field in fields) for row in plan["frames"]]
    require(len(frames) == len({row[:2] for row in frames}), "A site-window is reused across panels.")
    require(set(frames) == expected_plan(geometry), "Archived plan disagrees with optics-only greedy rule.")
    calib = [row for row in frames if row[3] == "calibration"]
    held = [row for row in frames if row[3] == "holdout"]
    require(not ({row[0] for row in calib} & {row[0] for row in held})
            and not ({row[-1] for row in calib} & {row[-1] for row in held}),
            "Calibration and held-out site/phase groups overlap.")
    counts = Counter(row[2] for row in frames)
    require(counts["main"] == 128 and len({row[0] for row in held if row[2] == "main"}) == 16,
            "Primary held-out coverage changed.")
    return frames, {
        "windows_by_panel": dict(sorted(counts.items())),
        "calibration_phases": sorted({row[-1] for row in calib}),
        "held_out_phases": sorted({row[-1] for row in held}),
        "raw_time_slices_reused_across_sites": len(frames) - len({row[1] for row in frames}),
    }


def verify_archive(predictions, frames):
    methods = list(map(str, predictions["methods"]))
    require(set(methods) == METHODS and len(methods) == len(METHODS), "Archived method names changed.")
    saved_frames = list(zip(predictions["angle_deg"].tolist(), predictions["start"].tolist(),
                            list(map(str, predictions["panel"])), predictions["phase_group"].tolist()))
    identities = {(angle, start, panel, phase) for angle, start, panel, _, _, phase in frames}
    held = {row for row in identities if row[2] != "calibration"}
    require(len(saved_frames) == len(set(saved_frames))
            and (set(saved_frames) == identities or set(saved_frames) == held),
            "Prediction metadata differs from the frozen frame plan.")
    for field in ("delay_ns", "doppler_hz", "relative_score"):
        require(predictions[field].shape == (len(methods), len(saved_frames), 6),
                f"Bad prediction axes for {field}.")
    return methods, saved_frames


def assign_peaks(picks, truth, axes):
    """Compare every feasible partial two-target assignment in a small gate."""
    gate = np.array([5., 62.5])[axes]
    residual = abs(picks[:, None, :, axes] - truth[:, :, None, axes])
    allowed = np.all(residual <= gate, axis=-1)
    if 1 in axes:
        allowed &= np.sign(picks[:, None, :, 1]) == np.sign(truth[:, :, None, 1])
    costs = np.sum((residual / gate) ** 2, axis=-1)
    frame_count, peak_count, _ = picks.shape
    best_count = np.zeros(frame_count, dtype=int)
    best_cost = np.zeros(frame_count)
    assignment = np.full((frame_count, 2), -1, dtype=int)
    # Missing assignments are evaluated after real peak indices. Distinct
    # real indices ensure that no peak can count toward two sphere targets.
    for first in range(peak_count + 1):
        for second in range(peak_count + 1):
            if first == second and first < peak_count:
                continue
            count = int(first < peak_count) + int(second < peak_count)
            if count == 0:
                continue
            feasible = np.ones(frame_count, dtype=bool)
            cost = np.zeros(frame_count)
            pair = (first, second)
            for target, peak in enumerate(pair):
                if peak < peak_count:
                    feasible &= allowed[:, target, peak]
                    cost += costs[:, target, peak]
            improve = feasible & ((count > best_count) | ((count == best_count) & (cost < best_cost)))
            best_count[improve] = count
            best_cost[improve] = cost[improve]
            assignment[improve] = [peak if peak < peak_count else -1 for peak in pair]
    return assignment, best_count


def method_metrics(method, peaks, truth, wavelength):
    measured = {}
    if method not in ("doppler_only", "delay_only"):
        for top, suffix in ((2, ""), (4, "_top4")):
            assignments, counts = assign_peaks(peaks[:, :top], truth, [0, 1])
            measured["both_joint" + suffix] = counts == 2
            measured["any_joint" + suffix] = counts >= 1
            measured["unmatched" + suffix] = np.isfinite(peaks[:, :top]).all(axis=-1).sum(axis=-1) - counts
            if top == 2:
                actual = np.take_along_axis(peaks[..., 1], np.maximum(assignments, 0), axis=1)
                error = abs(actual - truth[..., 1])
                measured["joint_range_rate_mae_mps"] = (
                    np.where(assignments >= 0, error, 156.25).mean(axis=-1) * wavelength
                )
                measured["matched_abs_hz_sum"] = np.where(assignments >= 0, error, 0.).sum(axis=-1)
                measured["matched_count"] = counts
    if method != "delay_only":
        assignments, counts = assign_peaks(peaks[:, :2], truth, [1])
        measured["both_doppler"] = counts == 2
        actual = np.take_along_axis(peaks[..., 1], np.maximum(assignments, 0), axis=1)
        error = abs(actual - truth[..., 1])
        measured["doppler_range_rate_mae_mps"] = (
            np.where(assignments >= 0, error, 156.25).mean(axis=-1) * wavelength
        )
    if method != "doppler_only":
        _, counts = assign_peaks(peaks[:, :2], truth, [0])
        measured["both_delay"] = counts == 2
    return measured


def truth_for(frames, geometry):
    start = np.searchsorted(geometry["starts"], [row[1] for row in frames])
    site = np.searchsorted(geometry["angles"], [row[0] for row in frames])
    return np.dstack((geometry["delay_ns"][start, site], geometry["doppler_hz"][start, site]))


def check_template(geometry, frames, prediction, methods, saved_frames):
    calibration = {}
    for angle in CALIBRATION:
        selected = [row for row in frames if row[2] == "calibration" and row[0] == angle]
        truth = truth_for(selected, geometry)
        require(len(truth) == 4 and np.all(truth[:, 0, 1] * truth[:, 1, 1] < 0),
                "The template's calibration truth changed.")
        sorted_truth = np.array([row[np.argsort(row[:, 1])] for row in truth])
        calibration[angle] = np.median(sorted_truth, axis=0)
    tid = methods.index("template")
    maximum = 0.
    for i, (angle, *_rest) in enumerate(saved_frames):
        sites = [value for value in CALIBRATION if (value < 180) == (angle < 180)]
        coords = np.stack([calibration[site] for site in sites])
        interpolated = np.reshape([np.interp(angle, sites, axis) for axis in coords.reshape(len(sites), 4).T], (2, 2))
        actual = np.column_stack((prediction["delay_ns"][tid, i, :2], prediction["doppler_hz"][tid, i, :2]))
        require(np.isfinite(actual).all(), "A template prediction is missing.")
        maximum = max(maximum, float(np.max(abs(interpolated - actual))))
        require(np.isnan(prediction["delay_ns"][tid, i, 2:]).all()
                and np.isnan(prediction["doppler_hz"][tid, i, 2:]).all(), "Template gained additional peaks.")
    require(maximum < 1e-8, "No-RF template does not reconstruct from the frozen calibration sites.")
    return maximum


def bootstrap_weights(sites, phases):
    rng = np.random.default_rng(470090)

    def counts(values):
        keys, index = np.unique(values, return_inverse=True)
        selected = rng.integers(0, len(keys), size=(4096, len(keys)))
        n = np.zeros((len(selected), len(keys)), dtype=np.int16)
        np.add.at(n, (np.arange(len(n))[:, None], selected), 1)
        return n[:, index]

    weights = counts(sites) * counts(phases)
    totals = weights.sum(axis=1)
    keep = totals > 0
    return weights[keep] / totals[keep, None]


def metric(values, weights):
    low, high = np.quantile(weights @ values, [.025, .975])
    return [float(np.mean(values)), float(low), float(high)]


def verify_results(geometry, predictions, methods, frames, results):
    scores = {}
    wavelength = C / geometry["summary"]["carrier_hz"]
    require(results["primary_tolerances"] == [5., 62.5], "Matching tolerances changed.")
    require(abs(results["wavelength_m"] - wavelength) <= 1e-14, "Wavelength changed.")
    for panel in results["panels"]:
        use = np.array([row[2] == panel for row in frames])
        if not use.any():
            require(panel == "calibration", f"Results include an unobserved panel {panel}.")
            continue
        selected = [row for row in frames if row[2] == panel]
        weights = bootstrap_weights([row[0] for row in selected], [row[3] for row in selected])
        truth = truth_for(selected, geometry)
        outcomes = {}
        for i, method in enumerate(methods):
            peaks = np.stack((predictions["delay_ns"][i, use], predictions["doppler_hz"][i, use]), axis=-1)
            outcomes[method] = method_metrics(method, peaks, truth, wavelength)
        outcomes["slow_shuffle"] = {
            key: np.mean([outcomes[name][key] for name in SHUFFLES], axis=0)
            for key in outcomes[SHUFFLES[0]]
        }
        panel_scores = results["panels"][panel]
        require(panel_scores["n_frames"] == len(selected) and panel_scores["bootstrap_draws"] == len(weights),
                f"Rows or bootstrap denominator disagree in {panel}.")
        verified = {}
        for method, values in outcomes.items():
            target = panel_scores["methods"][method]
            checked = {}
            for key, entries in values.items():
                if key in ("matched_abs_hz_sum", "matched_count"):
                    continue
                actual = metric(entries.astype(float), weights)
                require(np.allclose(actual, target[key], atol=1e-10, rtol=0),
                        f"Score mismatch in {panel} / {method} / {key}: {actual} vs {target[key]}.")
                checked[key] = actual
            if "matched_count" in values:
                n = values["matched_count"].sum()
                mae = float(values["matched_abs_hz_sum"].sum() * wavelength / n) if n else None
                expected = target["matched_only_mae_mps"]
                require((mae is None and expected is None)
                        or (mae is not None and expected is not None and abs(mae - expected) <= 1e-10),
                        f"Matched-only range-rate error changed in {panel} / {method}.")
                checked["matched_only_mae_mps"] = mae
            verified[method] = checked
        paired = {}
        for key, baseline in (("ordered_minus_shuffle", "slow_shuffle"), ("ordered_minus_template", "template")):
            actual = metric(outcomes["ordered"]["both_joint"].astype(float) - outcomes[baseline]["both_joint"], weights)
            require(np.allclose(actual, panel_scores["paired"][key], atol=1e-10, rtol=0),
                    f"Paired crossover bootstrap mismatch in {panel} / {key}.")
            paired[key] = actual
        scores[panel] = {"methods": verified, "paired": paired, "valid_bootstrap_replicates": len(weights)}
    primary = scores["main"]
    shuffle = primary["paired"]["ordered_minus_shuffle"]
    template = primary["paired"]["ordered_minus_template"]
    status = (primary["methods"]["ordered"]["both_joint"][0] >= .35 and shuffle[0] >= .15
              and template[0] >= .10 and min(shuffle[1], template[1]) > 0)
    require(status == results["confirmed"], "The archived primary decision disagrees with the protocol.")
    return scores, status


def audit(directory, results_name):
    manifest_path = directory / "acquisition.json"
    plan_path = directory / "frame_plan.json"
    ref_path = directory / "reference_windows.npz"
    prediction_path = directory / "predictions.npz"
    results_path = directory / results_name
    manifest = json.loads(manifest_path.read_bytes())
    plan = json.loads(plan_path.read_bytes())
    require(digest(plan_path) == (directory / "frame_plan.sha256").read_text().strip(),
            "Plan changed after freeze.")
    with np.load(ref_path, allow_pickle=False) as archived_ref:
        geometry = rebuild_geometry(manifest, archived_ref)
    frames, plan_summary = check_plan(directory, geometry, plan)
    freeze_path = directory / "freeze.json"
    frozen = json.loads(freeze_path.read_bytes())
    for relpath, expected in frozen.items():
        require(digest(ROOT / relpath) == expected, f"Scoring freeze changed at {relpath}.")
    with np.load(prediction_path, allow_pickle=False) as source:
        prediction = {key: source[key] for key in source.files}
    results = json.loads(results_path.read_bytes())
    methods, observed_frames = verify_archive(prediction, frames)
    residual = check_template(geometry, frames, prediction, methods, observed_frames)
    scores, status = verify_results(geometry, prediction, methods, observed_frames, results)
    return {
        "source_sha256": {path.name: digest(path) for path in
                           (manifest_path, plan_path, ref_path, freeze_path, prediction_path, results_path)},
        "position_and_axes_sha256": {name: row["sha256"] for name, row in
                                     (manifest["sources"] | {"rf_axes": manifest["rf_axes"]}).items()},
        "geometry": geometry["summary"],
        "frame_plan": plan_summary,
        "maximum_no_rf_template_point_residual": residual,
        "primary_gate_recomputed": status,
        "panels": scores,
        "limits": [
            "The position release shares a turntable trajectory between receiver configurations.",
            "Peak archive scoring verifies matching and uncertainty. It does not re-read channel responses.",
            "The direct-path overlap in the double-overlap group limits its use as a causal contrast.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--results-name", default="results.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.directory, args.results_name)
    output = args.output or args.directory / "audit.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "primary_gate_recomputed": report["primary_gate_recomputed"],
        "source_sha256": report["source_sha256"],
    }))


if __name__ == "__main__":
    main()
