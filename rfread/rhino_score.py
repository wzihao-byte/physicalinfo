"""Score the frozen Rhino joint RF and control predictions against independent geometry."""

import argparse
import csv
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from scipy.constants import speed_of_light

from .rhino_delay_doppler import estimate
from .rhino_plan import DIRECTORY, digest


SHUFFLE_SEEDS = (470071, 470072, 470073)
SHUFFLES = tuple(f"slow_shuffle_{seed}" for seed in SHUFFLE_SEEDS)
METHODS = ("ordered", *SHUFFLES, "no_static_removal", "doppler_only", "delay_only",
           "reverse_time", "short_aperture", "template")
SOURCES = tuple(Path(f"rfread/rhino_{suffix}.py") for suffix in (
    "acquire", "reference", "plan", "rf_cache", "delay_doppler", "score",
))
DELAY_TOL_NS = 5.
DOPPLER_TOL_HZ = 62.5
BOOTSTRAP_SEED = 470090
BOOTSTRAP_DRAWS = 4096
MAX_PEAKS = 6


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def frozen_inputs(out):
    files = (*SOURCES, *(out / name for name in (
        "acquisition.json", "selection.md", "reference_protocol.md", "protocol.md", "reference_windows.npz",
        "reference_preview.json", "frame_plan.json", "frame_plan.sha256",
    )))
    return {file.as_posix(): digest(file) for file in files}


def check_freeze(out, requested):
    payload = frozen_inputs(out)
    path = out / "freeze.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise ValueError("Frozen source or evidence changed")
    elif requested:
        write_json(path, payload)
    else:
        raise ValueError("The experiment must be frozen before scoring")


def match(prediction, truth, limit, mode):
    """Maximize one-to-one assignments before minimizing normalized squared error."""
    picks = prediction[:limit, :2]
    delta = np.abs(truth[:, None, :] - picks[None, :, :])
    bounds = np.array([DELAY_TOL_NS, DOPPLER_TOL_HZ])
    gated = delta <= bounds
    gated[:, :, 1] &= np.sign(truth[:, None, 1]) == np.sign(picks[None, :, 1])
    axes = {"joint": slice(None), "delay": slice(None, 1), "doppler": slice(1, None)}[mode]
    allowed = np.all(gated[:, :, axes], axis=-1)
    cost = ((delta / bounds)[:, :, axes] ** 2).sum(axis=-1)
    assignment = np.full(2, -1, dtype=np.int8)
    best = (0, float("inf"))
    # Two distinct dummy indices mean either target can remain unmatched.
    cost = np.pad(cost, ((0, 0), (0, 2)), constant_values=0.)
    allowed = np.pad(allowed, ((0, 0), (0, 2)), constant_values=True)
    for one, two in permutations(range(limit + 2), 2):
        if allowed[0, one] and allowed[1, two]:
            pair_cost = (-(int(one < limit) + int(two < limit)), cost[0, one] + cost[1, two])
            if pair_cost < best:
                best = pair_cost
                assignment[:] = [one if one < limit else -1, two if two < limit else -1]
    return assignment


def derive_truth(reference, frames):
    positions = {int(angle): i for i, angle in enumerate(reference["angles"])}
    windows = {int(start): i for i, start in enumerate(reference["starts"])}
    indices = tuple(zip(*[(windows[row["start"]], positions[row["angle_deg"]]) for row in frames]))
    return np.stack([reference["delay_s"][indices] * 1e9, reference["doppler_hz"][indices]], axis=-1)


def no_rf_template(frames, truth):
    paired = {}
    for angle in sorted({row["angle_deg"] for row in frames if row["split"] == "calibration"}):
        ii = [i for i, row in enumerate(frames) if row["split"] == "calibration" and row["angle_deg"] == angle]
        selected = truth[ii]
        by_sign = np.take_along_axis(selected, np.argsort(selected[:, :, 1], axis=-1)[:, :, None], axis=1)
        paired[angle] = np.median(by_sign, axis=0)
    return paired


def predict_template(calibration, angle):
    same_side = [a for a in calibration if (a < 180) == (angle < 180)]
    values = np.array([calibration[a] for a in same_side])
    result = np.full((MAX_PEAKS, 3), np.nan)
    for i in range(2):
        for coordinate in range(2):
            result[i, coordinate] = np.interp(angle, same_side, values[:, i, coordinate])
    return result


def predict(cache, frames, template, dt, df):
    with np.load(cache, allow_pickle=False) as raw:
        positions = {(int(angle), int(start)): i for i, (angle, start) in enumerate(zip(raw["angles_deg"], raw["starts"]))}
        iq = raw["iq"]
    expected = {(row["angle_deg"], row["start"]) for row in frames}
    if expected != positions.keys() or iq.shape != (len(expected), 100, 1024):
        raise ValueError("Cached IQ windows disagree with the frozen frame plan")
    predictions = np.full((len(METHODS), len(frames), MAX_PEAKS, 3), np.nan)
    for n, row in enumerate(frames):
        angle, start = row["angle_deg"], row["start"]
        prepared = iq[positions[angle, start]]
        for m, method in enumerate(METHODS):
            if method == "template":
                predictions[m, n] = predict_template(template, angle)
                continue
            rng = None
            if method in SHUFFLES:
                seed = SHUFFLE_SEEDS[SHUFFLES.index(method)]
                rng = np.random.default_rng(np.random.SeedSequence([seed, angle, start]))
            peaks = estimate(prepared, dt, df, "slow_shuffle" if method in SHUFFLES else method, rng=rng)
            predictions[m, n] = np.stack([peaks.delay_ns, peaks.doppler_hz, peaks.relative_score], axis=-1)
    return predictions


def per_trial(method, predictions, truth, wavelength, doppler_bin):
    out = {}
    if method not in ("doppler_only", "delay_only"):
        for top in (2, 4):
            index = np.array([match(peaks, targets, top, "joint") for peaks, targets in zip(predictions, truth)])
            hits = (index >= 0).sum(axis=1)
            suffix = "" if top == 2 else "_top4"
            detected = np.isfinite(predictions[:, :top, :2]).all(axis=-1).sum(axis=1)
            out[f"both_joint{suffix}"] = hits == 2
            out[f"any_joint{suffix}"] = hits > 0
            out[f"unmatched{suffix}"] = detected - hits
            if top == 2:
                out["joint_match_first"] = index[:, 0]
                out["joint_match_second"] = index[:, 1]
                frequencies = np.take_along_axis(predictions[:, :, 1], index.clip(0), axis=1)
                delta = np.abs(frequencies - truth[:, :, 1])
                out["joint_range_rate_mae_mps"] = np.where(index >= 0, delta, doppler_bin).mean(axis=1) * wavelength
                out["matched_abs_hz_sum"] = np.where(index >= 0, delta, 0.).sum(axis=1)
                out["matched_count"] = hits
    if method != "delay_only":
        index = np.array([match(peaks, targets, 2, "doppler") for peaks, targets in zip(predictions, truth)])
        out["both_doppler"] = (index >= 0).all(axis=1)
        frequencies = np.take_along_axis(predictions[:, :, 1], index.clip(0), axis=1)
        error = np.abs(frequencies - truth[:, :, 1])
        out["doppler_range_rate_mae_mps"] = np.where(index >= 0, error, doppler_bin).mean(axis=1) * wavelength
    if method != "doppler_only":
        index = np.array([match(peaks, targets, 2, "delay") for peaks, targets in zip(predictions, truth)])
        out["both_delay"] = (index >= 0).all(axis=1)
    return out


def groups_weights(angles, phase):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    axes = []
    for group in (angles, phase):
        keys, inverse = np.unique(group, return_inverse=True)
        draw = rng.integers(len(keys), size=(BOOTSTRAP_DRAWS, len(keys)))
        counts = (draw[:, :, None] == np.arange(len(keys))).sum(axis=1)
        axes.append(counts[:, inverse])
    weights = axes[0] * axes[1]
    totals = weights.sum(axis=1)
    return weights[totals > 0] / totals[totals > 0, None]


def bounds(values, weights):
    samples = (weights * values).sum(axis=1)
    return [float(np.mean(values)), *np.quantile(samples, [.025, .975]).tolist()]


def summarize(frames, scores, wavelength):
    panels = {}
    labels = lambda key: np.array([row[key] for row in frames])
    panel_labels, angle, phase = labels("panel"), labels("angle_deg"), labels("phase_group")
    metrics = {key for outcome in scores.values() for key in outcome if not (
        key.startswith("joint_match_") or key in ("matched_abs_hz_sum", "matched_count")
    )}
    for panel in sorted(set(panel_labels)):
        in_panel = panel_labels == panel
        weights = groups_weights(angle[in_panel], phase[in_panel])
        outcomes = {}
        for method, values in scores.items():
            outcome = {key: bounds(values[key][in_panel], weights) for key in sorted(metrics.intersection(values))}
            if "matched_count" in values:
                matched_count = values["matched_count"][in_panel].sum()
                outcome["matched_only_mae_mps"] = (
                    float(values["matched_abs_hz_sum"][in_panel].sum() * wavelength / matched_count)
                    if matched_count else None
                )
            outcomes[method] = outcome
        paired = {
            "ordered_minus_shuffle": bounds((scores["ordered"]["both_joint"] - scores["slow_shuffle"]["both_joint"])[in_panel], weights),
            "ordered_minus_template": bounds((scores["ordered"]["both_joint"].astype(float) -
                                             scores["template"]["both_joint"])[in_panel], weights),
        }
        panels[panel] = {"n_frames": int(in_panel.sum()), "angles_deg": sorted(set(angle[in_panel].tolist())),
                         "phase_groups": sorted(set(phase[in_panel].tolist())), "bootstrap_draws": len(weights),
                         "methods": outcomes, "paired": paired}
    return panels


def csv_trials(path, frames, scores, truth):
    fields = ["panel", "angle_deg", "start", "phase_group", "method", "delay_1_ns", "delay_2_ns",
              "doppler_1_hz", "doppler_2_hz", "match_1", "match_2", "both_joint", "both_doppler", "both_delay"]
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for n, frame in enumerate(frames):
            for method in METHODS:
                outcome = scores[method]
                row = {key: frame[key] for key in fields[:4]}
                for indicator in fields[-3:]:
                    row[indicator] = int(outcome[indicator][n]) if indicator in outcome else ""
                for suffix, actual in enumerate(truth[n], 1):
                    row[f"delay_{suffix}_ns"], row[f"doppler_{suffix}_hz"] = actual
                    key = ("joint_match_first", "joint_match_second")[suffix - 1]
                    row[f"match_{suffix}"] = int(outcome[key][n]) if key in outcome else ""
                writer.writerow(row | {"method": method})


def evaluate(out, cache, axes):
    check_freeze(out, False)
    plan_path = out / "frame_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    raw_reference = json.loads((out / "acquisition.json").read_text(encoding="utf-8"))
    receipt = json.loads((out / "rf_acquisition.json").read_text(encoding="utf-8"))
    if (receipt["plan_sha256"] != digest(plan_path) or receipt["cache"]["sha256"] != digest(cache)
            or raw_reference["rf_axes"]["sha256"] != digest(axes)
            or plan["protocol_sha256"] != digest(out / "protocol.md")
            or plan["reference_windows_sha256"] != digest(out / "reference_windows.npz")):
        raise ValueError("The RF and reference inputs must match the frozen source receipts")
    frames = plan["frames"]
    with np.load(out / "reference_windows.npz", allow_pickle=False) as geometry:
        truth = derive_truth(geometry, frames)
    with np.load(axes, allow_pickle=False) as axis:
        frequency = axis["frequency_hz"]
        dt = float(np.median(np.diff(axis["time_s"].ravel())))
        df = float(np.median(np.diff(frequency)))
        wavelength = speed_of_light / float(frequency[len(frequency) // 2])
    predictions = predict(cache, frames, no_rf_template(frames, truth), dt, df)
    archive_meta = {k: [row[k] for row in frames] for k in ("angle_deg", "start", "panel", "phase_group")}
    np.savez_compressed(out / "predictions.npz", methods=METHODS, **archive_meta, delay_ns=predictions[..., 0],
                        doppler_hz=predictions[..., 1], relative_score=predictions[..., 2])
    scores = {method: per_trial(method, predictions[m], truth, wavelength, 1. / (100 * dt))
              for m, method in enumerate(METHODS)}
    scores["slow_shuffle"] = {key: np.mean([scores[method][key] for method in SHUFFLES], axis=0)
                              for key in scores[SHUFFLES[0]]}
    csv_trials(out / "trials.csv", frames, scores, truth)
    panels = summarize(frames, scores, wavelength)
    main = panels["main"]
    confirm = (main["methods"]["ordered"]["both_joint"][0] >= .35
               and main["paired"]["ordered_minus_shuffle"][0] >= .15
               and main["paired"]["ordered_minus_template"][0] >= .10
               and main["paired"]["ordered_minus_shuffle"][1] > 0
               and main["paired"]["ordered_minus_template"][1] > 0)
    write_json(out / "results.json", {"confirmed": confirm, "primary_tolerances": [DELAY_TOL_NS, DOPPLER_TOL_HZ],
                                    "panels": panels, "wavelength_m": wavelength})
    print(json.dumps({"confirmed": confirm, "main": main["methods"]["ordered"]["both_joint"], **main["paired"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("freeze", "score"), default="score")
    parser.add_argument("--out", default=DIRECTORY, type=Path)
    parser.add_argument("--cache", default=Path("output/rhino_cache/frames.npz"), type=Path)
    parser.add_argument("--axes", default=Path("output/rhino_cache/rf_axes.npz"), type=Path)
    args = parser.parse_args()
    if args.stage == "freeze":
        check_freeze(args.out, True)
    else:
        evaluate(args.out, args.cache, args.axes)


if __name__ == "__main__":
    main()
