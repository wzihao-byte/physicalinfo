"""Measure an empty-scene Doppler line before classifying folded target motion."""

import json
from functools import lru_cache

import numpy as np

from .active_counterprobe import (COST, DOPPLER, FREQ_HZ, LABEL, U, decide, evidence, evidence_for_template,
                                  measure, slot, template_for_bins)
from .operanet_observations import sha256_file
from .widar_fixed_term import RESULTS

OUT = RESULTS / "31"
SEEDS = tuple(range(31000, 31032))
METHODS = ("guess", "quiet_only", "narrow_once", "wide_once", "narrow_reverse",
           "wide_reverse", "calibrated", "shuffled", "stationary_sham", "oracle")
PAID = np.array([0, 0, 1, 1, 2, 2, 2, 2, 2, 2])
INTERIOR = (FREQ_HZ > 0) & (FREQ_HZ < FREQ_HZ[-1])
CAL_BAND = (FREQ_HZ >= 4) & (FREQ_HZ <= 44)
MAX_CLUTTER_HZ = DOPPLER * U
MIN_CLUTTER_HZ = .25 * MAX_CLUTTER_HZ
WIDE_KEEP = INTERIOR & ((FREQ_HZ < MIN_CLUTTER_HZ-8) | (FREQ_HZ > MAX_CLUTTER_HZ+8))


@lru_cache(maxsize=None)
def centered_template(center):
    return template_for_bins(U, INTERIOR & (abs(FREQ_HZ-center) > 8))


WIDE_TEMPLATES = {movement: template_for_bins(movement, WIDE_KEEP) for movement in (U, -U)}


def estimate_line(empty_wave):
    """No target is present in the independent background window."""
    frequencies = FREQ_HZ[CAL_BAND]
    return frequencies[empty_wave[:, 1, CAL_BAND].argmax(axis=-1)]


def with_line(quiet_scores, target_spectrum, line):
    decoded = np.empty(target_spectrum.shape[:2], dtype=np.int8)
    margin = np.empty(target_spectrum.shape[:2], dtype=float)
    for center in np.unique(line):
        group = line == center
        active_scores = evidence_for_template(target_spectrum[group], centered_template(center))
        decoded[group], margin[group] = decide(quiet_scores[group] + active_scores)
    return decoded, margin


def batch(seed):
    rng = np.random.default_rng(seed)
    n = 256
    speed = rng.uniform(.14, .60, n)
    snr = rng.uniform(-11, -5, n)
    amplitude = rng.uniform(1.5, 2.4, n)
    factor = rng.uniform(.25, 1., n)
    empty_target, empty_clutter, empty_noise = slot(rng, speed, snr, amplitude)
    empty_slot = (np.zeros_like(empty_target), empty_clutter, empty_noise)
    quiet = measure(slot(rng, speed, snr, amplitude), 0., factor)
    first = measure(slot(rng, speed, snr, amplitude), U, factor)
    reverse = measure(slot(rng, speed, snr, amplitude), -U, factor)
    quiet_scores = evidence(quiet, 0.)
    narrow = quiet_scores + evidence(first, U)
    wide = quiet_scores + evidence_for_template(first, WIDE_TEMPLATES[U])
    static_sham = estimate_line(measure(empty_slot, 0., factor))
    exact = factor * MAX_CLUTTER_HZ
    oracle = FREQ_HZ[np.argmin(abs(FREQ_HZ - exact[:, None]), axis=-1)]
    ordinary = {
        "guess": (np.ones((n, 2), dtype=np.int8), np.zeros((n, 2))),
        "quiet_only": decide(quiet_scores),
        "narrow_once": decide(narrow),
        "wide_once": decide(wide),
        "narrow_reverse": decide(narrow + evidence(reverse, -U)),
        "wide_reverse": decide(wide + evidence_for_template(reverse, WIDE_TEMPLATES[-U])),
    }
    out = {}
    for condition, calibration_factor in (("stable", factor), ("drift", 1.25-factor)):
        center = estimate_line(measure(empty_slot, U, calibration_factor))
        centers = {"calibrated": center, "shuffled": np.roll(center, n//2),
                   "stationary_sham": static_sham, "oracle": oracle}
        decoded = ordinary | {key: with_line(quiet_scores, first, line) for key, line in centers.items()}
        judgments = np.stack([decoded[key][0] for key in METHODS])
        margins = np.stack([decoded[key][1] for key in METHODS])
        reward = 2*(judgments == LABEL)-1 - COST * PAID[:, None, None]
        out[condition] = {"decisions": judgments, "margins": margins, "return": reward,
                          "true_clutter_hz": exact, "calibration_factor": calibration_factor,
                          **{f"{key}_hz": val for key, val in centers.items()}}
    scene = {"target_speed_mps": speed, "snr_db": snr, "clutter_amplitude": amplitude,
             "target_phase_clutter_factor": factor,
             "quiet_spectrum_max_mirror_diff": float(np.max(abs(quiet[:, 0]-quiet[:, 1])))}
    return out, scene


def interval(values, draws):
    return [float(values.mean()), *np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()]


def summarize(data, draws):
    hit = data["decisions"] == LABEL
    # Layout is batch, method, pair, direction. Keep the batch as the resampling unit.
    batches = {"accuracy": hit.mean(axis=(-1, -2)),
               "approach_recall": hit[..., 0].mean(axis=-1),
               "recede_recall": hit[..., 1].mean(axis=-1),
               "net_return": data["return"].mean(axis=(-1, -2))}
    metrics = {key: {name: interval(value[:, index], draws) for name, value in batches.items()}
               for index, key in enumerate(METHODS)}
    returns = dict(zip(METHODS, batches["net_return"].T))
    no_empty = ("narrow_once", "wide_once", "narrow_reverse", "wide_reverse")
    gains = {f"cal_minus_{key}": interval(returns["calibrated"] - returns[key], draws)
             for key in (*no_empty, "shuffled", "stationary_sham", "oracle")}
    controls = np.stack([returns[key] for key in no_empty])
    best_trials = controls[:, draws].mean(axis=-1).max(axis=0)
    paired = returns["calibrated"][draws].mean(axis=-1) - best_trials
    gains["cal_minus_best_no_empty"] = [
        float(returns["calibrated"].mean() - controls.mean(axis=1).max()),
        *np.quantile(paired, [.025, .975]).tolist()
    ]
    true = data["true_clutter_hz"]
    qa = {"narrow_coverage": interval((abs(true-MAX_CLUTTER_HZ) <= 8).mean(axis=1), draws),
          "wide_coverage": interval(((true >= MIN_CLUTTER_HZ-8) & (true <= MAX_CLUTTER_HZ+8)).mean(axis=1), draws)}
    for key in ("calibrated", "shuffled", "stationary_sham", "oracle"):
        error = abs(data[f"{key}_hz"]-true)
        qa[key] = {"absolute_line_error_hz": interval(error.mean(axis=1), draws),
                   "within_mask": interval((error <= 8).mean(axis=1), draws)}
    return {"metrics": metrics, "gains": gains, "line_qa": qa,
            "matched_frequency_gate_passed": min(gains[k][1] for k in ("cal_minus_shuffled", "cal_minus_narrow_reverse")) > 0,
            "worth_buying_gate_passed": gains["cal_minus_best_no_empty"][1] > 0}


def main():
    protocol = sha256_file(OUT / "protocol.md")
    if protocol != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol digest mismatch")
    values, qa = zip(*(batch(seed) for seed in SEEDS))
    draws = np.random.default_rng(31101).integers(len(SEEDS), size=(10000, len(SEEDS)))
    output, saved = {}, {}
    for condition in ("stable", "drift"):
        data = {key: np.stack([trial[condition][key] for trial in values]) for key in values[0][condition]}
        output[condition] = summarize(data, draws)
        saved.update({f"{condition}_{key}": val for key, val in data.items()})
    saved.update({key: np.asarray([scene[key] for scene in qa]) for key in qa[0]})
    # Isolate calibration drift: every non-calibration target decision must be identical.
    np.testing.assert_array_equal(saved["stable_decisions"][:, :6], saved["drift_decisions"][:, :6])
    index = METHODS.index("calibrated")
    change = saved["drift_return"][:, index] - saved["stable_return"][:, index]
    trials = OUT / "trials.npz"
    np.savez_compressed(trials, methods=np.array(METHODS), seeds=np.array(SEEDS), moving_cost_paid=PAID*COST, **saved)
    record = {"protocol_sha256": protocol, "trials_sha256": sha256_file(trials), "batches": len(SEEDS),
              "pairs_per_batch": 256, "max_mirror_quiet_spectrum_error": float(max(saved["quiet_spectrum_max_mirror_diff"])),
              "drift_minus_stable_calibrated_return": interval(change.mean(axis=(-1, -2)), draws), "panels": output}
    (OUT / "results.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, result in output.items():
        print(name, result["matched_frequency_gate_passed"], result["worth_buying_gate_passed"],
              result["metrics"]["calibrated"]["net_return"])


if __name__ == "__main__":
    main()
