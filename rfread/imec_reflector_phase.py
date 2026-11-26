"""Verify a same-bin relative array phase readout on the frozen imec flights."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .imec_reflector_reference import OUT, digest

NFFT = 512
C = 299_792_458.
SLOPE = 50e12
FS = 6.24e6
HALF_GATE_M = .34
WRONG_M = .75
BOOT_DRAWS = 10_000
BOOT_SEED = 45031
MASK_DRAWS = 256
MASK_SEED = 45017
SIDES = (1, -1)


def verify_lock():
    for name, extension in (("protocol", "md"), ("frame_plan", "json"), ("freeze", "json")):
        expected = (OUT / f"{name}.sha256").read_text(encoding="ascii").strip()
        if digest(OUT / f"{name}.{extension}") != expected:
            raise ValueError(f"Changed locked {name}.")
    info = json.loads((OUT / "freeze.json").read_text(encoding="utf-8"))
    for name, expected in info["workspace"].items():
        if digest(OUT.parents[2] / name) != expected:
            raise ValueError(f"Changed locked source {name}.")
    return tuple(json.loads((OUT / name).read_text(encoding="utf-8"))
                 for name in ("frame_plan.json", "rf_acquisition.json"))


def range_frequency_axis():
    return C * np.fft.fftfreq(NFFT, d=1 / FS) / (2 * SLOPE)


def pulse_arrays(frame):
    """Produce per-range power and same-TX adjacent-RX normalized coherence."""
    if frame.shape != (128, 2, 4, 256, 2) or frame.dtype != np.int16:
        raise ValueError("Unexpected physical lane arrangement.")
    norm = np.hanning(256)
    norm /= norm.sum()
    iq = frame[..., 0] + 1j * frame[..., 1]
    spectrum = np.fft.fft(iq * norm, n=NFFT, axis=-1)
    energy = np.mean(abs(spectrum) ** 2, axis=0)
    pulse_pair = np.mean(spectrum[:, :, 1:] * spectrum[:, :, :-1].conj(), axis=0)
    denom = np.sqrt(energy[:, 1:] * energy[:, :-1])
    coherence = np.divide(pulse_pair, denom, out=np.zeros_like(pulse_pair), where=denom > 0.)
    return energy.mean(axis=(0, 1)), coherence


def load_spectra(cache_record, plan):
    path = cache_record["path"]
    if digest(path) != cache_record["sha256"]:
        raise ValueError("Raw ADC payload does not match its acquisition manifest.")
    with np.load(path, allow_pickle=False) as data:
        frames = data["frame_index"].astype(np.int64)
        raw = data["adc"]
    if len(frames) != len(raw) or frames.tolist() != plan:
        raise ValueError("Available ADC frame indexes differ from the predicted independent sample.")
    return {int(index): pulse_arrays(array) for index, array in zip(frames, raw)}


def best(power, mask):
    choices = np.flatnonzero(mask)
    if not len(choices):
        raise ValueError("Physically specified range window has no FFT samples.")
    return int(choices[np.argmax(power[choices])])


def direction_cosine(products):
    joined = products.sum(axis=(-1, -2))
    return np.angle(joined) / np.pi


def pair_measurements(spectra, pairs, side):
    p_axis = side * range_frequency_axis()
    blind = (p_axis >= 1.) & (p_axis <= 5.)
    products = []
    rows = []
    for info in pairs:
        first, second = (spectra[info[f"{end}_frame_index"]] for end in ("first", "second"))
        p_joint = np.sqrt(first[0] * second[0])
        center = info["shared_center_range_m"]
        true = abs(p_axis - center) <= HALF_GATE_M
        false = ((abs(p_axis - center + WRONG_M) <= HALF_GATE_M) |
                 (abs(p_axis - center - WRONG_M) <= HALF_GATE_M))
        target, wrong, free = (best(p_joint, gate) for gate in (true, false, blind))
        margin = 10 * np.log10(max(p_joint[target], 1e-20) / max(p_joint[wrong], 1e-20))
        true_chain = second[1][:, :, target] * first[1][:, :, target].conj()
        wrong_chain = second[1][:, :, wrong] * first[1][:, :, wrong].conj()
        total_absolute = float(abs(true_chain).sum())
        coherence = float(abs(true_chain.sum()) / total_absolute) if total_absolute > 0 else 0.
        products.append(true_chain)
        bins = {
            "common_peak_m": float(p_axis[target]), "wrong_peak_m": float(p_axis[wrong]),
            "blind_common_peak_m": float(p_axis[free]), "blind_target_window_hit": bool(true[free]),
            "correct_vs_wrong_db": float(margin), "target_gate_passed": bool(margin >= 3.),
            "coherent_link_agreement": coherence,
            "all_link_products_zero": total_absolute == 0.,
            "unoriented_delta_cosine": float(direction_cosine(true_chain)),
            "wrong_range_unoriented_cosine": float(direction_cosine(wrong_chain)),
            "tx0_unoriented_delta_cosine": float(direction_cosine(true_chain[:1])),
            "tx1_unoriented_delta_cosine": float(direction_cosine(true_chain[1:])),
        }
        rows.append({**info, **bins})
    return rows, np.stack(products)


def summary_ranges(rows):
    margin = np.array([row["correct_vs_wrong_db"] for row in rows])
    return {"pairs": len(rows), "target_gate_passes": sum(row["target_gate_passed"] for row in rows),
            "target_gate_fraction": sum(row["target_gate_passed"] for row in rows) / len(rows),
            "median_target_over_wrong_db": float(np.median(margin)),
            "target_over_wrong_p05_p95_db": np.quantile(margin, [.05, .95]).tolist(),
            "blind_target_window_matches": sum(row["blind_target_window_hit"] for row in rows),
            "target_gate_passed": float((margin >= 3).mean()) >= .65}


def alignment(pred, truth):
    signs = np.sign(pred) * np.sign(truth)
    score = (signs > 0) + .5 * (signs == 0)
    negative, positive = truth < 0, truth > 0
    ordered = {"positive_pairs": int(positive.sum()), "negative_pairs": int(negative.sum()),
               "pooled": float(score.mean())}
    if positive.any() and negative.any():
        ordered["positive"] = float(score[positive].mean())
        ordered["negative"] = float(score[negative].mean())
        ordered["balanced"] = (ordered["positive"] + ordered["negative"]) / 2
    else:
        ordered.update(positive=None, negative=None, balanced=None)
    return ordered


def bootstrap_mean(numbers):
    rng = np.random.default_rng(BOOT_SEED)
    values = rng.choice(numbers, size=(BOOT_DRAWS, len(numbers)), replace=True).mean(axis=1)
    return {"mean": float(np.mean(numbers)), "ci95": np.quantile(values, [.025, .975]).tolist()}


def calibration(rows):
    ref = np.array([row["reference_delta_lateral_cosine"] for row in rows])
    pred = np.array([row["unoriented_delta_cosine"] for row in rows])
    mae = {sign: float(abs(sign * pred - ref).mean()) for sign in SIDES}
    sign = min(SIDES, key=lambda item: (mae[item], -item))
    directions = alignment(sign * pred, ref)
    return {"readout_sign": sign, "opposite_sign_mae": mae[-sign],
            "calibration_mae": mae[sign], "calibration_directions": directions,
            "angle_calibration_passed": (mae[sign] <= .20 and directions["balanced"] is not None
                                         and directions["balanced"] >= .75)}


def masked_estimates(products, sign):
    rng = np.random.default_rng(MASK_SEED)
    rx_phases = rng.uniform(-np.pi, np.pi, size=(MASK_DRAWS, len(products), 2, 4))
    endpoint = rx_phases[:, :, 1] - rx_phases[:, :, 0]
    relative = np.diff(endpoint, axis=-1)
    return sign * direction_cosine(products[None, :, :, :] * np.exp(1j * relative[:, :, None, :]))


def shuffled_within_range(prediction, rows):
    order = np.argsort([row["shared_center_range_m"] for row in rows], kind="stable")
    swapped = prediction.copy()
    for group in np.array_split(order, 4):
        swapped[group] = prediction[np.roll(group, 1)]
    return swapped


def score_flight(rows, products, sign):
    ref = np.array([row["reference_delta_lateral_cosine"] for row in rows])
    pred = sign * direction_cosine(products)
    magnitude_preserving = masked_estimates(products, sign)
    swapped = shuffled_within_range(pred, rows)
    main_error = abs(pred - ref)
    controls = {
        "zero_phase": abs(ref), "phase_masked": abs(magnitude_preserving - ref[None, :]).mean(axis=0),
        "mirror": abs(-pred - ref), "shuffled_in_range": abs(swapped - ref),
    }
    estimates = {
        "wrong_range": sign * np.array([row["wrong_range_unoriented_cosine"] for row in rows]),
        "tx0": sign * np.array([row["tx0_unoriented_delta_cosine"] for row in rows]),
        "tx1": sign * np.array([row["tx1_unoriented_delta_cosine"] for row in rows]),
    }
    average_mask = magnitude_preserving.mean(axis=0)
    filled = []
    for index, row in enumerate(rows):
        filled.append({**row, "estimated_delta_cosine": float(pred[index]),
                       "shuffled_estimated_delta_cosine": float(swapped[index]),
                       "masked_mean_delta_cosine": float(average_mask[index]),
                       "abs_error": float(main_error[index]), "masked_mean_abs_error": float(controls["phase_masked"][index])})
    stats = {
        "pairs": len(rows), "direction": alignment(pred, ref), "mae": bootstrap_mean(main_error),
        "unfitted_scale": float(pred @ ref / (ref @ ref)),
        "min_max_reference_delta_cosine": [float(min(ref)), float(max(ref))],
        "median_coherent_link_agreement": float(np.median([row["coherent_link_agreement"] for row in rows])),
        "all_link_products_zero_pairs": sum(row["all_link_products_zero"] for row in rows),
        "controls": {label: {"mae": bootstrap_mean(error), "gain_over_control": bootstrap_mean(error - main_error)}
                     for label, error in controls.items()},
        "diagnostics": {label: {"mae": bootstrap_mean(abs(values - ref)), "direction": alignment(values, ref)}
                        for label, values in estimates.items()},
    }
    mask_sign = np.sign(magnitude_preserving) * np.sign(ref)[None, :]
    stats["controls"]["phase_masked"]["mean_pooled_direction"] = float(np.mean((mask_sign > 0) + .5 * (mask_sign == 0)))
    stats["controls"]["shuffled_in_range"]["direction"] = alignment(swapped, ref)
    return stats, filled


def analyze(plan, cache):
    sides = {}
    table = {}
    for label in ("jan", "feb"):
        source = load_spectra(cache["sources"][label]["cache"], plan["selected_frames"][label])
        table[label] = {}
        sides[label] = {}
        for side in SIDES:
            table[label][side] = pair_measurements(source, plan["pairs"][label], side)
            sides[label][str(side)] = summary_ranges(table[label][side][0])
    side = max(SIDES, key=lambda value: (
        sides["jan"][str(value)]["target_gate_passes"],
        sides["jan"][str(value)]["median_target_over_wrong_db"], value))
    cal = calibration(table["jan"][side][0])
    signs = cal["readout_sign"]
    score, rows_out = {}, {}
    for label in ("jan", "feb"):
        score[label], rows_out[label] = score_flight(*table[label][side], signs)
    selected = score["feb"]
    direction = selected["direction"]
    range_passed = all(sides[key][str(side)]["target_gate_passed"] for key in ("jan", "feb"))
    target_passed = range_passed and cal["angle_calibration_passed"] and all((
        selected["pairs"] >= 16, direction["positive_pairs"] >= 6, direction["negative_pairs"] >= 6,
        direction["balanced"] is not None and direction["balanced"] >= .85,
        selected["mae"]["mean"] <= .15, .70 <= selected["unfitted_scale"] <= 1.30,
        all(selected["controls"][case]["gain_over_control"]["ci95"][0] > 0.
            for case in ("zero_phase", "phase_masked", "shuffled_in_range")),
    ))
    summary = {"locked_reference_fingerprint": cache.get("selection_sha256"),
               "if_side_selected_only_on_january": side,
               "both_if_sides_range_check": sides,
               "calibration": cal, "flights": score,
               "range_attribution_passed": bool(range_passed),
               "held_relative_phase_passed": bool(target_passed),
               "sampled_bandwidth_hz": SLOPE * 256. / FS,
               "native_range_resolution_m": C / (2. * SLOPE * 256. / FS),
               "fft_range_step_m": C * FS / (2. * SLOPE * NFFT)}
    return summary, rows_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    plan, rf = verify_lock()
    result, rows = analyze(plan, rf)
    args.output.mkdir(parents=True, exist_ok=True)
    both = [{"flight": flight, **row} for flight, items in rows.items() for row in items]
    with (args.output / "pairs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(both[0]))
        writer.writeheader()
        writer.writerows(both)
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in (
        "if_side_selected_only_on_january", "range_attribution_passed", "held_relative_phase_passed", "calibration")},
        indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
