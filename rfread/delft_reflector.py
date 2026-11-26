"""Score laser-referenced static FMCW range after a reflector insertion."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "42"
C = 299_792_458.0
NFFT = 256
N_BLOCKS = 8
FRAMES_PER_BLOCK = 10
EARLY_FRAMES = 20
SEARCH_M = (.90, 8.50)
TARGET_HALF_M = .25
WRONG_OFFSETS_M = (-1.80, -.90, .90, 1.80)
BOOTSTRAP_SEED = 42013
BOOTSTRAP_DRAWS = 10_000


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for data in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(data)
    return hasher.hexdigest()


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_frozen(out):
    for name, extension in (("protocol", "md"), ("freeze", "json")):
        expected = (out / f"{name}.sha256").read_text(encoding="ascii").strip()
        if digest(out / f"{name}.{extension}") != expected:
            raise ValueError(f"Changed frozen {name}.")
    freeze = json.loads((out / "freeze.json").read_text(encoding="utf-8"))
    repo = out.parents[2]
    for name, expected in freeze["workspace"].items():
        if digest(repo / name) != expected:
            raise ValueError(f"Changed frozen input {name}.")
    for name, expected in freeze["source_files"].items():
        if digest(name) != expected:
            raise ValueError(f"Changed source file {name}.")


def processing_range(samples, sample_frequency_ksps, slope_mhz_us):
    fs = sample_frequency_ksps * 1_000
    slope = slope_mhz_us * 1e12
    if samples < 2 or fs <= 0 or slope <= 0:
        raise ValueError("Expected a sampled, positive FMCW ramp.")
    periodic_range = C * fs / (2 * slope)
    return periodic_range * np.arange(NFFT) / NFFT, periodic_range / samples, periodic_range


def profiles(iq):
    """Compute within-frame slow-time zero-bin and all slow-time powers."""
    samples, _, _, n_frames = iq.shape
    taper = np.hanning(samples)
    window = (taper / taper.sum())[:, None, None]
    static, total = np.empty((n_frames, NFFT)), np.empty((n_frames, NFFT))
    for frame in range(n_frames):
        value = iq[:, :, :, frame]
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite ADC in local frame {frame}.")
        # Zero-Doppler DFT is the slow-time mean of a single TX/RX's I+jQ.
        zero = np.fft.fft((window * value.mean(axis=1, keepdims=True))[:, 0, :], n=NFFT, axis=0)
        full = np.fft.fft(window * value, n=NFFT, axis=0)
        static[frame] = np.mean(abs(zero) ** 2, axis=1)
        total[frame] = np.mean(abs(full) ** 2, axis=(1, 2))
    return static, total


def recorded_profiles(reader, entry):
    header = entry["header"]
    configuration = header["configuration"]
    frame_count = header["framing"]["complete_frame_count"]
    n_late = N_BLOCKS * FRAMES_PER_BLOCK
    if frame_count < EARLY_FRAMES + n_late:
        raise ValueError("Insufficient complete frames for nonoverlapping early/late panels.")

    def read(start, count):
        adc, data_headers = reader(entry["path"], start_frame=start, max_frames=count,
                                   cast="float32", return_complex=True, verbose=0)
        if (adc.shape != (80, 120, 12, count) or adc.dtype.kind != "c"
                or data_headers["body"].n_samples_per_chirp != configuration["n_samples_per_chirp"]):
            raise ValueError("The official ADC shape/configuration disagrees with the header audit.")
        return profiles(adc)

    early = read(0, EARLY_FRAMES)
    late_start = frame_count - n_late
    late = read(late_start, n_late)
    return {"late_static": late[0], "late_total": late[1], "early_static": early[0],
            "early_total": early[1], "late_start": late_start, "complete_frames": frame_count}


def block_profiles(values):
    return np.median(values.reshape(N_BLOCKS, FRAMES_PER_BLOCK, NFFT), axis=1)


def power_db(a, b):
    return 10 * (np.log10(np.maximum(a, 1e-20)) - np.log10(np.maximum(b, 1e-20)))


def peak(values, ranges, select):
    candidates = np.flatnonzero(select)
    winner = candidates[np.argmax(values[candidates])]
    if values[winner] <= 0:
        return None
    return float(ranges[winner])


def compare_gates(on, off):
    # Each row is a paired estimate. Compare the largest measured wrong-range
    # contrast per draw, rather than choosing a favorable wrong gate.
    ratios = power_db(on, off)
    return np.column_stack([ratios[:, 0], ratios[:, 0] - ratios[:, 1:].max(axis=1)])


def statistics(on, off, windows):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = rng.integers(N_BLOCKS, size=(BOOTSTRAP_DRAWS, N_BLOCKS))
    on, off = on @ windows.T, off @ windows.T
    estimate = compare_gates(on.mean(axis=0, keepdims=True), off.mean(axis=0, keepdims=True))[0]
    draws = compare_gates(on[samples].mean(axis=1), off[samples].mean(axis=1))
    limits = np.quantile(draws, [.025, .975], axis=0).T
    return [{"estimate_db": float(value), "ci95_db": interval.tolist()}
            for value, interval in zip(estimate, limits)]


def fraction_summary(static, total, mask):
    fraction = static[:, mask].sum(axis=1) / np.maximum(total[:, mask].sum(axis=1), 1e-20)
    return {"median": float(np.median(fraction)), "quantiles_10_90": np.quantile(fraction, [.1, .9]).tolist()}


def analyze(on_record, off_record, ranges, truth):
    search = (ranges >= SEARCH_M[0]) & (ranges <= SEARCH_M[1])
    centers = truth + np.array([0, *WRONG_OFFSETS_M])
    windows = abs(ranges[None, :] - centers[:, None]) <= TARGET_HALF_M
    if not windows.any(axis=1).all() or np.any(windows.sum(axis=0) > 1) or not search[windows.any(axis=0)].all():
        raise ValueError("Frozen windows overlap or exceed the search support.")
    on, off = (block_profiles(run["late_static"]) for run in (on_record, off_record))
    stat_correct, stat_wrong = statistics(on, off, windows)
    true_mask = windows[0]
    raw_on, raw_off = on.mean(axis=0), off.mean(axis=0)
    native_delta = raw_on - raw_off
    in_gate = lambda found: found is not None and abs(found - truth) <= TARGET_HALF_M
    signed_peak = peak(native_delta, ranges, search)
    raw_on_peak, raw_off_peak = (peak(values, ranges, search) for values in (raw_on, raw_off))
    block_peaks = [peak(u - v, ranges, search) for u, v in zip(on, off)]
    empty_null_delta = off[1::2] - off[::2]
    empty_null = np.vstack([empty_null_delta, -empty_null_delta])
    null_peaks = [peak(values, ranges, search) for values in empty_null]
    empty_null_db = power_db(off[1::2] @ true_mask, off[::2] @ true_mask)
    on_null_db = power_db(on[1::2] @ true_mask, on[::2] @ true_mask)
    truth_db = stat_correct["estimate_db"]
    # Adjacent blocks are same-condition diagnostics and are not replicates
    # of the insertion. Use the most unfavorable empty contrast both ways.
    empty_null_max = float(np.max(abs(empty_null_db)))
    stationary = {}
    for name, run in (("reflector", on_record), ("empty", off_record)):
        stationary[name] = {
            stage: {
                target: fraction_summary(run[f"{stage}_static"], run[f"{stage}_total"], mask)
                for target, mask in (("search", search), ("laser_window", true_mask))
            } for stage in ("early", "late")
        }
    attribution = all((
        truth_db >= 6.,
        stat_correct["ci95_db"][0] > 3.,
        stat_wrong["estimate_db"] >= 3.,
        stat_wrong["ci95_db"][0] > 0.,
        truth_db - empty_null_max >= 3.,
        stationary["reflector"]["late"]["laser_window"]["median"] >= .50,
    ))
    block_hits, null_hits = (sum(map(in_gate, choices)) for choices in (block_peaks, null_peaks))
    blind = attribution and in_gate(signed_peak) and block_hits >= 6 and null_hits <= 2

    mirrored = (-np.arange(NFFT)) % NFFT
    formal = {
        "laser_range_m": truth,
        "coverage": {
            name: {"complete_frames": run["complete_frames"], "late_start": run["late_start"],
                   "late_end_inclusive": run["complete_frames"] - 1}
            for name, run in (("reflector", on_record), ("empty", off_record))
        },
        "correct_gate_gain": stat_correct,
        "advantage_over_best_wrong_gate": stat_wrong,
        "correct_and_wrong_gate_centers_m": centers.tolist(),
        "gain_at_each_gate_db": power_db(raw_on @ windows.T, raw_off @ windows.T).tolist(),
        "empty_null_later_minus_earlier_gate_db": empty_null_db.tolist(),
        "reflector_null_later_minus_earlier_gate_db": on_null_db.tolist(),
        "empty_null_abs_max_db": empty_null_max,
        "min_margin_vs_empty_null_db": truth_db - empty_null_max,
        "static_power_fraction": stationary,
        "blind_excess_peak_m": signed_peak,
        "blind_excess_peak_error_m": abs(signed_peak - truth) if signed_peak is not None else None,
        "raw_reflector_peak_m": raw_on_peak,
        "raw_empty_peak_m": raw_off_peak,
        "blind_excess_block_peaks_m": block_peaks,
        "blind_excess_block_gate_hits": block_hits,
        "empty_null_bidirectional_peaks_m": null_peaks,
        "empty_null_gate_hits": null_hits,
        "opposite_if_branch_peak_m": peak(native_delta[mirrored], ranges, search),
        "folded_two_branch_peak_m": peak(native_delta + native_delta[mirrored], ranges, search),
        "reference_guided_attribution_passed": attribution,
        "blind_localization_after_background_passed": blind,
    }
    return formal, (raw_on, raw_off, native_delta, search, windows), (on, off)


def archive(out, formal, ranges, spectrum, blocks):
    out.mkdir(parents=True, exist_ok=True)
    on, off, delta, search, windows = spectrum
    with (out / "range_profiles.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["range_m", "in_blind_search", "laser_gate", "reflector_static_power",
                         "empty_static_power", "static_power_excess"])
        writer.writerows(zip(ranges, search.astype(int), windows[0].astype(int), on, off, delta))
    on, off = blocks
    with (out / "blocks.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["block", "reflector_first_frame", "empty_first_frame", "blind_peak_m",
                         "laser_gate_gain_db", "laser_vs_best_wrong_gain_db",
                         *(f"gain_db_at_gate_{center:.2f}m" for center in formal["correct_and_wrong_gate_centers_m"])])
        on_gates, off_gates = on @ windows.T, off @ windows.T
        comparisons = compare_gates(on_gates, off_gates)
        window_dbs = power_db(on_gates, off_gates)
        for block in range(N_BLOCKS):
            first_frames = [formal["coverage"][name]["late_start"] + block * FRAMES_PER_BLOCK
                            for name in ("reflector", "empty")]
            writer.writerow([block, *first_frames, formal["blind_excess_block_peaks_m"][block],
                             *comparisons[block], *window_dbs[block]])
    write_json(out / "results.json", formal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    options = parser.parse_args()
    validate_frozen(OUT)
    source = json.loads((OUT / "acquisition.json").read_text(encoding="utf-8"))
    members = source["members"]
    on, off = (members[key] for key in ("reflector", "empty"))
    config = on["header"]["configuration"]
    if config != off["header"]["configuration"]:
        raise ValueError("The acquisitions differ in recording configuration.")
    sys.path.insert(0, source["official_parser"]["path"])
    from python_parser import parse_dopplium_raw

    ranges, resolution, period = processing_range(
        config["n_samples_per_chirp"], config["sample_rate_ksps"], config["slope_mhz_per_us"])
    on_data, off_data = (recorded_profiles(parse_dopplium_raw, entry) for entry in (on, off))
    formal, spectrum, blocks = analyze(on_data, off_data, ranges, float(source["geometry"]["laser_range_m"]))
    formal["processing"] = {
        "range_fft_n": NFFT, "sampled_range_resolution_m": resolution,
        "grid_spacing_m": period / NFFT, "periodic_range_m": period, "search_m": list(SEARCH_M),
        "gate_half_width_m": TARGET_HALF_M, "n_blocks": N_BLOCKS, "frames_per_block": FRAMES_PER_BLOCK,
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": BOOTSTRAP_DRAWS,
    }
    archive(options.output, formal, ranges, spectrum, blocks)
    print(json.dumps(formal, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
