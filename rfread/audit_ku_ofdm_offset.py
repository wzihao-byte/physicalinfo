"""Independently audit fixed time-origin recovery for the Leuven OFDM experiment."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from . import audit_ku_ofdm as prior


OUTPUT = prior.ROOT / "results" / "physical_cycles" / "52"
ORIGIN_SAMPLES = 321
ORIGIN_M = ORIGIN_SAMPLES * prior.C / prior.SAMPLE_RATE
OVERSAMPLED_ORIGIN = 4 * ORIGIN_SAMPLES
BLANK_ROLES = {3: "anchor", 6: "anchor", 9: "template", 12: "template", 15: "template", 18: "sham", 19: "sham"}
TARGET_RF_SPOT_CHECKS = (1, 8, 16)
R51_PLAN_HASH = "06ce84ccb8825d617fbca9dae052ca06f09cb7cbd3154042e5c2e667281622ce"
R51_AUDIT_HASH = "367fa8e506ad6a8c742342247e6759b1b4d7298ebba5528b81fe345702d98579"


def expected_plan(frames):
    planned = []
    for slot, frame in enumerate(frames):
        repeat = slot % 40 // 2 + 1
        position = slot // 40 + 1 if slot < 640 else None
        if position is None:
            role = BLANK_ROLES.get(repeat)
        else:
            role = "primary" if repeat == 10 else "repeat" if repeat == 16 and position in prior.REPEAT_PLACEMENTS else None
        if role:
            planned.append({"role": role, "tx": slot % 2, "position": position, "run_file": frame["file"],
                            "acquisition_index": slot, "frame_index": repeat})
    return planned


def check_plan(out, run, acquisition):
    plan_path = out / "frame_plan.json"
    plan = prior.read_json(plan_path)
    plan_hash = prior.digest(plan_path)
    prior.require(plan_hash == (out / "frame_plan.sha256").read_text(encoding="utf-8").strip(),
                  "Round 52 frame plan hash changed")
    for key, name in (("protocol", "protocol.md"), ("reference", "reference_preview.json"),
                      ("acquisition", "acquisition.json")):
        prior.require(plan[f"{key}_sha256"] == prior.digest(out / name), f"Plan no longer pins {name}")
    prior.require(plan["run_sha256"] == acquisition["files"]["run.json"]["sha256"], "Plan and source run disagree")

    old_path = prior.OUTPUT / "frame_plan.json"
    prior.require(prior.digest(old_path) == R51_PLAN_HASH and prior.digest(prior.OUTPUT / "audit.json") == R51_AUDIT_HASH,
                  "Round 51 selection or origin evidence changed")
    old = prior.read_json(old_path)["frames"]
    new = expected_plan(run["frames"])
    prior.require(plan["frames"] == new and len({row["run_file"] for row in new}) == len(new) == 56,
                  "New plan differs from original schedule and protocol")
    old_blank = {row["run_file"] for row in old if row["position"] is None}
    new_blank = {row["run_file"] for row in new if row["position"] is None}
    old_target = [row for row in old if row["position"] is not None]
    new_target = [row for row in new if row["position"] is not None]
    prior.require(len(old_blank) == len(new_blank) == 14 and old_blank.isdisjoint(new_blank)
                  and old_target == new_target and len(new_target) == 42
                  and not (prior.OUTPUT / "rf_target_receipt.json").exists(),
                  "New blank and untouched target stages differ from the registered split")
    return plan, plan_hash


def check_freeze(out, plan_hash):
    frozen_path = out / "freeze.json"
    freeze_hash = prior.digest(frozen_path)
    frozen = prior.read_json(frozen_path)
    prior.require(freeze_hash == (out / "freeze.sha256").read_text(encoding="utf-8").strip()
                  and frozen["frame_plan_sha256"] == plan_hash, "Round 52 freeze hash or selected plan changed")
    inputs = frozen["inputs"]
    locked = {Path(name): pin for name, pin in inputs.items()}
    required = {out / name for name in ("acquisition.json", "protocol.md", "reference_preview.json",
                                        "selection.md", "frame_plan.json", "frame_plan.sha256")}
    required.update(prior.ROOT / name for name in (*prior.SOURCE_FILES, "rfread/ku_ofdm_offset.py",
                                                   "rfread/ku_ofdm_offset_cache.py"))
    required.update(prior.OUTPUT / name for name in ("audit.json", "freeze.json", "frame_plan.json"))
    paths = {(prior.ROOT / name).resolve(): checksum for name, checksum in locked.items()}
    prior.require(required == paths.keys(), "Round 52 freeze does not cover the expected plan, sources and reference inputs")
    for path, checksum in paths.items():
        prior.require(path.is_relative_to(prior.ROOT) and prior.digest(path) == checksum, f"Changed locked input: {path.name}")
    return freeze_hash


def shifted_delay_power(response, centered_bins):
    """Evaluate the compensated power without changing the recorded CFR."""
    return prior.delay_transform(response, centered_bins + OVERSAMPLED_ORIGIN)


def shift_range(center, half_width):
    step = prior.PATH_DT_M
    return np.arange(int(np.ceil((center - half_width) / step)) - 1,
                     int(np.floor((center + half_width) / step)) + 2)


def known_pilot(acquisition):
    path = prior.ROOT / acquisition["files"]["pilot.npz"]["path"]
    with np.load(path, allow_pickle=False) as source:
        prepared = source["tx_frequency_reference"]
        in_time = source["tx_time_domain_symbol"][:, 1024:]
        mask = source["subcarrier_mask"]
        shifted = prior.SIGNED_BINS + 4096
        prior.require(tuple(source["tx_stream_ids"]) == prior.TX_IDS
                      and np.array_equal(np.flatnonzero(mask), shifted)
                      and prepared.shape == (2, 8192) and in_time.shape == (2, 8192)
                      and np.all(prepared[:, shifted] != 0), "Transmit pilot layout changed")
    phasor = np.fft.fftshift(np.fft.fft(in_time, axis=-1), axes=-1)
    error = float(np.linalg.norm(phasor - prepared) / np.linalg.norm(prepared))
    prior.require(error < 5e-6, "FFT bins and known pilot disagree")
    return prepared[:, shifted], error


def fit_anchor(responses):
    bins = shift_range(0., 64.)
    profile = sum(shifted_delay_power(h, bins).mean(axis=0) for h in responses)
    locations, peaks = prior.parabola_peak(profile, bins)
    prior.require(peaks.all() and np.all(abs(locations) <= 64.), "No interior corrected blank anchor")
    return locations


def align_response(response, anchor):
    bins = shift_range(anchor, 1.50)
    peaks, local = prior.parabola_peak(shifted_delay_power(response, bins), bins)
    shift = peaks - anchor
    total = np.square(abs(response)) @ prior.HANN
    # The summed travel coordinate is the location in the uncompensated CFR.
    aligned = response * np.exp(2j * np.pi / prior.C * (peaks[:, None] + ORIGIN_M) * prior.TONES_HZ)
    tap = aligned @ prior.HANN
    fraction = np.divide(abs(tap)**2, total, out=np.zeros_like(total), where=total > 0.)
    valid = local & (abs(shift) <= 1.50) & (total > 0.) & (fraction >= .10)
    normalized_mean = ((aligned[valid] / tap[valid, None]).mean(axis=0) if valid.any()
                       else np.full(response.shape[-1], np.nan + 1j * np.nan))
    return normalized_mean, float(valid.mean()), prior.finite_median(shift[valid]), prior.finite_median(fraction[valid])


def read_cfr(row, run, pilot):
    frame = run["frames"][row["acquisition_index"]]
    response, _ = prior.raw_spectrum(row, frame, pilot)
    return response


def power_kernel(rows):
    kernel = np.exp(2j * np.pi / prior.C * prior.GRID[:, None] * prior.TONES_HZ)
    return np.square(abs((rows @ kernel.T) / len(prior.TONES_HZ)))


def audit_blank_iq(out, selected, run, acquisition, reference):
    pilot, pilot_error = known_pilot(acquisition)
    recorded = prior.read_json(out / "calibration.json")
    independent = []
    for tx, summary in enumerate(recorded["by_tx"]):
        blank = [row for row in selected if row["tx"] == tx]
        grouped = [read_cfr(row, run, pilot) for row in blank]
        anchor_frames = [response for row, response in zip(blank, grouped) if row["role"] == "anchor"]
        centered = np.array([fit_anchor([response[rx] for response in anchor_frames])[0] for rx in range(4)])
        assert_allclose(centered, summary["anchors_m"], atol=2e-6, rtol=0.)
        assert_allclose(centered + ORIGIN_M, summary["apparent_anchors_m"], atol=2e-6, rtol=0.)
        optical = np.array(acquisition["geometry"]["direct_path_m_by_tx_rx"][tx])
        assert_allclose(centered - optical, summary["centered_minus_optical_direct_m"], atol=2e-6, rtol=0.)
        aligned = []
        for row, response, report in zip(blank, grouped, summary["frames"]):
            normalized = [align_response(h, anchor) for h, anchor in zip(response, centered)]
            means, shares, shifts, gains = zip(*normalized)
            prior.compare(list(shares), report["valid_fraction"], "Corrected blank symbol counts")
            for shift, original in zip(shifts, report["median_shift_m"]):
                prior.require((shift is None and original is None) or
                              (shift is not None and original is not None and abs(shift - original) <= 2e-6),
                              "Corrected blank median temporal offset changed")
            aligned.append(np.asarray(means))
            independent.append({"tx": tx, "frame_index": row["frame_index"], "role": row["role"],
                                "median_matched_tap_fraction": list(gains)})
        model = np.mean([value for row, value in zip(blank, aligned) if row["role"] == "template"], axis=0)
        assert_allclose(model, reference["template"][tx], atol=1e-6, rtol=1e-5, equal_nan=True)
        validity = reference["valid_links"][tx]
        for sham_index, residual in enumerate(value - model for row, value in zip(blank, aligned) if row["role"] == "sham"):
            rederived = power_kernel(residual[validity])
            assert_allclose(rederived, reference["shams"][tx, sham_index, validity], atol=3e-9, rtol=5e-5)
    return {"checked_frames": len(selected), "known_tx_fft_residual": pilot_error,
            "independent_blank_frames": independent}


def direction_prior(excess):
    plan = prior.candidate_groups(excess, prior.RESOLUTION_M)[0]
    greater = sum(row["delta_m"] > 0. for row in plan)
    return {"positive_hits": greater, "negative_hits": len(plan) - greater,
            "best_constant_hits": max(greater, len(plan) - greater), "comparisons": len(plan)}


def audit_target_iq(out, target, run, acquisition, blank, delay):
    pilot, _ = known_pilot(acquisition)
    frame_clock = {row["acquisition_index"]: row for row in prior.read_json(out / "target_clock.json")}
    checks = []
    for row in target:
        tx, site = row["tx"], row["position"]
        if row["role"] != "primary" or site not in TARGET_RF_SPOT_CHECKS:
            continue
        response = read_cfr(row, run, pilot)
        normalized = [align_response(h, anchor) for h, anchor in zip(response, blank["anchors"][tx])]
        means, shares, _, _ = zip(*normalized)
        prior.compare(list(shares), frame_clock[row["acquisition_index"]]["valid_fraction"],
                      "Independently decoded target symbol counts")
        usable = (np.asarray(shares) >= .90) & blank["valid_links"][tx]
        cfr = np.asarray(means)[usable]
        components = (cfr - blank["template"][tx, usable], cfr)
        checked = {"tx": tx, "position": site, "frame_index": row["frame_index"], "usable_receivers": int(usable.sum())}
        for i, part in enumerate(components):
            label = prior.METHODS[i]
            measured = power_kernel(part)
            recorded = delay["primary"][i, site - 1, tx, usable]
            assert_allclose(measured, recorded, atol=3e-9, rtol=5e-5)
            checked[label + "_max_absolute_power_difference"] = float(np.max(abs(measured - recorded), initial=0.))
        checks.append(checked)
    prior.require(len(checks) == 2 * len(TARGET_RF_SPOT_CHECKS), "Missing fixed target IQ spot checks")
    return checks


def audit(out, *, blank_only=False):
    reference, excess, run, index = prior.audit_reference(out)
    acquisition = prior.read_json(out / "acquisition.json")
    plan, plan_hash = check_plan(out, run, acquisition)
    freeze_hash = check_freeze(out, plan_hash)
    empty = prior.verify_receipt(out, acquisition, plan, plan_hash, index, "empty")
    empty_proof = prior.read_json(out / "rf_empty_receipt.json")
    prior.require(empty_proof["round"] == 52 and empty_proof["freeze_sha256"] == freeze_hash,
                  "Blank acquisition receipt is not from the current freeze")
    passed, same_side, model = prior.check_calibration(out, empty)
    calibration = prior.read_json(out / "calibration.json")
    prior.require(calibration["plan_sha256"] == plan_hash and calibration["freeze_sha256"] == freeze_hash
                  and calibration["origin_samples"] == ORIGIN_SAMPLES
                  and abs(calibration["origin_m"] - ORIGIN_M) <= prior.TOLERANCE,
                  "Calibration did not use the prescribed time origin or run locks")
    result = {"audit_passed": True, "frame_plan_sha256": plan_hash, "freeze_sha256": freeze_hash,
              "origin_samples": ORIGIN_SAMPLES, "origin_m": ORIGIN_M, "reference": reference,
              "empty_frames_verified": len(empty), "same_side_links_passed": same_side,
              "blank_gate_passed": passed, "constant_direction_diagnostic": direction_prior(excess),
              "blank_iq": audit_blank_iq(out, empty, run, acquisition, model)}
    if passed and not blank_only:
        target = prior.verify_receipt(out, acquisition, plan, plan_hash, index, "target")
        target_proof = prior.read_json(out / "rf_target_receipt.json")
        prior.require(target_proof["round"] == 52 and target_proof["freeze_sha256"] == freeze_hash
                      and target_proof["calibration_sha256"] == prior.digest(out / "calibration.json")
                      and target_proof["blank_model_sha256"] == calibration["blank_model_sha256"]
                      and target_proof["empty_receipt_sha256"] == calibration["empty_receipt_sha256"],
                      "Target receipt does not pin the accepted blank stage")
        powers = prior.verify_delay_archive(out, excess, model, target)
        result["target_frames_verified"] = len(target)
        result["recomputed"] = prior.verify_scores(out, excess, powers)
        result["target_iq_spot_checks"] = audit_target_iq(out, target, run, acquisition, model, powers)
    if not passed:
        prior.require(not (out / "rf_target_receipt.json").exists(), "Target frames were acquired after a failed gate")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--stage", choices=("blank", "all"), default="all")
    args = parser.parse_args()
    out = args.out.resolve()
    result = audit(out, blank_only=args.stage == "blank")
    if args.stage == "blank":
        keys = ("blank_gate_passed", "same_side_links_passed", "empty_frames_verified", "origin_m")
        print(json.dumps({key: result[key] for key in keys}, allow_nan=False))
        return
    path = out / "audit.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{path} {prior.digest(path)}")


if __name__ == "__main__":
    main()
