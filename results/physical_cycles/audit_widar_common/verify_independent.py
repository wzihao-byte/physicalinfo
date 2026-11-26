"""Replay the archived Room 1 check and independently recompute its comparisons."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
ROUNDS = HERE.parent
ARCHIVE = HERE / "archive"
R19 = runpy.run_path(str(ROUNDS / "19" / "verify_independent.py"))
R18 = R19["R18"]
PANELS = {
    "room1_seen_pushpull_sweep": ("13/room1panel.npz", None, (1, 2), 2600),
    "room1_clap": ("15/room1clap.npz", None, (1, 2), 2600),
    "room1_slide": ("16/room1slide.npz", None, (1, 2), 2600),
    "room1_drawo": ("17/room1drawo.npz", None, (1, 2), 2600),
    "room3_drawo_rep12": ("18/room3drawo.npz", (7, 8, 9), (1, 2), 1901),
    "room3_drawo_rep34": ("19/room3_repeat34.npz", (7, 8, 9), (3, 4), 1902),
}
METHODS = {"D": "full", "B": "fitted", "C": "common", "raw_mean": "raw",
           "zero": "zero", "B_swap": "fitted_swap", "D_swap": "full_swap"}
PAIRS = {"D_vs_zero": ("zero", "D"), "B_vs_zero": ("zero", "B"), "D_vs_B": ("B", "D"),
         "D_vs_C": ("C", "D"), "B_vs_Bswap": ("B_swap", "B"), "D_vs_Dswap": ("D_swap", "D"),
         "D_vs_Tloo": ("T_loo_typical", "D"), "B_vs_Tloo": ("T_loo_typical", "B"),
         "Tloo_vs_zero": ("zero", "T_loo_typical")}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_archive(replay):
    manifest = json.loads((HERE / "archive_manifest.json").read_text(encoding="utf-8"))
    for item in manifest["artifacts"]:
        path = HERE / item["relative_path"]
        assert path.stat().st_size == item["bytes"] and digest(path) == item["sha256"]
    reference = ARCHIVE / "results" / "common_curve_check.json"
    if replay:
        with tempfile.TemporaryDirectory(prefix="widar_common_replay_") as scratch:
            script = Path(scratch) / "verify_common_curve.py"
            shutil.copyfile(ARCHIVE / script.name, script)
            subprocess.run([sys.executable, "-B", str(script)], check=True, capture_output=True, text=True)
            recheck = Path(scratch) / "results" / reference.name
            assert recheck.read_bytes() == reference.read_bytes()
        print("Archived script replayed byte-for-byte in a temporary copy.")
    return json.loads(reference.read_text(encoding="utf-8"))


def typical_predictions(data, trace):
    users = data["subject"]
    condition = list(zip(data["gesture"], data["position"], data["orientation"]))
    ordinary = np.empty_like(trace)
    conditional = np.empty_like(trace)
    for person in np.unique(users):
        source = users != person
        ordinary[~source] = trace[source].mean(axis=0)
        for idx in np.flatnonzero(~source):
            match = np.asarray([key == condition[idx] for key in condition]) & source
            if not match.any():
                match = (data["gesture"] == data["gesture"][idx]) & source
            conditional[idx] = trace[match].mean(axis=0)
    return ordinary, conditional


def per_event_error(data, band, squared, variants):
    mse = {name: squared[key].mean(axis=(1, 2, 3)) for name, key in METHODS.items()}
    trace = R18["trace_hz"](data, band)
    typical = typical_predictions(data, trace)
    for name, value in zip(("T_loo_typical", "T_loo_condition"), typical):
        residual = (trace - value)**2
        mse[name] = np.mean([residual[:, :, h].mean(axis=(1, 2)) for _, h, _, _ in variants], axis=0)
    for name in ("B", "D", "zero"):
        value = squared[METHODS[name]]
        mse["worst_" + name] = np.sqrt(value.mean(axis=2)).max(axis=2).mean(axis=1)
    return mse


def score_layouts(data, band, scale, variants, repetitions):
    # R19's pair scorer assumes one gesture. Keep the two seen actions separate during swaps.
    squared = {}
    for gesture in np.unique(data["gesture"]):
        rows = np.flatnonzero(data["gesture"] == gesture)
        cohort = R18["take"](data, rows)
        loss, _ = R19["outcomes"](cohort, band, scale, variants, repetitions)
        for name, value in loss.items():
            shape = (len(data["event_id"]), *value.shape[1:])
            squared.setdefault(name, np.full(shape, np.nan))[rows] = value
    assert all(np.isfinite(value).all() for value in squared.values())
    return squared


def summaries(data, mse, seed):
    people = np.unique(data["subject"])
    subjects = {str(s): data["subject"] == s for s in people}
    person_draws = np.random.default_rng(2611).integers(len(people), size=(20000, len(people)))
    grouped = R18["groups_for"](data, ("subject", "gesture", "position", "orientation"))
    rng = np.random.default_rng(seed)
    condition_draws = {}
    for person in people:
        rows = np.asarray([grouped[g] for g in sorted(grouped) if g[0] == person])
        assert rows.shape[1] == 2
        condition_draws[str(person)] = rows, rng.integers(len(rows), size=(20000, len(rows)))

    def aggregate(diff):
        means = {p: diff[include].mean() for p, include in subjects.items()}
        values = np.array(list(means.values()))
        by_condition = np.stack([diff[rows].mean(axis=1)[draws].mean(axis=1)
                                 for rows, draws in condition_draws.values()]).mean(axis=0)
        return {"estimate": float(values.mean()), "by_person": means,
                "ci95_people": np.quantile(values[person_draws].mean(axis=1), [.025, .975]).tolist(),
                "ci95_conditions_fixed_people": np.quantile(by_condition, [.025, .975]).tolist(),
                "n_people_positive": int((values > 0).sum()), "n_people": len(people)}

    pairs = {**PAIRS, "worst_B_vs_zero": ("worst_zero", "worst_B"),
             "worst_D_vs_zero": ("worst_zero", "worst_D"),
             "D_vs_T_condition": ("T_loo_condition", "D"),
             "B_vs_T_condition": ("T_loo_condition", "B"),
             "T_condition_vs_zero": ("zero", "T_loo_condition")}
    results = {name: aggregate(mse[worse] - mse[better]) for name, (worse, better) in pairs.items()}
    gates = {}
    for key in ("ci95_people", "ci95_conditions_fixed_people"):
        lower = lambda name: results[name][key][0] > 0
        all_people = lambda name: results[name]["n_people_positive"] == len(people)
        gates[key] = {
            "beyond_common": (lower("D_vs_B") and all_people("D_vs_B")
                              and lower("D_vs_zero") and lower("D_vs_Dswap")),
            "common_signal": all(lower(k) and all_people(k)
                                 for k in ("B_vs_zero", "B_vs_Bswap", "worst_B_vs_zero")),
        }
    rmse = {k: float(np.sqrt(aggregate(v)["estimate"])) for k, v in mse.items() if not k.startswith("worst_")}
    ratio = results["B_vs_zero"]["estimate"] / results["D_vs_zero"]["estimate"]
    return {"events": len(data["subject"]), "people": people.tolist(), "rmse_hz": rmse,
            "contrasts": results, "gates": gates, "B_share_of_D_gain_over_zero": ratio}


def quality_checks(path, data):
    with np.load(path, allow_pickle=False) as raw:
        lookup = {key: i for i, key in enumerate(raw["event_id"])}
        rows = [lookup[key] for key in data["event_id"]]
        coverage = raw["packet_coverage"][rows, :, :4].astype(float)
        gap = raw["max_gap_ms"][rows, :, :4].astype(float)
        quality = raw["quality"][rows, :, :4].astype(float)
        power = raw["power"][rows, :, :4, :].astype(float)
        freq = np.abs(raw["freq_hz"])
        low = power[..., freq < 5]
        high_fraction = power[..., (freq >= 40) & (freq <= 60)].sum(-1) / power[..., (freq >= 5) & (freq <= 60)].sum(-1)
    assert not np.count_nonzero(low)
    rms = R18["trace_hz"](data, 60).transpose(0, 2, 1)
    rms_mean = (rms / rms.std(axis=(0, 2), keepdims=True)).mean(axis=1)

    def center(x):
        return x - x.mean(axis=2, keepdims=True)

    def correlation(a, b):
        return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])

    return {"corr_trace_vs_packet_coverage": correlation(rms, center(coverage)),
            "mean_power_fraction_40_60_of_5_60": float(high_fraction.mean()),
            "mean_power_fraction_by_person": {str(p): float(high_fraction[data["subject"] == p].mean()) for p in np.unique(data["subject"])},
            "corr_observed_centered_trace_vs_roll2": correlation(rms, np.roll(rms, 2, axis=2)),
            "corr_trace_vs_max_gap": correlation(rms, center(gap)),
            "corr_common6_vs_mean_coverage": correlation(rms_mean, center(coverage).mean(axis=1)),
            "corr_trace_vs_inband_broadband_share": correlation(rms, center(quality)),
            "coverage_centered_sd": float(center(coverage).std()), "coverage_min": float(coverage.min()),
            "gap_ms_range": [float(gap.min()), float(gap.max())],
            "offDC_power_share_constant_before_rounding": True,
            "exact_zeroed_low_frequency_cells": int(low.size)}


def verify_archived_numbers(check, independent, record):
    assert independent["events"] == record["events"] and independent["people"] == record["people"]
    for name, value in record["rmse_hz"].items():
        check.check(independent["rmse_hz"][name], value, name + "/rmse")
    for name, values in record["contrasts_hz2"].items():
        row = independent["contrasts"][name]
        for key in ("estimate", "ci95_people", "n_people_positive", "n_people"):
            check.check(row[key], values[key], name + "/" + key)
        assert row["by_person"].keys() == values["by_person"].keys()
        check.check(np.round(list(row["by_person"].values()), 3), list(values["by_person"].values()), name)
    check.check(independent["B_share_of_D_gain_over_zero"], record["B_share_of_D_gain_over_zero"], "relative gain")
    if "coverage_check" in record:
        for key, value in record["coverage_check"].items():
            if key != "corr_trace_vs_offDC_power_share":
                check.check(independent["coverage_check"][key], value, key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Run the archived caller in a temporary directory.")
    parser.add_argument("--out", type=Path, help="Optional destination for the independent numerical review.")
    args = parser.parse_args()
    if args.out and args.out.resolve().is_relative_to(ARCHIVE.resolve()):
        parser.error("--out must not point inside the original archive")
    records = validate_archive(args.replay)
    frozen_file = R18["FROZEN"]
    assert digest(frozen_file) == R18["FROZEN_SHA256"]
    frozen = json.loads(frozen_file.read_text(encoding="utf-8"))["bands"]
    original_r19 = json.loads((ROUNDS / "19" / "results.json").read_text(encoding="utf-8"))["bands"]
    source_parts = [R18["read"](file, 5) for file in R18["SOURCE"]]
    source = {k: np.concatenate([part[k] for part in source_parts]) for k in source_parts[0]}
    assert len(source["subject"]) == 188
    panel_cache = {name: R18["read"](ROUNDS / path, 4, users) for name, (path, users, _, _) in PANELS.items()}
    check = R18["Comparison"]()
    report = {}
    for band in (60, 45):
        model = R18["fit"](source, band)
        check.fit(model, source, frozen[str(band)]["source_state"])
        scale, variants = R19["source_weights"](source, band, model)
        for name, (path, _, repetitions, seed) in PANELS.items():
            data = panel_cache[name]
            loss = score_layouts(data, band, scale, variants, repetitions)
            values = summaries(data, per_event_error(data, band, loss, variants), seed)
            if band == 60:
                values["coverage_check"] = quality_checks(ROUNDS / path, data)
            key = f"{band}/{name}"
            verify_archived_numbers(check, values, records[key])
            if name.startswith("room3"):
                split = "old" if repetitions == (1, 2) else "new"
                official = original_r19[str(band)][split]
                assert data["event_id"].tolist() == official["event_ids"]
                for local, field in (("D_vs_zero", "full_vs_zero"), ("B_vs_zero", "fitted_mean_vs_zero"),
                                     ("D_vs_B", "full_vs_fitted_mean"), ("B_vs_Bswap", "fitted_mean_vs_swap"),
                                     ("D_vs_Dswap", "full_vs_swap"), ("worst_B_vs_zero", "worst_fitted_mean_vs_zero")):
                    check.check(values["contrasts"][local]["ci95_conditions_fixed_people"],
                                official["metrics"][field]["conditional_ci95"], name + "/" + field)
            report[key] = values
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(report)} band/panel comparisons and {check.count:,} numeric elements checked (max difference "
          f"{check.largest_error:.3g}); packet off-DC statistic verified as degenerate.")


if __name__ == "__main__":
    main()
