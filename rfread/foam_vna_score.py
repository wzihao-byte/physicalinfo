"""Score the apparent time-of-flight shift of a stationary plate."""

import argparse
import csv
from datetime import datetime
import hashlib
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.constants import speed_of_light

from .foam_vna_delay import BACK_WINDOW_PS, FRONT_LATE_WINDOW_PS, correlation_shift, crop_window, peak


OUTPUT = Path("results/physical_cycles/48")
SOURCE_FILES = tuple(Path(f"rfread/foam_vna_{part}.py") for part in ("acquire", "delay", "score"))
MM_PER_PS = speed_of_light * 0.5e-9
BOOTSTRAP_SEED = 480088
BOOTSTRAP_DRAWS = 10_000
MATERIALS = ("EPE3", "EPS1", "EPS3")
GROUPS = (("back", "t2", "back"), ("front", "t2", "front_early"), ("front", "t3", "front_late"))
THICKNESS_MM = {"EPE3": (74.81, .05), "EPS1": (75.73, .26), "EPS3": (75.93, .40)}
PUBLISHED_PAPER_THICKNESS_MM = {"EPE3": 74.81, "EPS1": 75.50, "EPS3": 75.90}
WINDOW_PS = {"t2": BACK_WINDOW_PS, "t3": FRONT_LATE_WINDOW_PS}
MISSING = float("nan")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def freeze(out, create=False):
    paths = (*SOURCE_FILES, *(out / name for name in ("selection.md", "protocol.md", "reference_readout.md", "acquisition.json")))
    current = {path.as_posix(): digest(path.read_bytes()) for path in paths}
    saved = out / "freeze.json"
    if saved.exists():
        if json.loads(saved.read_text(encoding="utf-8")) != current:
            raise ValueError("The frozen observation receipt, protocol, or code changed")
    elif create:
        json_write(saved, current)
    else:
        raise ValueError("Freeze this protocol and method before reading RF values")


def trace(content, receipt, window):
    if len(content) != receipt["bytes"] or digest(content) != receipt["sha256"]:
        raise ValueError(f"Unexpected VNA curve contents: {receipt['member']}")
    rows = [line for line in content.splitlines() if line.strip() and not line.lstrip().startswith((b"!", b"#"))]
    array = np.loadtxt(BytesIO(b"\n".join(rows)), dtype=np.float64)
    if array.shape != (receipt["time_axis"]["samples"], 3) or not np.isfinite(array).all():
        raise ValueError(f"Invalid complex time series: {receipt['member']}")
    time = array[:, 0] * 1e12
    response = array[:, 1] + 1j * array[:, 2]
    inside_time, inside_response = crop_window(time, response, WINDOW_PS[window])
    return inside_time, inside_response, time, response


def trial(pair, archive):
    foam, bare = pair["foam"], pair["bare"]
    t_foam, z_foam, wide_foam_t, wide_foam_z = trace(archive.read(foam["member"]), foam, pair["window"])
    t_bare, z_bare, wide_bare_t, wide_bare_z = trace(archive.read(bare["member"]), bare, pair["window"])
    foam_peak = peak(t_foam, z_foam)
    bare_peak = peak(t_bare, z_bare)
    row = {key: pair[key] for key in ("material", "plane", "window", "run_id")}
    row.update(foam_time=foam["instrument_time"], bare_time=bare["instrument_time"],
               foam_peak_ps=foam_peak.time_ps, bare_peak_ps=bare_peak.time_ps,
               peak_shift_ps=foam_peak.time_ps - bare_peak.time_ps,
               foam_power=foam_peak.power, bare_power=bare_peak.power,
               foam_wide_peak_ps=peak(wide_foam_t, wide_foam_z).time_ps,
               bare_wide_peak_ps=peak(wide_bare_t, wide_bare_z).time_ps,
               bracketed_drift_ps=MISSING)
    for width in (50, 35):
        shift = correlation_shift(t_bare, z_bare, t_foam, z_foam, bare_peak_ps=bare_peak.time_ps, half_width_ps=width)
        row[f"envelope_{width}_ps"] = shift.shift_ps
        row[f"envelope_{width}_r"] = shift.correlation
    return row


def bracket_drift(rows):
    samples = sorted((datetime.fromisoformat(row["bare_time"]), row["bare_peak_ps"]) for row in rows)
    for row in rows:
        key = datetime.fromisoformat(row["foam_time"])
        for (before, left), (after, right) in zip(samples, samples[1:]):
            if before <= key < after:
                part = (key - before).total_seconds() / (after - before).total_seconds()
                row["bracketed_drift_ps"] = row["foam_peak_ps"] - (left + part * (right - left))
                break


def column(rows, column_name):
    return np.array([row[column_name] for row in rows])


def describe(values, seed):
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0, "median": None, "ci95": None, "values": []}
    rng = np.random.default_rng(np.random.SeedSequence([BOOTSTRAP_SEED, *seed]))
    sampled = values[rng.integers(len(values), size=(BOOTSTRAP_DRAWS, len(values)))]
    return {"n": len(values), "median": float(np.median(values)),
            "ci95": np.quantile(np.median(sampled, axis=1), [0.025, 0.975]).tolist(), "values": values.tolist()}


def extremes(values):
    finite = values[np.isfinite(values)]
    return (float(finite.min()), float(finite.max())) if len(finite) else (None, None)


def group(rows, seed, early):
    rows.sort(key=lambda row: row["run_id"])
    foam, bare = (column(rows, key) for key in ("foam_peak_ps", "bare_peak_ps"))
    if early:
        return {"n": len(rows), "foam_peak_count": int(np.isfinite(foam).sum()),
                "bare_peak_count": int(np.isfinite(bare).sum()),
                "foam_peak_power_median": float(np.median(column(rows, "foam_power"))),
                "bare_peak_power_median": float(np.median(column(rows, "bare_power")))}
    bracket_drift(rows)
    bare_ordered = sorted(rows, key=lambda row: row["bare_time"])
    bare_time_series = column(bare_ordered, "bare_peak_ps")
    bare_repeats = np.array([after - before for before, after in combinations(bare_time_series, 2)])
    finite_repeats = bare_repeats[np.isfinite(bare_repeats)]
    all_cross = (foam[:, None] - bare).ravel()
    cross_low, cross_high = extremes(all_cross)
    summary = {}
    for i, (tag, key) in enumerate((
        ("peak_ps", "peak_shift_ps"), ("envelope_50_ps", "envelope_50_ps"), ("envelope_35_ps", "envelope_35_ps"),
        ("bracketed_drift_ps", "bracketed_drift_ps"),
    )):
        summary[tag] = describe(column(rows, key), (*seed, i))
    summary["plate_apparent_mm"] = describe(column(rows, "peak_shift_ps") * MM_PER_PS, (*seed, 0))
    summary["bare_position_mm"] = describe(bare * MM_PER_PS, (*seed, 4))
    grid_delta = column(rows, "bare_wide_peak_ps") - bare
    summary.update(
        n=len(rows), positive_matched_pairs=int((column(rows, "peak_shift_ps") > 0.).sum()),
        all_cross_pair_min_ps=cross_low, all_cross_pair_max_ps=cross_high,
        all_cross_pair_positive=int((all_cross > 0.).sum()), all_cross_pair_finite=int(np.isfinite(all_cross).sum()),
        bare_repeat_abs_q95_ps=float(np.quantile(np.abs(finite_repeats), .95)) if len(finite_repeats) else None,
        bare_repeat_differences_ps=finite_repeats.tolist(), bare_adjacent_ps=np.diff(bare_time_series)[
            np.isfinite(np.diff(bare_time_series))].tolist(),
        wide_minus_main_bare_ps=grid_delta[np.isfinite(grid_delta)].tolist(),
        wide_minus_main_foam_ps=(column(rows, "foam_wide_peak_ps") - foam)[
            np.isfinite(column(rows, "foam_wide_peak_ps") - foam)].tolist(),
    )
    return summary


def consistent(first, second):
    return first is not None and second is not None and first > 0 and second > 0 and abs(first - second) <= max(2., .25 * first)


def gate(summary, material):
    back, front = summary["back"], summary["front_late"]
    med = back["peak_ps"]["median"]
    relative_gate = med is not None and med >= 2 and back["positive_matched_pairs"] >= 4
    ordered_separation = back["all_cross_pair_finite"] == 25 and back["all_cross_pair_min_ps"] > 0.
    beyond_bare = med is not None and back["bare_repeat_abs_q95_ps"] is not None and med > back["bare_repeat_abs_q95_ps"]
    drift_value = back["bracketed_drift_ps"]["median"]
    after_drift = back["bracketed_drift_ps"]["n"] == 4 and drift_value is not None and drift_value > 0
    thickness, sigma = THICKNESS_MM[material]
    front_pos = front["bare_position_mm"]["median"]
    geometric_origin = front_pos is not None and abs(front_pos - thickness) <= 4.
    front_peak = front["peak_ps"]["median"]
    return {
        "back_shift_at_least_two_ps": relative_gate,
        "back_complete_separation": ordered_separation,
        "back_shift_exceeds_bare_q95": beyond_bare,
        "back_shift_consistent_with_envelope": consistent(med, back["envelope_50_ps"]["median"]),
        "positive_after_bracketed_drift": after_drift,
        "front_late_consistent_with_back": consistent(med, front_peak),
        "front_late_consistent_with_envelope": consistent(front_peak, front["envelope_50_ps"]["median"]),
        "front_bare_geometry_within_4mm": geometric_origin,
    }, {
        "thickness_mm": thickness, "thickness_reported_spread_mm": sigma,
        "apparatus_table_thickness_mm": PUBLISHED_PAPER_THICKNESS_MM[material],
        "front_bare_position_minus_thickness_mm": None if front_pos is None else front_pos - thickness,
        "effective_propagation_factor": None if med is None else 1 + med * MM_PER_PS / thickness,
    }


def evaluate(out):
    freeze(out)
    data = json.loads((out / "acquisition.json").read_text(encoding="utf-8"))
    rows, summary = [], {}
    for i, material in enumerate(MATERIALS):
        source = data["archives"][material]
        archive_data = Path(source["path"]).read_bytes()
        if digest(archive_data) != source["sha256"]:
            raise ValueError(f"The cached {material} archive did not match the frozen manifest")
        with ZipFile(BytesIO(archive_data)) as archive:
            material_rows = [trial(pair, archive) for pair in data["pairs"] if pair["material"] == material]
        outcome = {}
        for j, (plane, window, key) in enumerate(GROUPS):
            subset = [row for row in material_rows if row["plane"] == plane and row["window"] == window]
            if len(subset) != 5:
                raise ValueError(f"Expected five rounds for {material}, {plane}, {window}")
            outcome[key] = group(subset, (i, j), key == "front_early")
        outcome["gates"], outcome["physical_reference"] = gate(outcome, material)
        rows.extend(material_rows)
        summary[material] = outcome
    with (out / "trials.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    waveform_gates = [all(value for key, value in item["gates"].items() if key != "front_bare_geometry_within_4mm")
                      for item in summary.values()]
    json_write(out / "results.json", {"confirmed": all(waveform_gates), "mm_per_ps": MM_PER_PS, "materials": summary})
    print(json.dumps({"confirmed": all(waveform_gates), "back_ps": {name: value["back"]["peak_ps"]["median"]
                      for name, value in summary.items()}}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("freeze", "score"), default="score")
    parser.add_argument("--out", default=OUTPUT, type=Path)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.out, create=True)
    else:
        evaluate(args.out)


if __name__ == "__main__":
    main()
