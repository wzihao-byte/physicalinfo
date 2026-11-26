"""Audit the fixed-plate foam VNA experiment using independent estimators."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "physical_cycles" / "48"
MATERIALS = ("EPE3", "EPS1", "EPS3")
PANELS = {("back", "t2"): "back", ("front", "t2"): "front_early", ("front", "t3"): "front_late"}
WINDOW_PS = {"back": (-150., 150.), "front_early": (-150., 150.), "front_late": (350., 650.)}
MM_PER_PS = 299_792_458. / (2. * 10**9)
THICKNESS = {"EPE3": (74.81, .05), "EPS1": (75.73, .26), "EPS3": (75.93, .40)}
APPARATUS_TABLE_MM = {"EPE3": 74.81, "EPS1": 75.50, "EPS3": 75.90}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def parse_label(name, material):
    path = PurePosixPath(name)
    require(path.parts == (material, path.name) and path.suffix.lower() == ".s1p",
            f"Unexpected VNA filename {name}")
    lower = path.stem.lower()
    if lower.startswith("twowhite ") and material == "EPS3" and " mrpbk " in lower:
        window, condition = "t2", "bare"
    else:
        window = lower[:2]
        condition = "bare" if lower[2:4] == "wo" else "foam"
    tokens = lower.split()
    plane = "front" if "mrpfr" in tokens else "back"
    require((plane, window) in PANELS and any(token in ("mrpfr", "mrpbk", "mrpback") for token in tokens),
            f"Unknown acquisition role {name}")
    sample = {"EPE3": "gray epe 3lb ", "EPS1": "white eps 1lb ", "EPS3": "white eps 3lb "}[material]
    require(sample in lower, f"Wrong material in {name}")
    return plane, window, int(tokens[-1]), condition


def read_inventory(directory):
    path = directory / "acquisition.json"
    manifest = json.loads(path.read_bytes())
    require(set(manifest["archives"]) == set(MATERIALS) and manifest["version"] == "v1", "Archive pins changed.")
    require(manifest["format"]["option_line"].lower() == "# s s ri r 50", "Unexpected VNA option.")
    groups = {(material, panel): {} for material in MATERIALS for panel in PANELS.values()}
    names = {material: set() for material in MATERIALS}
    for pair in manifest["pairs"]:
        material, plane, window, run = (pair[k] for k in ("material", "plane", "window", "run_id"))
        panel = PANELS[(plane, window)]
        require(run not in groups[material, panel], "Repeated material/plane/window/run.")
        for condition in ("foam", "bare"):
            item = pair[condition]
            member = item["member"]
            require(parse_label(member, material) == (plane, window, run, condition),
                    f"Independent label disagrees in {member}")
            require(member not in names[material], f"Repeated VNA member {member}")
            names[material].add(member)
            axis = item["time_axis"]
            require(axis["unit"] == "s" and axis["samples"] == 3001
                    and 0. < float(axis["min_step_seconds"]) <= float(axis["max_step_seconds"]),
                    f"Unexpected physical coordinates for {member}")
            first, last = [float(axis[key]) * 1e12 for key in ("first_seconds", "last_seconds")]
            low, high = WINDOW_PS[panel]
            require(first <= low + 1e-10 and last >= high - 1e-10, f"Window not covered by {member}")
        groups[material, panel][run] = pair

    archive_paths = {}
    for material in MATERIALS:
        pin = manifest["archives"][material]
        archive = ROOT / pin["path"]
        require(archive.stat().st_size == pin["bytes"] and digest(archive.read_bytes()) == pin["sha256"],
                f"Archive bytes changed for {material}.")
        with ZipFile(archive) as package:
            entries = [row.filename for row in package.infolist() if row.filename.lower().endswith(".s1p")]
        require(len(entries) == 30 and set(entries) == names[material], f"ZIP membership changed for {material}.")
        for panel in PANELS.values():
            expected = {21, 23, 24, 25, 26} if material == "EPE3" and panel.startswith("front") else set(range(1, 6))
            require(set(groups[material, panel]) == expected, f"Missing runs for {material}/{panel}.")
        require(all(groups[material, "front_early"][run]["position_token"] ==
                    groups[material, "front_late"][run]["position_token"] for run in groups[material, "front_early"]),
                f"Front windows are different experiment settings for {material}.")
        archive_paths[material] = archive
    return manifest, groups, archive_paths


def drift_brackets(back_runs):
    bare = sorted((datetime.fromisoformat(row["bare"]["instrument_time"]), run)
                  for run, row in back_runs.items())
    brackets = {}
    all_dates = set()
    for run, pair in sorted(back_runs.items()):
        when = datetime.fromisoformat(pair["foam"]["instrument_time"])
        same_id_bare = datetime.fromisoformat(pair["bare"]["instrument_time"])
        all_dates.update((when.date(), same_id_bare.date()))
        require(when < same_id_bare, "Back trace order is not foam then same-run bare.")
        previous = [entry for entry in bare if entry[0] < when]
        following = [entry for entry in bare if entry[0] > when]
        if not previous or not following:
            require(run == 1 and not previous, "Only the first back trace may lack a bracket.")
            continue
        before, after = previous[-1], following[0]
        require(before[1] == run - 1 and after[1] == run, "Unexpected chronological bare bracket.")
        fraction = (when - before[0]).total_seconds() / (after[0] - before[0]).total_seconds()
        require(0 < fraction < 1, "Drift interpolation would extrapolate.")
        brackets[run] = (before[1], after[1], fraction)
    require(len(all_dates) == 1 and len(brackets) == 4, "Back traces no longer share four same-day brackets.")
    return brackets


def read_trace(raw, entry):
    require(len(raw) == entry["bytes"] and digest(raw) == entry["sha256"], "VNA member hash changed.")
    lines = [line.strip() for line in raw.splitlines()]
    require(sum(line.lower().split() == [b"#", b"s", b"s", b"ri", b"r", b"50"] for line in lines) == 1
            and b"!Correction: S11(Full 1 Port(1))" in lines, "Missing calibration declaration.")
    times = [line[7:] for line in lines if line.startswith(b"!Date: ")]
    require(len(times) == 1, "Expected a single instrument timestamp.")
    observed = datetime.strptime(times[0].decode("ascii"), "%A, %B %d, %Y %H:%M:%S")
    require(observed == datetime.fromisoformat(entry["instrument_time"]), "Instrument timestamp changed.")
    values = np.loadtxt(BytesIO(raw), comments=("#", "!"))
    require(values.shape == (3001, 3) and np.isfinite(values).all(), "Invalid VNA trace.")
    time_ps = values[:, 0] * 1e12
    require(np.all(np.diff(time_ps) > 0), "Native coordinates not strictly increasing.")
    return time_ps, np.hypot(values[:, 1], values[:, 2])


def three_point(time, strength, center):
    """Return a vertex from a locally centered two-equation parabola."""
    require(0 < center < len(time) - 1, "A peak needs one measured neighbor on either side.")
    x = time[[center - 1, center + 1]] - time[center]
    delta = strength[[center - 1, center + 1]] - strength[center]
    a, b = np.linalg.solve(np.column_stack((x**2, x)), delta)
    if a >= 0:
        return None, float(strength[center])
    offset = -b / (2. * a)
    if not x[0] <= offset <= x[1]:
        return None, float(strength[center])
    return float(time[center] + offset), float(strength[center] + a * offset**2 + b * offset)


def extract_peak(time, magnitude, window):
    low, high = window
    inside = (time >= low) & (time <= high)
    time, power = time[inside], magnitude[inside]**2
    require(len(time) >= 3, "Peak window does not contain three native samples.")
    center = int(np.argmax(power))
    if not 0 < center < len(time) - 1:
        return None, float(power[center])
    peak, fitted = three_point(time, power, center)
    if peak is None or min(peak - time[0], time[-1] - peak) <= 5.:
        return None, float(power[center])
    return peak, fitted


def aligned_delay(bare, foam, bare_peak, window, halfwidth):
    """Positive sign means the foam envelope arrives later than bare."""
    bare_t, bare_mag = bare
    foam_t, foam_mag = foam
    if bare_peak is None:
        return None, None
    low, high = window
    b = (bare_t >= low) & (bare_t <= high)
    f = (foam_t >= low) & (foam_t <= high)
    bare_t, bare_mag = bare_t[b], bare_mag[b]
    foam_t, foam_mag = foam_t[f], foam_mag[f]
    # Integer steps avoid cumulative rounding and keep physical support fixed.
    low = max(bare_t[0], foam_t[0] + 60., bare_peak - halfwidth)
    high = min(bare_t[-1], foam_t[-1] - 60., bare_peak + halfwidth)
    steps = np.arange(int(np.ceil(low / .1)), int(np.floor(high / .1)) + 1)
    center = steps * .1
    if len(center) < 3:
        return None, None
    y = np.interp(center, bare_t, bare_mag)
    y -= y.mean()
    shifts = np.arange(-600, 601)
    target = np.interp((steps[None, :] + shifts[:, None]) * .1, foam_t, foam_mag)
    target -= target.mean(axis=1, keepdims=True)
    factors = np.linalg.norm(target, axis=1) * np.linalg.norm(y)
    correlation = np.divide(np.einsum("ij,j->i", target, y), factors,
                            out=np.full(len(shifts), -np.inf), where=factors > 0.)
    index = int(np.argmax(correlation))
    if not np.isfinite(correlation[index]):
        return None, None
    coefficient = float(np.clip(correlation[index], -1., 1.))
    lag = float(shifts[index] * .1) if 0 < index < len(shifts) - 1 else None
    return lag, coefficient


def collect_traces(groups, archive_paths):
    curves = {}
    for material, archive in archive_paths.items():
        with ZipFile(archive) as package:
            for panel in PANELS.values():
                for run, pair in groups[material, panel].items():
                    curves[material, panel, run] = {
                        condition: read_trace(package.read(pair[condition]["member"]), pair[condition])
                        for condition in ("foam", "bare")
                    }
    return curves


def finite_values(values):
    return np.array([float(value) for value in values if value is not None])


def front_brackets(rows):
    ordered_bare = sorted((datetime.fromisoformat(pair["bare"]["instrument_time"]), run)
                          for run, pair in rows.items())
    result = {}
    for run, pair in rows.items():
        when = datetime.fromisoformat(pair["foam"]["instrument_time"])
        for (before, k), (after, j) in zip(ordered_bare, ordered_bare[1:]):
            if before <= when < after:
                result[run] = k, j, (when - before).total_seconds() / (after - before).total_seconds()
                break
    return result


def build_measurements(groups, curves, brackets):
    measurements = {}
    for (material, panel), rows in groups.items():
        measures = {}
        window = WINDOW_PS[panel]
        for run, pair in sorted(rows.items()):
            traces = curves[material, panel, run]
            item = {f"{condition}_time": pair[condition]["instrument_time"] for condition in ("foam", "bare")}
            for condition, (t, magnitude) in traces.items():
                peak = extract_peak(t, magnitude, window)
                item[f"{condition}_peak_ps"], item[f"{condition}_power"] = peak
                item[f"{condition}_wide_peak_ps"] = extract_peak(t, magnitude, (t[0], t[-1]))[0]
            foam_peak = item["foam_peak_ps"]
            bare_peak = item["bare_peak_ps"]
            item["peak_shift_ps"] = foam_peak - bare_peak if foam_peak is not None and bare_peak is not None else None
            for width in (50, 35):
                lag, r = aligned_delay(traces["bare"], traces["foam"], bare_peak, window, width)
                item[f"envelope_{width}_ps"] = lag
                item[f"envelope_{width}_r"] = r
            item["bracketed_drift_ps"] = None
            measures[run] = item
        if panel != "front_early":
            anchors = brackets[material] if panel == "back" else front_brackets(rows)
            for run, (before, after, fraction) in anchors.items():
                low = measures[before]["bare_peak_ps"]
                high = measures[after]["bare_peak_ps"]
                foam = measures[run]["foam_peak_ps"]
                if all(value is not None for value in (low, high, foam)):
                    measures[run]["bracketed_drift_ps"] = foam - ((1. - fraction) * low + fraction * high)
        measurements[material, panel] = measures
    return measurements


def sample_summary(values, *index):
    values = finite_values(values)
    count = len(values)
    if not count:
        return {"n": 0, "median": None, "ci95": None, "values": []}
    sequence = np.random.default_rng(np.random.SeedSequence([480088, *index]))
    medians = np.median(values[sequence.integers(0, count, (10_000, count))], axis=1)
    return {"n": count, "median": float(np.median(values)),
            "ci95": np.percentile(medians, [2.5, 97.5]).tolist(), "values": values.tolist()}


def describe_measurements(measurements):
    metrics = {material: {} for material in MATERIALS}
    for (material, panel), records in measurements.items():
        values = list(records.values())
        bare = finite_values(row["bare_peak_ps"] for row in values)
        foam = finite_values(row["foam_peak_ps"] for row in values)
        if panel == "front_early":
            metrics[material][panel] = {
                "n": len(values), "foam_peak_count": len(foam), "bare_peak_count": len(bare),
                "foam_peak_power_median": float(np.median([row["foam_power"] for row in values])),
                "bare_peak_power_median": float(np.median([row["bare_power"] for row in values])),
            }
            continue
        in_clock_order = sorted(values, key=lambda row: row["bare_time"])
        bare_time_order = [row["bare_peak_ps"] for row in in_clock_order]
        repeats = [after - before for before, after in combinations(bare_time_order, 2)
                   if before is not None and after is not None]
        cross = [inserted - air for inserted in foam for air in bare]
        panel_index = {"back": 0, "front_late": 2}[panel]
        ids = MATERIALS.index(material), panel_index
        columns = ("peak_shift_ps", "envelope_50_ps", "envelope_35_ps", "bracketed_drift_ps")
        tags = ("peak_ps", *columns[1:])
        rec = {
            tag: sample_summary((row[key] for row in values), *ids, i)
            for i, (tag, key) in enumerate(zip(tags, columns))
        }
        rec.update({
            "n": len(values),
            "positive_matched_pairs": sum(value > 0 for value in rec["peak_ps"]["values"]),
            "plate_apparent_mm": sample_summary(np.asarray(rec["peak_ps"]["values"]) * MM_PER_PS, *ids, 0),
            "bare_position_mm": sample_summary(bare * MM_PER_PS, *ids, 4),
            "all_cross_pair_min_ps": float(min(cross)) if cross else None,
            "all_cross_pair_max_ps": float(max(cross)) if cross else None,
            "all_cross_pair_finite": len(cross),
            "all_cross_pair_positive": sum(bool(value > 0) for value in cross),
            "bare_repeat_abs_q95_ps": float(np.quantile(np.abs(repeats), .95)) if repeats else None,
            "bare_repeat_differences_ps": repeats,
            "bare_adjacent_ps": [after - before for before, after in zip(bare_time_order, bare_time_order[1:])
                                 if before is not None and after is not None],
        })
        for condition in ("bare", "foam"):
            cell = []
            for row in values:
                first, second = row[f"{condition}_wide_peak_ps"], row[f"{condition}_peak_ps"]
                if first is not None and second is not None:
                    cell.append(first - second)
            rec[f"wide_minus_main_{condition}_ps"] = cell
        metrics[material][panel] = rec
    return metrics


def agrees(base, alternative):
    return (base is not None and alternative is not None and min(base, alternative) > 0
            and abs(base - alternative) <= max(2., base / 4))


def assess_thresholds(metrics):
    material_reports = {}
    front_geometry = "front_bare_geometry_within_4mm"
    for material in MATERIALS:
        back = metrics[material]["back"]
        late = metrics[material]["front_late"]
        shift = back["peak_ps"]["median"]
        still_air = late["bare_position_mm"]["median"]
        late_shift = late["peak_ps"]["median"]
        drift = back["bracketed_drift_ps"]
        thickness, spread = THICKNESS[material]
        offset = still_air - thickness if still_air is not None else None
        material_reports[material] = {
            "gates": {
                "back_shift_at_least_two_ps": shift is not None and shift >= 2. and back["positive_matched_pairs"] >= 4,
                "back_complete_separation": back["all_cross_pair_finite"] == 25 and back["all_cross_pair_min_ps"] > 0.,
                "back_shift_exceeds_bare_q95": (shift is not None and back["bare_repeat_abs_q95_ps"] is not None
                                                and shift > back["bare_repeat_abs_q95_ps"]),
                "back_shift_consistent_with_envelope": agrees(shift, back["envelope_50_ps"]["median"]),
                "positive_after_bracketed_drift": drift["n"] == 4 and drift["median"] > 0.,
                "front_late_consistent_with_back": agrees(shift, late_shift),
                "front_late_consistent_with_envelope": agrees(late_shift, late["envelope_50_ps"]["median"]),
                front_geometry: offset is not None and abs(offset) <= 4.,
            },
            "physical_reference": {
                "thickness_mm": thickness,
                "thickness_reported_spread_mm": spread,
                "apparatus_table_thickness_mm": APPARATUS_TABLE_MM[material],
                "front_bare_position_minus_thickness_mm": offset,
                "effective_propagation_factor": 1 + shift * MM_PER_PS / thickness if shift is not None else None,
            },
        }
    confirmed = all(all(value for gate, value in item["gates"].items() if gate != front_geometry)
                    for item in material_reports.values())
    return material_reports, confirmed


def compare(actual, saved, label):
    if isinstance(actual, dict):
        require(actual.keys() == saved.keys(), f"Reported fields changed in {label}.")
        for k, value in actual.items():
            compare(value, saved[k], f"{label}/{k}")
    elif isinstance(actual, (list, float)):
        require(saved is not None and np.allclose(actual, saved, atol=1e-8, rtol=0),
                f"Independent numeric result differs in {label}: {actual} vs {saved}.")
    else:
        require(actual == saved, f"Independent result differs in {label}: {actual} vs {saved}.")


def match_trials(path, measurements):
    seen = set()
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            panel = PANELS[row["plane"], row["window"]]
            run = int(row["run_id"])
            material = row["material"]
            identity = material, panel, run
            require(identity not in seen, f"Repeated saved trial {identity}.")
            seen.add(identity)
            current = measurements[material, panel][run]
            for key, value in current.items():
                reported = row[key] if key.endswith("_time") else (
                    None if row[key].lower() in ("nan", "") else float(row[key])
                )
                compare(value, reported, f"{identity}/{key}")
    require(len(seen) == 45, "Wrong count of archived window pairs.")
    return len(seen)


def metadata_report(directory):
    manifest, groups, archive_paths = read_inventory(directory)
    brackets = {material: drift_brackets(groups[material, "back"]) for material in MATERIALS}
    report = {
        "manifest_sha256": digest((directory / "acquisition.json").read_bytes()),
        "archives_sha256": {material: manifest["archives"][material]["sha256"] for material in MATERIALS},
        "member_count_by_panel": dict(Counter({panel: sum(2 * len(groups[material, panel]) for material in MATERIALS)
                                              for panel in PANELS.values()})),
        "brackets_run_before_run_after_later_weight": brackets,
    }
    return report, groups, archive_paths, brackets


def audit(directory, metadata_only):
    report, groups, archives, brackets = metadata_report(directory)
    if metadata_only:
        return report
    require((directory / "freeze.json").is_file() and (directory / "results.json").is_file(),
            "The RF audit requires a frozen, scored experiment.")
    freeze_path = directory / "freeze.json"
    for name, pinned in json.loads(freeze_path.read_bytes()).items():
        require(digest((ROOT / name).read_bytes()) == pinned, f"Frozen source changed at {name}.")
    measurements = build_measurements(groups, collect_traces(groups, archives), brackets)
    metrics = describe_measurements(measurements)
    gate_reports, confirmed = assess_thresholds(metrics)
    computed = {"confirmed": confirmed, "mm_per_ps": MM_PER_PS,
                "materials": {material: metrics[material] | gate_reports[material] for material in MATERIALS}}
    results_path = directory / "results.json"
    trials_path = directory / "trials.csv"
    trial_count = match_trials(trials_path, measurements)
    compare(computed, json.loads(results_path.read_bytes()), "results")
    report.update(score_and_trials_verified=True, paired_windows_verified=trial_count, recomputed=computed,
                  freeze_sha256=digest(freeze_path.read_bytes()), results_sha256=digest(results_path.read_bytes()),
                  trials_sha256=digest(trials_path.read_bytes()))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(audit(args.directory, args.metadata_only), indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
