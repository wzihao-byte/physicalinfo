"""Independently audit DDOAS metadata, source-held predictions, and controls."""

from bisect import bisect_left
from collections import Counter
from hashlib import md5, sha256
from itertools import product
from numbers import Real
import json
from pathlib import Path
import re
import sys

import numpy as np
from numpy.testing import assert_allclose


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "physical_cycles" / "53"
WHEEL = ROOT / "output/ddoas_cache/runtime/xlrd-2.0.2-py2.py3-none-any.whl"
WHEEL_DIGEST = "ea762c3d29f4cca48d82df517b6d89fbce4db3107f9d78713e48cd321d5c9aa9"
FREEZE_DIGEST = "ca5869d51ec4da7030def37c5eefb6d4e348ebb1695cbea1aab1057a8287d0ea"
# Zenodo 3819912 v2 release metadata.
RELEASE = {
    "BV.xls": (5_684_224, "dd567dce3938aad74f8308e32b5df76f"),
    "AK2.xls": (3_885_056, "f1d9ec76b0aabf49dd24577ce06e844c"),
    "TM.xls": (8_473_088, "21c7e15bb179b3096300050917eddd5c"),
    "SI.xls": (6_214_656, "2e942b3c556a47821c3b84fcf91635d2"),
    "readme.txt": (1_011, "e0214284f058e20f7d3975e05568c2ce"),
}
FREQUENCIES_HZ = (400e6, 1.4e9, 3.5e9, 8e9)
SINGLE = (1,)
MULTI = tuple(range(len(FREQUENCIES_HZ)))
METHODS = ("no_rf", "state_only", "warm_single", "warm_multifreq", "pooled_single", "pooled_multifreq",
           "state_single", "state_multifreq")
TOLERANCE = 1e-10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def release_paths(out):
    receipt = load_json(out / "acquisition.json")
    require(receipt["doi"] == "10.5281/zenodo.3819912" and receipt["version"] == "v2"
            and set(receipt["files"]) == set(RELEASE), "Unexpected original DDOAS release")
    expected_books = tuple(key for key in RELEASE if key.endswith(".xls"))
    require(tuple(receipt["workbook_keys"]) == expected_books, "Original workbook set differs")
    paths = {}
    for name, (size, published_md5) in RELEASE.items():
        item = receipt["files"][name]
        path = ROOT / item["path"]
        packed = path.read_bytes()
        require(path.name == name and item["url"] == f"https://zenodo.org/records/3819912/files/{name}?download=1"
                and len(packed) == item["bytes"] == size
                and md5(packed, usedforsecurity=False).hexdigest() == item["md5"] == published_md5
                and sha256(packed).hexdigest() == item["sha256"], f"Original file pin changed for {name}")
        paths[name] = path
    return paths


def verified_xlrd():
    require(digest(WHEEL) == WHEEL_DIGEST, "Pinned xlrd wheel changed")
    if str(WHEEL) not in sys.path:
        sys.path.insert(0, str(WHEEL))
    import xlrd
    require(xlrd.__version__ == "2.0.2" and str(WHEEL) in xlrd.__file__, "Wrong XLS parser is loaded")
    return xlrd


def temperature(text):
    found = re.fullmatch(r"t\s*=\s*(-?[0-9]+(?:\.[0-9]+)?)(?:\s*°C)?", text.strip(), flags=re.IGNORECASE)
    require(found is not None, f"Unexpected temperature marker {text!r}")
    return float(found[1])


def headers(sheet, first, stop):
    values = []
    for column in range(first, stop):
        pair = (sheet.cell_value(2, column), sheet.cell_value(3, column))
        if pair == ("", ""):
            continue
        water, density = pair
        require(isinstance(water, float) and isinstance(density, float) and 0. <= water <= 1.
                and 0. < density <= 2.5, f"Invalid reference header at {sheet.name}/{column}")
        values.append((column, pair))
    return values


def raw_reference_panel(sheet):
    degree = temperature(sheet.name)
    temperature_cell = sheet.cell_value(0, 2).strip()
    require(temperature_cell.endswith("°C") and temperature(temperature_cell) == degree
            and sheet.cell_value(2, 2).strip() == "W" and sheet.cell_value(3, 2).split() == ["r", "F"],
            f"Worksheet identity differs for {sheet.name}")
    group_names = tuple(str(sheet.cell_value(1, col)).strip().casefold() for col in range(sheet.ncols))
    require(group_names[3] in ("ri, n", "refractive index, n"), f"Unknown RI column in {sheet.name}")
    [start_k] = [col for col, title in enumerate(group_names) if title in ("nac, k", "normalized attenuation coefficient, k")]
    n, k = headers(sheet, 3, start_k), headers(sheet, start_k, sheet.ncols)
    require(len(n) == len(k), f"Unequal n and k label column counts in {sheet.name}")
    axis, missing_seen = [], False
    for index in range(4, sheet.nrows):
        hertz = sheet.cell_value(index, 2)
        if hertz == "":
            missing_seen = True
            continue
        require(not missing_seen and isinstance(hertz, float) and hertz > 0.
                and (not axis or axis[-1] < hertz) and sheet.cell_value(index, 1) == len(axis) + 1,
                f"Frequency order or ordinal changed at {sheet.name}/{index}")
        axis.append(hertz)
    require(len(axis) >= 2 and np.isfinite(axis).all(), f"Invalid frequency coordinate in {sheet.name}")
    return {"temperature_c": degree, "n": n, "k": k, "frequency": axis}


def describe_sheets(path, expected):
    reader = verified_xlrd()
    book = reader.open_workbook(str(path), on_demand=True)
    try:
        names = book.sheet_names()
        require(names == [row["sheet"] for row in expected], f"Sheet order changed in {path.name}")
        panels, conflicts = {}, []
        for name, reference in zip(names, expected):
            panel = raw_reference_panel(book.sheet_by_name(name))
            panels[name] = panel
            n, k, axis = (panel[key] for key in ("n", "k", "frequency"))
            k_counts = Counter(pair for _, pair in k)
            k_match = {pair: col for col, pair in k if k_counts[pair] == 1}
            metadata = [{"water": w, "dry_density": d, "ri_column": col, "attenuation_column": k_match.get((w, d))}
                        for col, (w, d) in n]
            require(reference["temperature_c"] == panel["temperature_c"] and reference["first_frequency_row"] == 4
                    and reference["frequency_rows"] == len(axis) and reference["frequency_range_hz"] == [axis[0], axis[-1]]
                    and reference["samples"] == metadata, f"Unreproduced reference fields in {path.name}/{name}")
            for ordinal, ((col_n, label_n), (col_k, label_k)) in enumerate(zip(n, k), 1):
                if label_n != label_k:
                    conflicts.append({"sheet": name, "packing_ordinal": ordinal, "ri_column": col_n,
                                      "attenuation_column": col_k, "n_label": list(label_n), "k_label": list(label_k)})
            book.unload_sheet(name)
    finally:
        book.release_resources()
    return panels, conflicts


def select_temperature_pair(panels):
    warm = [name for name in panels if 5 <= panels[name]["temperature_c"] <= 25]
    cold = [name for name in panels if -20 <= panels[name]["temperature_c"] <= -5]
    tested, passed = [], []
    for first, second in product(warm, cold):
        warm_panel, cold_panel = panels[first], panels[second]
        ww, cw = (tuple(pair for _, pair in item["n"]) for item in (warm_panel, cold_panel))
        wc, cc = Counter(ww), Counter(cw)
        shared = set(label for label in wc if wc[label] == cc[label] == 1)
        w_order, c_order = ([label for label in sequence if label in shared] for sequence in (ww, cw))
        sample_water = [pair[0] for pair in w_order]
        lower, upper = (min(sample_water), max(sample_water)) if sample_water else (None, None)
        reasons = []
        if w_order != c_order:
            reasons.append("shared labels change column order")
        if len(shared) < 4:
            reasons.append("fewer than four uniquely matched preparations")
        if sample_water and (lower > .075 or upper < .20 or upper - lower < .15):
            reasons.append("gravimetric range or near-dry / wetter controls unavailable")
        w_temp, c_temp = warm_panel["temperature_c"], cold_panel["temperature_c"]
        left_freq, right_freq = (item["frequency"] for item in (warm_panel, cold_panel))
        item = {"warm_sheet": first, "cold_sheet": second, "warm_c": w_temp, "cold_c": c_temp,
                "matched_labels": len(shared), "range_of_water": [lower, upper], "order_consistent": w_order == c_order,
                "frequency_overlap_hz": [max(left_freq[0], right_freq[0]), min(left_freq[-1], right_freq[-1])],
                "reasons": reasons}
        tested.append(item)
        if not reasons:
            passed.append(((-len(shared), abs(w_temp - 20) + abs(c_temp + 10), w_temp, c_temp), item, w_order))
    return tested, min(passed, key=lambda row: row[0], default=None)


def band_brackets(axis):
    brackets = []
    for desired in FREQUENCIES_HZ:
        index = bisect_left(axis, desired)
        if index < len(axis) and axis[index] == desired:
            brackets.append([axis[index], axis[index]])
        else:
            require(0 < index < len(axis) and axis[index] - axis[index - 1] <= 50e6,
                    f"Missing admissible {desired / 1e9:g}GHz bracket")
            brackets.append(axis[index - 1:index + 1])
    return brackets


def audit_reference(out):
    originals = release_paths(out)
    canonical = load_json(out / "reference_preview.json")
    require(canonical["acquisition_sha256"] == digest(out / "acquisition.json")
            and canonical["reference_protocol_sha256"] == digest(out / "reference_protocol.md")
            and canonical["xls_reader_sha256"] == WHEEL_DIGEST, "Changed pre-screen sources")
    eligible, all_sites = {}, {}
    for key, path in originals.items():
        if key == "readme.txt":
            continue
        name = key.removesuffix(".xls")
        metadata = canonical["sites"][name]
        panels, conflicts = describe_sheets(path, metadata["sheets"])
        tests, selected = select_temperature_pair(panels)
        require(tests == metadata["tested_temperature_pairs"], f"Temperature-pair audit differs for {name}")
        summary = {"tab_temperatures_c": [item["temperature_c"] for item in panels.values()],
                   "n_k_header_conflicts": conflicts, "selected": None}
        if selected:
            _, choice, fingerprint = selected
            reported = metadata["selected"]
            require(all(reported[key] == value for key, value in choice.items()), f"Wrong selected pair for {name}")
            labels = [(row["water"], row["dry_density"]) for row in reported["preparations"]]
            require(labels == fingerprint, f"Selected loading labels differ at {name}")
            for column_key, sheet_key in (("warm_columns", "warm_sheet"), ("cold_columns", "cold_sheet")):
                panel = panels[choice[sheet_key]]
                n, k = (dict(panel[band]) for band in ("n", "k"))
                for row, label in zip(reported["preparations"], fingerprint):
                    col_n, col_k = row[column_key]
                    require(n[col_n] == label and ((col_k is None and label not in k.values()) or k[col_k] == label),
                            f"Incorrect packing column in {name}/{choice[sheet_key]}")
            w_axis = panels[choice["warm_sheet"]]["frequency"]
            c_axis = panels[choice["cold_sheet"]]["frequency"]
            summary["selected"] = choice | {"same_native_frequency_axis": w_axis == c_axis,
                                            "warm_brackets_hz": band_brackets(w_axis),
                                            "cold_brackets_hz": band_brackets(c_axis)}
            eligible[name] = reported
        else:
            require(metadata["selected"] is None, f"Ineligible workbook {name} was selected")
        all_sites[name] = summary
    require(list(eligible) == canonical["eligible_sources"] and len(eligible) >= 3 and canonical["passed"]
            and sum(row["matched_labels"] for row in eligible.values()) == canonical["paired_preparations"],
            "Reference screen summary differs")
    return all_sites, eligible


def sample_weights(sites):
    counts = Counter(sites)
    return np.array([1. / (len(counts) * counts[key]) for key in sites])


def weighted_median(values, weights):
    order = np.argsort(values, kind="stable")
    index = np.flatnonzero(np.cumsum(weights[order]) >= .5 - 1e-12)[0]
    return float(values[order[index]])


def fit_warm_linear(x, y, weights, query):
    x_center, y_center = (weights @ a for a in (x, y))
    xc = x - x_center
    variance = weights @ xc**2
    slope = max(0., (weights * xc) @ (y - y_center) / variance) if variance else 0.
    return y_center + slope * (query - x_center)


def design_matrix(z, cold=None):
    pieces = [np.ones((len(z), 1)), z]
    if cold is not None:
        indicator = cold[:, None].astype(float)
        pieces.extend((indicator, z * indicator))
    return np.concatenate(pieces, axis=1)


def ridge_predict(train, labels, sites, query, train_cold=None, query_cold=None):
    weights = sample_weights(sites)
    center = weights @ train
    scale = np.sqrt(weights @ ((train - center)**2))
    scale[scale == 0.] = 1.
    inputs = design_matrix((train - center) / scale, train_cold)
    wanted = design_matrix((query - center) / scale, query_cold)
    penalty = np.eye(inputs.shape[1])[1:] * np.sqrt(.10)
    w = np.sqrt(weights)
    expanded = np.concatenate((inputs * w[:, None], penalty), axis=0)
    response = np.r_[labels * w, np.zeros(len(penalty))]
    coeff, *_ = np.linalg.lstsq(expanded, response, rcond=None)
    return wanted @ coeff


def cross_site_predictions(rows):
    x = np.asarray([[row["n_warm"], row["n_cold"]] for row in rows], dtype=float)
    labels = np.asarray([row["water"] for row in rows], dtype=float)
    sites = [row["site"] for row in rows]
    require(x.shape == (len(rows), 2, len(FREQUENCIES_HZ)) and np.isfinite(x).all(), "Unexpected RI observation matrix")
    estimates = {method: np.full((len(rows), 2), np.nan) for method in METHODS}
    for held in dict.fromkeys(sites):
        use = np.array([site != held for site in sites])
        training, incoming = x[use], x[~use]
        train_label = labels[use]
        train_sites = [site for site in sites if site != held]
        pooled = training.reshape(-1, len(FREQUENCIES_HZ))
        targets = incoming.reshape(-1, len(FREQUENCIES_HZ))
        y_pool = np.repeat(train_label, 2)
        sites_pool = [site for site in train_sites for _ in range(2)]
        train_state = np.tile([False, True], len(train_label))
        test_state = np.tile([False, True], len(incoming))
        weights = sample_weights(train_sites)
        estimates["no_rf"][~use] = weighted_median(train_label, weights)
        estimates["state_only"][~use] = estimates["no_rf"][~use]
        estimates["warm_single"][~use] = fit_warm_linear(training[:, 0, 1], train_label, weights, incoming[:, :, 1])
        estimates["warm_multifreq"][~use] = ridge_predict(training[:, 0], train_label, train_sites, targets).reshape(-1, 2)
        for tag, columns in (("single", SINGLE), ("multifreq", MULTI)):
            estimates[f"pooled_{tag}"][~use] = ridge_predict(pooled[:, columns], y_pool, sites_pool,
                                                             targets[:, columns]).reshape(-1, 2)
            estimates[f"state_{tag}"][~use] = ridge_predict(pooled[:, columns], y_pool, sites_pool, targets[:, columns],
                                                            train_state, test_state).reshape(-1, 2)
    require(all(np.isfinite(values).all() for values in estimates.values()), "Nonfinite held-out estimate")
    return [{method: values[i].tolist() for method, values in estimates.items()} for i in range(len(rows))]


def frequency_choices(axis):
    cells = []
    for frequency in FREQUENCIES_HZ:
        index = bisect_left(axis, frequency)
        if index < len(axis) and axis[index] == frequency:
            cells.append({"low_row": 4 + index, "high_row": 4 + index, "fraction": 0.})
            continue
        require(0 < index < len(axis) and axis[index] - axis[index - 1] <= 50e6,
                f"No admissible bracket for {frequency:g}Hz")
        fraction = (frequency - axis[index - 1]) / (axis[index] - axis[index - 1])
        cells.append({"low_row": 3 + index, "high_row": 4 + index, "fraction": fraction})
    return cells


def audit_freeze(out):
    lock = out / "freeze.json"
    require(digest(lock) == FREEZE_DIGEST, "Unexpected R53 freeze")
    expected = load_json(lock)
    for name, hashed in expected.items():
        path = ROOT / name
        require(path.is_file() and digest(path) == hashed, f"Frozen source changed: {name}")
    return len(expected)


def reconstruct_observations(out, eligible):
    plan = load_json(out / "cell_plan.json")
    require(plan["frequencies_hz"] == list(FREQUENCIES_HZ) and list(plan["sites"]) == list(eligible),
            "Frozen frequency or soil source plan differs")
    receipt = load_json(out / "acquisition.json")
    reader = verified_xlrd()
    rows, dropped, counts = [], [], {}
    for site, pair in eligible.items():
        key = f"{site}.xls"
        with reader.open_workbook(str(ROOT / receipt["files"][key]["path"]), on_demand=True) as book:
            sheets = {state: book.sheet_by_name(pair[f"{state}_sheet"]) for state in ("warm", "cold")}
            panels = {state: raw_reference_panel(sheet) for state, sheet in sheets.items()}
            cells = {state: frequency_choices(panel["frequency"]) for state, panel in panels.items()}
            expected = {"workbook": key, "frequency_cells": cells, "preparations": pair["preparations"]}
            for state in sheets:
                expected[f"{state}_sheet"] = sheets[state].name
                expected[f"{state}_c"] = panels[state]["temperature_c"]
            require(expected == plan["sites"][site], f"Fixed cell plan differs for {site}")
            column_by_label = {state: {label: col for col, label in panel["n"]}
                               for state, panel in panels.items()}
            counts[site] = {"raw_ri_cells": 0, "interpolated_bands": 0}
            for sample in pair["preparations"]:
                label = (sample["water"], sample["dry_density"])
                row = {"site": site, "water": label[0], "dry_density": label[1],
                       "warm_c": expected["warm_c"], "cold_c": expected["cold_c"]}
                missing = []
                for state, sheet in sheets.items():
                    column = column_by_label[state][label]
                    require(column == sample[f"{state}_columns"][0], f"RI packing index differs for {site}")
                    band = []
                    for bracket in cells[state]:
                        low, high, fraction = bracket["low_row"], bracket["high_row"], bracket["fraction"]
                        lookup = [low] if low == high else [low, high]
                        raw = [sheet.cell_value(index, column) for index in lookup]
                        counts[site]["raw_ri_cells"] += len(raw)
                        if not all(type(value) is float and np.isfinite(value) for value in raw):
                            break
                        band.append(raw[0] if low == high else (1. - fraction) * raw[0] + fraction * raw[1])
                    if len(band) == len(FREQUENCIES_HZ):
                        row[f"n_{state}"] = band
                        counts[site]["interpolated_bands"] += len(band)
                    else:
                        missing.append(f"n_{state}")
                if missing:
                    dropped.append({key: value for key, value in row.items() if key not in ("n_warm", "n_cold")}
                                   | {"missing": missing})
                else:
                    rows.append(row)
    return {"dropped": dropped, "rows": rows}, counts


def evaluate_site(rows, predictions):
    label = np.array([row["water"] for row in rows])
    estimate = {method: np.array([row[method] for row in predictions]) for method in METHODS}
    wet, dry = label >= .20, label <= .075
    w_delta = estimate["warm_single"][:, 1] - estimate["warm_single"][:, 0]
    mismatch = ~np.eye(len(rows), dtype=bool)
    methods = {}
    for method, point in estimate.items():
        ordinary = point - label[:, None]
        swapped = abs(point[:, None, :] - label[None, :, None])[mismatch]
        methods[method] = {"mae": abs(ordinary).mean(axis=0).tolist(), "bias": ordinary.mean(axis=0).tolist(),
                           "mispaired_mae": swapped.mean(axis=0).tolist()}
    wet_center, dry_center = float(np.median(w_delta[wet])), float(np.median(w_delta[dry]))
    shift = {"pairs": len(rows), "dry": int(dry.sum()), "wet": int(wet.sum()),
             "wet_delta_median": wet_center, "dry_delta_median": dry_center,
             "dry_abs_delta_median": float(np.median(abs(w_delta[dry]))), "wet_minus_dry": wet_center - dry_center}
    return methods, shift


def summarize(rows, predictions):
    sites = list(dict.fromkeys(row["site"] for row in rows))
    by_site, shifts = {}, {}
    for site in sites:
        ids = [index for index, row in enumerate(rows) if row["site"] == site]
        by_site[site], shifts[site] = evaluate_site([rows[i] for i in ids], [predictions[i] for i in ids])
    macro = {method: {metric: np.mean([by_site[site][method][metric] for site in sites], axis=0).tolist()
                      for metric in ("mae", "bias", "mispaired_mae")} for method in METHODS}
    shift_metrics = ("wet_delta_median", "dry_delta_median", "dry_abs_delta_median", "wet_minus_dry")

    def aggregate_shift(exclude=None):
        return {metric: sum(shifts[site][metric] for site in sites if site != exclude)
                / (len(sites) - int(exclude is not None)) for metric in shift_metrics}

    overall = aggregate_shift()
    warm_raw, cold_raw = macro["warm_single"]["mae"]
    warm_constant, cold_constant = macro["no_rf"]["mae"]
    warm_checks = {"absolute": warm_raw <= .08, "over_no_rf": warm_constant - warm_raw >= .015}
    shift_checks = {"wet_decrease": overall["wet_delta_median"] <= -.05,
                    "wet_minus_dry": overall["wet_minus_dry"] <= -.04,
                    "dry_small": overall["dry_abs_delta_median"] <= .025,
                    "all_sources_negative": max(site["wet_minus_dry"] for site in shifts.values()) < 0.}
    corrections = {}
    for bands in ("single", "multifreq"):
        conditioned, pooled = f"state_{bands}", f"pooled_{bands}"
        warm, cold = macro[conditioned]["mae"]
        wins = sum(metrics[conditioned]["mae"][1] < metrics[pooled]["mae"][1] for metrics in by_site.values())
        checks = {"cold_absolute": cold <= .08, "over_warm_base": cold_raw - cold >= .02,
                  "over_pooled_rf": macro[pooled]["mae"][1] - cold >= .015,
                  "over_no_rf": cold_constant - cold >= .015, "warm_retained": warm - warm_raw <= .015,
                  "over_mispaired": macro[conditioned]["mispaired_mae"][1] - cold >= .015,
                  "cold_winning_sites": wins >= 2}
        corrections[bands] = {"checks": checks, "winning_sites": wins, "passed": all(checks.values())}
    extra = macro["state_single"]["mae"][1] - macro["state_multifreq"]["mae"][1]
    return {"scored": True, "retained_sources": sites, "retained_preparations": len(rows),
            "by_site": by_site, "macro": macro, "paired_shift_by_site": shifts, "paired_shift": overall,
            "paired_shift_leave_site_out": {site: aggregate_shift(exclude=site) for site in sites},
            "warm_baseline": {"checks": warm_checks, "passed": all(warm_checks.values())},
            "wet_specific_shift": {"checks": shift_checks, "passed": all(warm_checks.values()) and all(shift_checks.values())},
            "state_correction": corrections, "extra_multifrequency_cold_mae_gain": extra,
            "multifrequency_gain_passed": extra >= .01 and corrections["multifreq"]["passed"],
            "warm_copy_cold_mae": macro["warm_single"]["mae"][0]}


def compare_tree(independent, archived, name):
    if isinstance(independent, dict):
        require(isinstance(archived, dict) and set(independent) == set(archived), f"Fields differ at {name}")
        for field, value in independent.items():
            compare_tree(value, archived[field], f"{name}/{field}")
    elif isinstance(independent, list):
        require(isinstance(archived, list) and len(independent) == len(archived), f"List length differs at {name}")
        for index, (value, saved) in enumerate(zip(independent, archived)):
            compare_tree(value, saved, f"{name}/{index}")
    elif isinstance(independent, Real) and not isinstance(independent, (bool, int)):
        assert_allclose(independent, archived, rtol=0., atol=TOLERANCE, equal_nan=False, err_msg=name)
    else:
        require(independent == archived and type(independent) is type(archived), f"Value differs at {name}")


def audit(out=OUTPUT):
    frozen_inputs = audit_freeze(out)
    reference, eligible = audit_reference(out)
    observations, raw_counts = reconstruct_observations(out, eligible)
    compare_tree(observations, load_json(out / "observations.json"), "observations")
    retained = []
    for site in eligible:
        water = [row["water"] for row in observations["rows"] if row["site"] == site]
        if len(water) >= 4 and min(water) <= .075 and max(water) >= .20 and max(water) - min(water) >= .15:
            retained.append(site)
    require(len(retained) >= 3, "No eligible three-source measured audit")
    rows = [row for row in observations["rows"] if row["site"] in retained]
    predictions = cross_site_predictions(rows)
    trials = [row | {"predictions": point} for row, point in zip(rows, predictions)]
    compare_tree({"rows": trials}, load_json(out / "trials.json"), "trials")
    result = summarize(rows, predictions)
    compare_tree(result, load_json(out / "results.json"), "results")
    require(result["macro"]["no_rf"] == result["macro"]["state_only"], "No-RF paired-state null differs")
    return {"verified": True, "freeze_sha256": FREEZE_DIGEST, "frozen_inputs": frozen_inputs,
            "compared_artifact_sha256": {name: digest(out / name)
                                         for name in ("observations.json", "trials.json", "results.json")},
            "absolute_numeric_tolerance": TOLERANCE, "reference_by_site": reference, "checked_ri_by_site": raw_counts,
            "paired_observations_checked": len(observations["rows"]), "dropped_pairs": observations["dropped"],
            "held_predictions_checked": len(rows) * 2 * len(METHODS), "independent_summary": result}


def main():
    payload = audit()
    destination = OUTPUT / "audit.json"
    destination.write_bytes((json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
    print(json.dumps({"verified": payload["verified"], "audit_sha256": digest(destination),
                      "paired_observations": payload["paired_observations_checked"],
                      "held_predictions": payload["held_predictions_checked"]}))


if __name__ == "__main__":
    main()
