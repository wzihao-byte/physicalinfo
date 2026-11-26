"""Test readout of terminal gravimetric water under a paired temperature change."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import ddoas_reference as reference


OUT = reference.OUT
FREQUENCIES_HZ = (0.4e9, 1.4e9, 3.5e9, 8.e9)
SOURCES = (Path("rfread/ddoas.py"), Path("rfread/ddoas_reference.py"), Path("rfread/ddoas_acquire.py"), reference.WHEEL)
RIDGE_PENALTY = .10


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def frequency_cell(panel, frequency_hz):
    axis = panel.frequencies_hz
    above = int(np.searchsorted(axis, frequency_hz))
    if above < len(axis) and axis[above] == frequency_hz:
        row = panel.first_frequency_row + above
        return {"low_row": row, "high_row": row, "fraction": 0.}
    below = above - 1
    if below < 0 or above == len(axis) or axis[above] - axis[below] > 50.e6:
        raise ValueError(f"Frequency {frequency_hz} Hz unavailable with ≤50MHz bracket in {panel.name}")
    return {"low_row": panel.first_frequency_row + below, "high_row": panel.first_frequency_row + above,
            "fraction": (frequency_hz - axis[below]) / (axis[above] - axis[below])}


def make_plan(out):
    preview = read(out / "reference_preview.json")
    if not preview["passed"] or preview["acquisition_sha256"] != reference.sha256(out / "acquisition.json"):
        raise ValueError("The independent R53 reference screen failed or changed")
    source_cells = {}
    reader = reference.workbook_reader()
    for key, path in reference.workbook_paths(out):
        site = key.removesuffix(".xls")
        chosen = preview["sites"][site]["selected"]
        if chosen is None:
            continue
        with reader.open_workbook(path, on_demand=True) as book:
            selections = {}
            for state in ("warm", "cold"):
                panel = reference.read_panel(book.sheet_by_name(chosen[f"{state}_sheet"]))
                selections[state] = [frequency_cell(panel, frequency) for frequency in FREQUENCIES_HZ]
        source_cells[site] = {"workbook": key, "warm_sheet": chosen["warm_sheet"], "cold_sheet": chosen["cold_sheet"],
                              "warm_c": chosen["warm_c"], "cold_c": chosen["cold_c"], "frequency_cells": selections,
                              "preparations": chosen["preparations"]}
    return {"frequencies_hz": list(FREQUENCIES_HZ), "sites": source_cells}


def freeze(out, create=False):
    plan_path = out / "cell_plan.json"
    if create:
        plan = make_plan(out)
        if plan_path.exists() and read(plan_path) != plan:
            raise ValueError("Reproduced R53 plan differs from the existing plan")
        write(plan_path, plan)
    paths = (*SOURCES, *(out / name for name in ("acquisition.json", "reference_protocol.md", "reference_preview.json",
                                                "selection.md", "protocol.md", "cell_plan.json")))
    expected = {p.as_posix(): reference.sha256(p) for p in paths}
    freeze_path = out / "freeze.json"
    if freeze_path.exists():
        if read(freeze_path) != expected:
            raise ValueError("R53 frozen sources, plan, or evidence changed")
    elif create:
        write(freeze_path, expected)
    else:
        raise ValueError("Freeze the R53 plan and scoring before extracting RI measurements")
    return read(plan_path)


def read_frequencies(sheet, cells, column):
    values = []
    for choice in cells:
        low = sheet.cell_value(choice["low_row"], column)
        high = sheet.cell_value(choice["high_row"], column)
        if type(low) is not float or type(high) is not float or not np.isfinite([low, high]).all():
            return None
        values.append(float(low + choice["fraction"] * (high - low)))
    return values


def read_observations(out, plan):
    reader = reference.workbook_reader()
    by_key = dict(reference.workbook_paths(out))
    rows, dropped = [], []
    for site, panel in plan["sites"].items():
        with reader.open_workbook(by_key[panel["workbook"]], on_demand=True) as book:
            sheets = {state: book.sheet_by_name(panel[f"{state}_sheet"]) for state in ("warm", "cold")}
            for sample in panel["preparations"]:
                context = {"site": site, "water": sample["water"], "dry_density": sample["dry_density"],
                           "warm_c": panel["warm_c"], "cold_c": panel["cold_c"]}
                pair = {f"n_{state}": read_frequencies(sheet, panel["frequency_cells"][state], sample[f"{state}_columns"][0])
                        for state, sheet in sheets.items()}
                if None in pair.values():
                    dropped.append(context | {"missing": [state for state, value in pair.items() if value is None]})
                else:
                    rows.append(context | pair)
    write(out / "observations.json", {"dropped": dropped, "rows": rows})
    return rows


def source_weights(sources):
    _, inverse, count = np.unique(sources, return_inverse=True, return_counts=True)
    return 1. / (count[inverse] * len(count))


def weighted_median(y, weights):
    order = np.argsort(y, kind="stable")
    return float(y[order[np.searchsorted(np.cumsum(weights[order]), .5 - 1.e-12)]])


def fit_line(x, y, weights, evaluation):
    mean_x, mean_y = np.average(x, weights=weights), np.average(y, weights=weights)
    dx = x - mean_x
    variance = np.average(dx ** 2, weights=weights)
    slope = max(0., np.average(dx * (y - mean_y), weights=weights) / variance) if variance > 0. else 0.
    return mean_y + slope * (evaluation - mean_x)


def ridge_predict(fit, y, weights, evaluate, state=False):
    dimensions = fit.shape[-1]
    fit_periods = fit.shape[1]
    flat = fit.reshape(-1, dimensions)
    targets = np.repeat(y, fit_periods)
    weights = np.repeat(weights / fit_periods, fit_periods)
    center = np.average(flat, axis=0, weights=weights)
    scale = np.sqrt(np.average((flat - center)**2, axis=0, weights=weights))
    scale = np.where(scale > 0., scale, 1.)

    def design(x):
        standardized = (x.reshape(-1, dimensions) - center) / scale
        fields = [np.ones((len(standardized), 1)), standardized]
        if state:
            amp = np.tile([0., 1.], len(x))[:, None]
            fields.extend((amp, amp * standardized))
        return np.concatenate(fields, axis=1)

    x = design(fit)
    penalty = RIDGE_PENALTY * np.eye(x.shape[1])
    penalty[0, 0] = 0.
    beta = np.linalg.solve(x.T @ (weights[:, None] * x) + penalty, x.T @ (weights * targets))
    return (design(evaluate) @ beta).reshape(evaluate.shape[:2])


def fold_predictions(rows):
    sources = np.array([row["site"] for row in rows])
    y = np.array([row["water"] for row in rows])
    features = np.array([[row["n_warm"], row["n_cold"]] for row in rows])
    predictions = [None] * len(rows)
    for site in dict.fromkeys(sources):
        train = sources != site
        test = ~train
        w = source_weights(sources[train])
        training, evaluation = features[train], features[test]
        single = slice(1, 2)
        multi = slice(None)
        common = np.full((test.sum(), 2), weighted_median(y[train], w))
        models = {"no_rf": common, "state_only": common,
                  "warm_single": fit_line(training[:, 0, 1], y[train], w, evaluation[:, :, 1]),
                  "warm_multifreq": ridge_predict(training[:, :1], y[train], w, evaluation)}
        for name, band in (("single", single), ("multifreq", multi)):
            models[f"pooled_{name}"] = ridge_predict(training[:, :, band], y[train], w, evaluation[:, :, band])
            models[f"state_{name}"] = ridge_predict(training[:, :, band], y[train], w, evaluation[:, :, band], state=True)
        for j, row_id in enumerate(np.flatnonzero(test)):
            predictions[row_id] = rows[row_id] | {"predictions": {name: value[j].tolist() for name, value in models.items()}}
    return predictions


def assess(rows):
    sites = list(dict.fromkeys(row["site"] for row in rows))
    methods = list(rows[0]["predictions"])
    by_site, shifts = {}, {}
    for site in sites:
        cases = [row for row in rows if row["site"] == site]
        y = np.array([row["water"] for row in cases])
        mask = ~np.eye(len(cases), dtype=bool)
        by_site[site] = {}
        for name in methods:
            pred = np.array([row["predictions"][name] for row in cases])
            error = pred - y[:, None]
            by_site[site][name] = {"mae": np.mean(abs(error), axis=0).tolist(), "bias": np.mean(error, axis=0).tolist(),
                                   "mispaired_mae": np.mean(abs(pred[:, None, :] - y[None, :, None])[mask], axis=0).tolist()}
        base = np.array([row["predictions"]["warm_single"] for row in cases])
        delta = base[:, 1] - base[:, 0]
        wet, dry = delta[y >= .20], delta[y <= .075]
        shifts[site] = {"pairs": len(cases), "wet": int(len(wet)), "dry": int(len(dry)),
                        "wet_delta_median": float(np.median(wet)), "dry_delta_median": float(np.median(dry)),
                        "dry_abs_delta_median": float(np.median(abs(dry))),
                        "wet_minus_dry": float(np.median(wet) - np.median(dry))}
    macro = {name: {metric: np.mean([by_site[site][name][metric] for site in sites], axis=0).tolist()
                    for metric in ("mae", "bias", "mispaired_mae")} for name in methods}
    shift_fields = ("wet_delta_median", "dry_delta_median", "dry_abs_delta_median", "wet_minus_dry")

    def average_shift(keep):
        return {field: float(np.mean([shifts[site][field] for site in keep])) for field in shift_fields}

    overall = average_shift(sites)
    warm_base = macro["warm_single"]["mae"]
    no_rf = macro["no_rf"]["mae"]
    warm_checks = {"absolute": warm_base[0] <= .08, "over_no_rf": no_rf[0] - warm_base[0] >= .015}
    shift_checks = {"wet_decrease": overall["wet_delta_median"] <= -.05,
                    "wet_minus_dry": overall["wet_minus_dry"] <= -.04, "dry_small": overall["dry_abs_delta_median"] <= .025,
                    "all_sources_negative": all(shifts[site]["wet_minus_dry"] < 0. for site in sites)}
    correction = {}
    for method in ("single", "multifreq"):
        state, pooled = f"state_{method}", f"pooled_{method}"
        warm, cold = macro[state]["mae"]
        wins = sum(by_site[site][state]["mae"][1] < by_site[site][pooled]["mae"][1] for site in sites)
        checks = {"cold_absolute": cold <= .08, "over_warm_base": warm_base[1] - cold >= .02,
                  "over_pooled_rf": macro[pooled]["mae"][1] - cold >= .015, "over_no_rf": no_rf[1] - cold >= .015,
                  "over_mispaired": macro[state]["mispaired_mae"][1] - cold >= .015,
                  "cold_winning_sites": wins >= 2, "warm_retained": warm - warm_base[0] <= .015}
        correction[method] = {"checks": checks, "passed": all(checks.values()), "winning_sites": wins}
    extra = macro["state_single"]["mae"][1] - macro["state_multifreq"]["mae"][1]
    return {"scored": True, "by_site": by_site, "macro": macro, "paired_shift_by_site": shifts, "paired_shift": overall,
            "paired_shift_leave_site_out": {site: average_shift([other for other in sites if other != site]) for site in sites},
            "warm_baseline": {"checks": warm_checks, "passed": all(warm_checks.values())},
            "wet_specific_shift": {"checks": shift_checks, "passed": all(warm_checks.values()) and all(shift_checks.values())},
            "state_correction": correction, "extra_multifrequency_cold_mae_gain": extra,
            "multifrequency_gain_passed": extra >= .01 and correction["multifreq"]["passed"],
            "warm_copy_cold_mae": warm_base[0]}


def score(out):
    plan = freeze(out)
    rows = read_observations(out, plan)
    eligible = []
    for site in plan["sites"]:
        y = [row["water"] for row in rows if row["site"] == site]
        if len(y) >= 4 and min(y) <= .075 and max(y) >= .20 and max(y) - min(y) >= .15:
            eligible.append(site)
    if len(eligible) < 3:
        result = {"scored": False, "reason": "Fewer than three eligible soil sources after frequency-cell QC", "eligible": eligible}
    else:
        predictions = fold_predictions([row for row in rows if row["site"] in eligible])
        write(out / "trials.json", {"rows": predictions})
        result = assess(predictions) | {"retained_sources": eligible, "retained_preparations": len(predictions)}
    write(out / "results.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("freeze", "score"), required=True)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(OUT, create=True)
        print(json.dumps({"freeze_sha256": reference.sha256(OUT / "freeze.json")}))
    else:
        print(json.dumps({key: value for key, value in score(OUT).items()
                          if key in ("scored", "warm_baseline", "wet_specific_shift", "state_correction")}))


if __name__ == "__main__":
    main()
