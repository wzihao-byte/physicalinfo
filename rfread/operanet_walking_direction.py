"""Read walking depth direction from signed passive-radar Doppler moments."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .operanet_observations import FREQ_HZ, ROUND as PRIOR, pwr_signals, read_mat, sha256_file

OUT = PRIOR.parent / "23"


def displacement(depth, width, minimum):
    endpoints = [edge[np.isfinite(edge)] for edge in (depth[:width], depth[-width:])]
    if min(map(len, endpoints)) < minimum:
        return np.nan
    return endpoints[1].mean() - endpoints[0].mean()


def extract(raw, audit, counts, axis):
    exp = audit["experiment"]
    path = Path(audit["paths"]["pwr"])
    if sha256_file(path) != audit["source_sha256"]["pwr"]:
        raise ValueError(f"Changed raw PWR for {exp}")
    cells, names, meta = read_mat(path, "PWR", exp)
    amplitude, _ = pwr_signals(cells, names)
    rows = np.flatnonzero(raw["experiment"] == exp)
    times = raw["time_s"][rows]
    np.testing.assert_allclose(times, (meta["time_ms"] - meta["time_ms"][0]) / 1000)
    np.testing.assert_array_equal(raw["activity"][rows], meta["activity"])
    band = (abs(FREQ_HZ) >= 5) & (abs(FREQ_HZ) <= 60)
    mag = amplitude[:, :, band]
    power = mag**2
    with np.errstate(invalid="ignore", divide="ignore"):
        weights = power / power.sum(-1, keepdims=True)
    weights[(mag < 0).any(-1)] = np.nan
    freq = FREQ_HZ[band]
    signed, folded = weights @ freq, weights @ abs(freq)
    depth = raw["markers1"][rows, :, axis].mean(axis=1)
    walk = meta["activity"] == "walk"
    dt = np.diff(times)
    cuts = (walk[1:] != walk[:-1]) | (dt <= 0) | (dt > .2 + 1e-10)
    events = []
    for run in np.split(np.arange(len(rows)), np.where(cuts)[0] + 1):
        if not walk[run[0]]:
            continue
        for start in range(0, len(run) - 19, 20):
            win = run[start:start + 20]
            counts["candidate"] += 1
            if not 1.7-1e-10 <= np.ptp(times[win]) <= 2.1+1e-10:
                counts["duration"] += 1
                continue
            delta = displacement(depth[win], 5, 4)
            if not np.isfinite(delta):
                counts["missing_reference"] += 1
                continue
            if abs(delta) < .25:
                counts["below_displacement"] += 1
                continue
            features = np.r_[signed[win].mean(0), folded[win].mean(0)]
            if not np.isfinite(features).all():
                counts["invalid_rf"] += 1
                continue
            events.append([exp, meta["person"], times[win[0]], delta,
                           displacement(depth[win], 3, 2), *features])
    return events


def fit(x, y, people):
    groups, inv, n = np.unique(np.column_stack((people, y)), axis=0, return_inverse=True,
                               return_counts=True)
    w = 1 / (len(groups) * n[inv])
    center = w @ x
    scale = np.sqrt(w @ ((x-center)**2))
    z = (x-center) / scale
    coef = np.linalg.solve(z.T @ (w[:, None]*z) + .01*np.eye(x.shape[1]), z.T @ (w*y))
    return center, scale, coef, w @ y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizontal", action="store_true")
    horizontal = parser.parse_args().horizontal
    prefix = "horizontal_" if horizontal else ""
    axis = 0 if horizontal else 2
    addendum = sha256_file(OUT / "axis_addendum.md") if horizontal else None
    if horizontal and addendum != (OUT / "axis_addendum.sha256").read_text().strip():
        raise ValueError("Coordinate correction digest mismatch")
    protocol = sha256_file(OUT / "protocol.md")
    if protocol != (OUT / "protocol.sha256").read_text().strip():
        raise ValueError("Protocol digest mismatch")
    cache = PRIOR / "observations.npz"
    cache_hash = sha256_file(cache)
    if cache_hash != json.loads((PRIOR / "results.json").read_text())["observations_sha256"]:
        raise ValueError("Cache digest mismatch")
    with np.load(cache) as archive:
        raw = {k: archive[k] for k in ("time_s", "markers1", "experiment", "activity")}
    audits = json.loads((PRIOR / "observations_qa.json").read_text())["experiments"]
    counts = Counter()
    events = np.array([e for a in audits if a["room"] == 2 for e in extract(raw, a, counts, axis)])
    person, y = events[:, 1].astype(int), np.sign(events[:, 3])
    eligible = [p for p in np.unique(person) if min(np.sum((person == p) & (y == s))
                for s in (-1, 1)) >= 5]
    methods = ["signed", "folded", "swap", "masked", "reverse"]
    pred = {m: np.full(len(y), np.nan) for m in methods}
    scores, models = [], []
    for p in (eligible if len(eligible) >= 4 else []):
        test = person == p
        train = np.isin(person, eligible) & ~test
        fold = {"test": int(p), "train": np.unique(person[train]).tolist()}
        for method, x in (("signed", events[:, 5:8]), ("folded", events[:, 8:11])):
            center, scale, coef, bias = fit(x[train], y[train], person[train])
            fold[method] = [center.tolist(), scale.tolist(), coef.tolist(), float(bias)]
            def decide(values):
                return np.where(((values-center)/scale) @ coef + bias >= 0, 1, -1)
            pred[method][test] = decide(x[test])
            if method == "signed":
                pred["reverse"][test] = decide(-x[test])
                pred["masked"][test] = decide(center)
                for exp in np.unique(events[test, 0]):
                    sel = test & (events[:, 0] == exp)
                    pred["swap"][sel] = np.roll(pred[method][sel], sel.sum()//2)
        models.append(fold)
        row = {"person": int(p), "decrease": int(sum(test & (y < 0))), "increase": int(sum(test & (y > 0)))}
        for m in methods:
            row[m] = np.mean([np.mean(pred[m][test & (y == s)] == s) for s in (-1, 1)])
        scores.append(row)
    metrics = {}
    if scores:
        draws = np.random.default_rng(23001).integers(len(scores), size=(10000, len(scores)))
        def interval(values):
            x = np.asarray(values)
            return [x.mean(), *np.quantile(x[draws].mean(1), [.025, .975])]
        metrics = {m: interval([r[m] for r in scores]) for m in methods}
        for m in ("folded", "swap", "masked"):
            metrics["gain_"+m] = interval([r["signed"]-r[m] for r in scores])
    check = np.isfinite(events[:, 4])
    agreement = float(np.mean(np.sign(events[check, 4]) == y[check])) if check.any() else None
    coverage = [{"person": a["person"], "experiment": a["experiment"],
                 "decrease": int(sum((events[:, 0] == a["experiment"]) & (y < 0))),
                 "increase": int(sum((events[:, 0] == a["experiment"]) & (y > 0)))}
                for a in audits if a["room"] == 2]
    report = dict(protocol_sha256=protocol, axis_addendum_sha256=addendum, axis_index=axis, cache_sha256=cache_hash, counts=counts,
                  endpoint_checked=int(check.sum()), endpoint_agreement=agreement,
                  coverage=coverage, eligible_people=list(map(int, eligible)), metrics=metrics, people=scores, models=models,
                  passed=bool(len(scores) >= 4 and agreement >= .95 and metrics["signed"][1] > .5
                              and min(metrics["gain_"+m][1] for m in ("folded", "swap")) > 0))
    with (OUT/(prefix+"windows.csv")).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "person", "start_s", "axis_displacement_m", "axis_displacement_3_m",
                         "signed1", "signed2", "signed3", "folded1", "folded2", "folded3", *methods])
        for row in np.column_stack((events, *pred.values())):
            writer.writerow([v if np.isfinite(v) else "" for v in row])
    (OUT/(prefix+"results.json")).write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k != "models"}, indent=2))


if __name__ == "__main__":
    main()
