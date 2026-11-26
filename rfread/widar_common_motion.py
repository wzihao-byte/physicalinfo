"""Test what three-open-link prediction adds to a single simultaneous mean trace."""
import argparse
import json
from pathlib import Path

import numpy as np

from .widar_draw_rooms import FROZEN_SHA, SNAPSHOT, cluster_plan, subset
from .widar_fixed_term import RESULTS, digest, write_json
from .widar_latent_traces import lookup, read_cohort


ROUND = RESULTS / "19"
OLD = RESULTS / "18"
METHODS = ("full", "raw_mean", "scaled_mean", "fitted_mean", "projected")
PEOPLE = (7, 8, 9)


def fit_baseline(band, state):
    source = [read_cohort(path, 4, band, eligible_windows=5) for path in
              (RESULTS / "06" / "observations.npz", RESULTS / "07" / "confirmation.npz")]
    ids, x, keys, people = (np.concatenate([d[k] for d in source]) for k in ("ids", "trace", "keys", "person"))
    np.testing.assert_array_equal(ids, state["source_ids"])
    np.testing.assert_array_equal(np.unique(people), [1, 2, 3, 4, 6])
    templates = {tuple(v["key"]): np.array(v["value"]) for v in state["templates"]}
    residual = x - lookup(templates, keys)
    scale = residual.std(axis=(0, 2))
    if (scale <= 0).any():
        raise ValueError("Invalid source receiver scale.")
    fitted = []
    for layout in state["layouts"]:
        o, h = layout["opened"], layout["held"]
        q = (residual[:, o] / scale[o, None]).mean(axis=1)
        if np.mean(q**2) <= 0:
            raise ValueError("Degenerate common trace in the source layout.")
        beta = (residual[:, h] * q[:, None]).mean(axis=(0, 2)) / np.mean(q**2)
        fitted.append({**layout, "common_beta_hz": beta.tolist()})
    return {"source_ids": ids.tolist(), "source_sd_hz": scale.tolist(), "layouts": fitted}


def predictions(x, scale, layout):
    o, h = layout["opened"], layout["held"]
    observed = x[:, o]
    q = (observed / scale[o, None]).mean(axis=1, keepdims=True)
    k = np.asarray(layout["ppca_hz_map"])
    return {"full": k @ observed, "raw_mean": np.broadcast_to(observed.mean(axis=1, keepdims=True), observed.shape),
            "scaled_mean": scale[h, None] * q, "fitted_mean": np.array(layout["common_beta_hz"])[:, None] * q,
            "projected": k @ (scale[o, None] * q)}


def group_average(data, values):
    return np.mean([values[data["person"] == p].mean(axis=0) for p in PEOPLE], axis=0)


def event_metrics(data, params):
    if set(params["source_ids"]) & set(data["ids"]):
        raise ValueError("Target events overlap source.")
    swap = data["swap"]
    for key in ("keys", "person", "session", "gesture"):
        np.testing.assert_array_equal(data[key], data[key][swap])
    assert np.all(data["repetition"] != data["repetition"][swap])
    scale = np.asarray(params["source_sd_hz"])
    metrics, layouts = {}, []
    for layout in params["layouts"]:
        trace, h = data["trace"], layout["held"]
        y = trace[:, h]
        pred = predictions(trace, scale, layout)
        masked = trace.copy()
        masked[:, h] = np.nan
        blind = predictions(masked, scale, layout)
        for name in METHODS:
            np.testing.assert_array_equal(pred[name], blind[name])
            np.testing.assert_allclose(pred[name].mean(axis=-1), 0, atol=1e-10)
        pred["zero"] = np.zeros_like(y)
        error = {k: (y-v)**2 for k, v in pred.items()}
        avg = lambda a: a.mean(axis=(1, 2))
        worst = {k: np.sqrt(v.mean(axis=-1)).max(axis=1) for k, v in error.items()}
        current = {}
        for name, v in pred.items():
            current["mse_" + name] = avg(error[name])
            current["worst_" + name] = worst[name]
            if name == "zero":
                continue
            current[name + "_energy"] = avg(v**2)
            current[name + "_twice_alignment"] = avg(2*y*v)
            current[name + "_vs_zero"] = avg(error["zero"] - error[name])
            current["worst_" + name + "_vs_zero"] = worst["zero"] - worst[name]
            current[name + "_vs_swap"] = avg((y-v[swap])**2 - error[name])
            current[name + "_vs_shift"] = avg((y-np.roll(v, 2, axis=-1))**2 - error[name])
            np.testing.assert_allclose(current[name + "_twice_alignment"] - current[name + "_energy"],
                                       current[name + "_vs_zero"], atol=1e-10)
        for name in METHODS[1:]:
            current["full_vs_" + name] = avg(error[name] - error["full"])
        delta = pred["full"] - pred["projected"]
        current["contrast_energy"] = avg(delta**2)
        current["contrast_twice_alignment"] = avg(2*(y-pred["projected"])*delta)
        np.testing.assert_allclose(current["contrast_twice_alignment"] - current["contrast_energy"],
                                   current["full_vs_projected"], atol=1e-10)
        for key, v in current.items():
            metrics.setdefault(key, []).append(v)
        layouts.append({"open_rx": [j+1 for j in layout["opened"]], "held_rx": [j+1 for j in h],
                        "full_vs_fitted_mean_by_hidden_hz2": group_average(
                            data, (error["fitted_mean"] - error["full"]).mean(axis=-1)).tolist()})
    return {k: np.mean(v, axis=0) for k, v in metrics.items()}, layouts


def summarize(data, metrics, seed, repetitions):
    names = list(metrics)
    values = np.column_stack([metrics[k] for k in names])
    plan = cluster_plan(data, seed, repetitions)
    points, runs = {}, {}
    for p, (pairs, draws) in plan.items():
        group = values[pairs].mean(axis=1)
        n = len(group)
        counts = np.column_stack([(draws == i).sum(axis=1) for i in range(n)])
        points[p] = group.mean(axis=0)
        runs[p] = counts @ group / n
    center = np.mean(list(points.values()), axis=0)
    bounds = np.quantile(np.mean(list(runs.values()), axis=0), [.025, .975], axis=0)
    per_person_bounds = {p: np.quantile(v, [.025, .975], axis=0) for p, v in runs.items()}
    return {k: {"estimate": float(center[i]), "conditional_ci95": bounds[:, i].tolist(),
                "by_person": {p: float(v[i]) for p, v in points.items()},
                "by_person_ci95": {p: v[:, i].tolist() for p, v in per_person_bounds.items()}}
            for i, k in enumerate(names)}


def score(data, params, seed, repetitions):
    metrics, layouts = event_metrics(data, params)
    summary = summarize(data, metrics, seed, repetitions)
    lower = lambda k: summary[k]["conditional_ci95"][0] > 0
    each = lambda k: min(summary[k]["by_person"].values()) > 0
    additional = (lower("full_vs_fitted_mean") and each("full_vs_fitted_mean") and
                  lower("full_vs_zero") and lower("full_vs_swap"))
    common = all(lower(k) and each(k) for k in ("fitted_mean_vs_zero", "fitted_mean_vs_swap",
                                               "worst_fitted_mean_vs_zero"))
    return {"events": len(data["ids"]), "event_ids": data["ids"].tolist(),
            "events_by_person": {str(p): int((data["person"] == p).sum()) for p in PEOPLE},
            "rmse_hz": {k: float(np.sqrt(summary["mse_"+k]["estimate"])) for k in (*METHODS, "zero")},
            "worst_rmse_hz": {k: summary["worst_"+k]["estimate"] for k in (*METHODS, "zero")},
            "metrics": summary, "by_layout": layouts, "gates": {"beyond_common": additional, "common_signal": common}}, metrics


def read_target(path, band, repeats):
    with np.load(path, allow_pickle=False) as raw:
        for k, expected in (("repetition", repeats), ("room", [3]), ("session", ["20181211"]),
                            ("archive_gesture", [5]), ("gesture", [5]), ("analysis_n_windows", [4])):
            np.testing.assert_array_equal(np.unique(raw[k]), expected)
    data = read_cohort(path, 4, band, eligible_windows=4)
    data = subset(data, np.flatnonzero(np.isin(data["person"], PEOPLE)))
    np.testing.assert_array_equal(np.unique(data["person"]), PEOPLE)
    return data


def matched_change(old, new, m_old, m_new, qa):
    def row_map(d, first):
        cells = [(int(p), *key.tolist(), int(r)-first) for p, key, r in
                 zip(d["person"], d["keys"], d["repetition"])]
        if len(set(cells)) != len(cells):
            raise ValueError("Duplicate repeat cell.")
        return dict(zip(cells, range(len(cells))))
    a, b = row_map(old, 1), row_map(new, 3)
    cells = sorted(set(a) & set(b))
    groups = sorted(set(c[:3] for c in cells))
    np.testing.assert_array_equal(groups, qa["cross_batch_coverage"]["common_subject_position_orientation"])
    i, j = [a[c] for c in cells], [b[c] for c in cells]
    diff = {k: m_new[k][j] - v[i] for k, v in m_old.items()}
    return {"conditions": groups, "events_per_batch": len(cells),
            "metrics": summarize(subset(old, i), diff, 1903, (1, 2))}


def run_band(band, frozen, history, qa):
    params = fit_baseline(band, frozen)
    a = read_target(OLD / "room3drawo.npz", band, (1, 2))
    b = read_target(ROUND / "room3_repeat34.npz", band, (3, 4))
    if set(a["ids"]) & set(b["ids"]):
        raise ValueError("Validation events reused.")
    old, m_old = score(a, params, 1901, (1, 2))
    np.testing.assert_array_equal(old["event_ids"], history["event_ids"])
    for new_key, old_key in (("full_vs_zero", "removed_vs_zero"), ("full_vs_swap", "removed_vs_swap"),
                             ("full_vs_shift", "removed_vs_shift"), ("worst_full_vs_zero", "worst_removed_vs_zero")):
        for person in map(str, PEOPLE):
            np.testing.assert_allclose(old["metrics"][new_key]["by_person"][person],
                                       history["contrasts"][old_key]["by_person"][person], atol=1e-10, rtol=0)
    new, m_new = score(b, params, 1902, (3, 4))
    return {"source_model": params, "old": old, "new": new, "matched_change": matched_change(a, b, m_old, m_new, qa)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROUND / "results.json")
    args = parser.parse_args()
    hashes = {}
    for name in ("protocol", "observations_protocol"):
        hashes[name + "_sha256"] = digest(ROUND / (name + ".md"))
        if hashes[name + "_sha256"] != (ROUND / (name + ".sha256")).read_text("ascii").split()[0]:
            raise ValueError(f"{name} digest mismatch.")
    qa = json.loads((ROUND / "observations_qa.json").read_text(encoding="utf8"))
    if qa["protocol_sha256"] != hashes["observations_protocol_sha256"] or digest(SNAPSHOT) != FROZEN_SHA:
        raise ValueError("Wrong observation protocol or frozen source snapshot.")
    frozen = json.loads(SNAPSHOT.read_text(encoding="utf8"))["bands"]
    history = json.loads((OLD / "results.json").read_text(encoding="utf8"))["bands"]
    bands = {k: run_band(int(k), frozen[k]["source_state"], history[k]["panel"], qa) for k in ("60", "45")}
    write_json(args.out, {**hashes, "frozen_snapshot_sha256": FROZEN_SHA, "bands": bands})
    print("New Draw-O events scored:", bands["60"]["new"]["events"])


if __name__ == "__main__":
    main()
