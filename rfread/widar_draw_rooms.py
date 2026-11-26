"""Transfer the frozen three-link predictor and compare matched Draw-O recordings across rooms."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from .widar_confirmation import RESULTS
from .widar_draw_rooms_observations import CAPTURES
from .widar_fixed_term import collect, digest, source_state, write_json
from .widar_latent_traces import read_cohort


ROUND = RESULTS / "18"
SNAPSHOT = RESULTS / "17" / "calibration.json"
FROZEN_SHA = "e665a50d1f2ee9fdae9e9a65f0623ae2f1db00d5e26d6e4d76c53c649083b9ca"
DRAWS = 20000
JOINT = ("removed_vs_zero", "removed_vs_template", "removed_vs_swap",
         "removed_vs_shift", "worst_removed_vs_zero")


def subset(data, rows):
    rows = np.asarray(rows, dtype=int)
    inverse = np.full(len(data["person"]), -1)
    inverse[rows] = np.arange(len(rows))
    swap = inverse[data["swap"][rows]]
    if len(set(rows)) != len(rows) or (swap < 0).any():
        raise ValueError("Subset must consist of distinct, complete exchange pairs.")
    return {**{k: v[rows] for k, v in data.items()}, "swap": swap}


def load_rooms(high):
    rooms = {}
    for capture in CAPTURES:
        path = ROUND / (capture["name"] + ".npz")
        with np.load(path, allow_pickle=False) as raw:
            for key, expected in (("room", [capture["room"]]), ("session", [capture["date"]]),
                                  ("gesture", [5]), ("archive_gesture", [capture["source_gesture"]]),
                                  ("subject", capture["people"]), ("analysis_n_windows", [4])):
                np.testing.assert_array_equal(np.unique(raw[key]), expected)
        rooms[capture["room"]] = read_cohort(path, 4, high, eligible_windows=4)
    return rooms


def match_rooms(rooms):
    indices = {}
    for room, data in rooms.items():
        rows = np.flatnonzero(data["person"] == 3)
        cells = [(*data["keys"][i].tolist(), int(data["repetition"][i])) for i in rows]
        if len(set(cells)) != len(rows):
            raise ValueError("Duplicate subject-condition-repetition cell.")
        indices[room] = dict(zip(cells, rows))
    keys = sorted(set.intersection(*(set(x) for x in indices.values())))
    return keys, {room: subset(rooms[room], [idx[k] for k in keys]) for room, idx in indices.items()}


def cluster_plan(data, seed, repetitions=(1, 2)):
    """Sorted paired repetitions, condition-group draws shared across methods, equal people."""
    rng = np.random.default_rng(seed)
    plan = {}
    for person in np.unique(data["person"]):
        take = np.flatnonzero(data["person"] == person)
        keys, inverse = np.unique(data["keys"][take], axis=0, return_inverse=True)
        pairs = np.stack([take[inverse == i] for i in range(len(keys))])
        np.testing.assert_array_equal(np.sort(data["repetition"][pairs], axis=1), np.tile(repetitions, (len(keys), 1)))
        draws = rng.integers(len(keys), size=(DRAWS, len(keys)))
        plan[str(person)] = (pairs, draws)
    return plan


def interval(draws):
    return np.quantile(draws, [.025, .975]).tolist()


def summarize_event_values(values, plan):
    person_means, reps = {}, []
    for person, (pairs, draws) in plan.items():
        grouped = values[pairs].mean(axis=1)
        person_means[person] = float(grouped.mean())
        reps.append(grouped[draws].mean(axis=1))
    bootstrap = np.mean(reps, axis=0)
    summary = {"estimate": float(np.mean(list(person_means.values()))), "conditional_ci95": interval(bootstrap),
               "by_person": person_means}
    if len(plan) == 3:
        combinations = list(itertools.product(person_means.values(), repeat=3))
        person_draws = np.mean(combinations, axis=1)
        summary["exact_27_means_range"] = [float(person_draws.min()), float(person_draws.max())]
    return summary, bootstrap


def score(data, state, seed):
    if set(data["ids"]) & set(state["source_ids"]):
        raise ValueError("Event overlap between source fit and target score.")
    err, energy, alignment = collect(data, state, None)
    mse = {k: v.mean(axis=(1, 2, 3)) for k, v in err.items()}
    worst = {k: np.sqrt(v.mean(axis=3)).max(axis=2).mean(axis=1) for k, v in err.items()}
    metrics = {f"removed_vs_{name}": mse[control] - mse["removed"] for name, control in
               (("original", "original"), ("zero", "zero"), ("template", "template"),
                ("swap", "removed_swap"), ("shift", "removed_shift"), ("ridge_removed", "ridge_removed"))}
    metrics["worst_removed_vs_zero"] = worst["zero"] - worst["removed"]
    metrics["worst_removed_vs_original"] = worst["original"] - worst["removed"]
    metrics["fixed_energy"] = energy.mean(axis=(1, 2, 3))
    metrics["twice_alignment"] = alignment.mean(axis=(1, 2, 3))

    plan = cluster_plan(data, seed)
    contrasts, bootstrap = {}, {}
    for key, values in metrics.items():
        contrasts[key], bootstrap[key] = summarize_event_values(values, plan)
    # Every eligible condition contains exactly two observations.
    weights = np.zeros(len(data["ids"]))
    for pairs, _ in plan.values():
        weights[pairs] = 1 / (len(plan) * pairs.size)
    np.testing.assert_allclose(weights.sum(), 1)
    layouts = []
    for i, layout in enumerate(state["layouts"]):
        row = {"open_rx": [r + 1 for r in layout["opened"]], "held_rx": [r + 1 for r in layout["held"]]}
        for name in ("removed", "half", "original"):
            gain = (err["zero"][:, i] - err[name][:, i]).mean(axis=-1)
            row[name + "_gain_vs_zero_hz2"] = (weights @ gain).tolist()
        layouts.append(row)
    summary = {"events": len(weights), "event_ids": data["ids"].tolist(),
               "events_by_person": {p: pairs.size for p, (pairs, _) in plan.items()},
               "rmse_hz": {k: float(np.sqrt(weights @ v)) for k, v in mse.items()},
               "worst_rmse_hz": {k: float(weights @ v) for k, v in worst.items()},
               "contrasts": contrasts, "by_layout": layouts,
               "all_three_improved_layouts": {k: sum(min(row[k + "_gain_vs_zero_hz2"]) > 0 for row in layouts)
                                              for k in ("removed", "half", "original")}}
    if len(plan) == 3:
        summary["removal_supported"] = (min(contrasts["removed_vs_original"]["by_person"].values()) > 0 and
                                        contrasts["removed_vs_original"]["conditional_ci95"][0] > 0)
        summary["joint_prediction_supported"] = (all(contrasts[k]["conditional_ci95"][0] > 0 for k in JOINT) and
                                                all(min(contrasts[k]["by_person"].values()) > 0 for k in
                                                    ("removed_vs_zero", "worst_removed_vs_zero")))
    return summary, bootstrap


def run_band(high, frozen, qa):
    rooms = load_rooms(high)
    panel_data = subset(rooms[3], np.flatnonzero(np.isin(rooms[3]["person"], [7, 8, 9])))
    np.testing.assert_array_equal(np.unique(panel_data["person"]), [7, 8, 9])
    panel, _ = score(panel_data, frozen, 1801)
    keys, matched = match_rooms(rooms)
    np.testing.assert_array_equal(keys, qa["bridge"]["first_four_common_paired_keys"])
    bridge_state = source_state(high, exclude_subject=3)
    expected_ids = [x for x in frozen["source_ids"] if not x.split("/")[1].startswith("user3-")]
    np.testing.assert_array_equal(bridge_state["source_ids"], expected_ids)
    results, draws = {}, {}
    for room, data in matched.items():
        results[room], draws[room] = score(data, bridge_state, 1802)
    differences = {}
    for before, after in itertools.combinations(sorted(matched), 2):
        differences[f"{after}_minus_{before}"] = {
            k: {"estimate": results[after]["contrasts"][k]["estimate"] - results[before]["contrasts"][k]["estimate"],
                "conditional_ci95": interval(v - draws[before][k])} for k, v in draws[after].items()}
    return {"panel": panel, "bridge": {"source_state": bridge_state, "matched_cells": keys,
                                      "rooms": results, "differences": differences}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROUND / "results.json")
    args = parser.parse_args()
    checks = {}
    for name in ("protocol", "observations_protocol"):
        checks[name + "_sha256"] = digest(ROUND / (name + ".md"))
        if checks[name + "_sha256"] != (ROUND / (name + ".sha256")).read_text("ascii").split()[0]:
            raise ValueError(f"{name} differs from its recorded digest.")
    if digest(SNAPSHOT) != FROZEN_SHA:
        raise ValueError("Restore the original frozen round-17 calibration snapshot.")
    frozen = json.loads(SNAPSHOT.read_text(encoding="utf8"))
    qa = json.loads((ROUND / "observations_qa.json").read_text(encoding="utf8"))
    if checks["observations_protocol_sha256"] != qa["protocol_sha256"]:
        raise ValueError("Observation audit and protocol hashes differ.")
    bands = {str(h): run_band(h, frozen["bands"][str(h)]["source_state"], qa) for h in (60, 45)}
    write_json(args.out, {**checks, "frozen_snapshot_sha256": FROZEN_SHA, "bands": bands})
    print("Room 3 panel events:", bands["60"]["panel"]["events"])


if __name__ == "__main__":
    main()
