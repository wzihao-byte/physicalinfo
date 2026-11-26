"""Recompute round 18 from cached observations using independent SVD and ridge.

Run from the project root with python -B results/physical_cycles/18/verify_independent.py.
The verification reads the original results and writes no files.
"""

from collections import defaultdict
import hashlib
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROUNDS = HERE.parent
THREE_OPEN = tuple(np.array(links) for links in combinations(range(6), 3))
SOURCE = (ROUNDS / "06" / "observations.npz", ROUNDS / "07" / "confirmation.npz")
FROZEN = ROUNDS / "17" / "calibration.json"
FROZEN_SHA256 = "e665a50d1f2ee9fdae9e9a65f0623ae2f1db00d5e26d6e4d76c53c649083b9ca"
ROOMS = {1: "room1drawo_bridge.npz", 2: "room2drawo_bridge.npz", 3: "room3drawo.npz"}
EVENT_FIELDS = ("event_id", "subject", "session", "gesture", "position", "orientation", "repetition", "power")
CONDITION = ("position", "orientation")
PAIR_FIELDS = ("subject", *CONDITION, "gesture", "session")
DRAWS = 20000


def keys(data, fields):
    return list(zip(*(data[name] for name in fields)))


def groups_for(data, fields, eligible=None):
    groups = defaultdict(list)
    for i, key in enumerate(keys(data, fields)):
        if eligible is None or eligible[i]:
            groups[key].append(i)
    return groups


def read(path, windows, people=None):
    with np.load(path, allow_pickle=False) as npz:
        np.testing.assert_array_equal(npz["freq_hz"], np.arange(-60, 61))
        eligible = npz["valid"][:, :, :windows].all(axis=(1, 2))
        if people is not None:
            eligible &= np.isin(npz["subject"], people)
        data = {k: npz[k] for k in EVENT_FIELDS}
    groups = groups_for(data, PAIR_FIELDS, eligible)
    keep = [i for key in sorted(groups) if len(groups[key]) >= 2
            for i in sorted(groups[key], key=lambda index: data["repetition"][index])]
    return {k: v[keep] for k, v in data.items()}


def take(data, rows):
    return {k: v[rows] for k, v in data.items()}


def trace_hz(data, band):
    freq = np.arange(-band, band + 1)
    spectrum = data["power"][:, :, :4, freq + 60].astype(np.float64)
    width = np.sqrt((spectrum @ freq**2) / spectrum.sum(axis=-1)).transpose(0, 2, 1)
    return width - width.mean(axis=1, keepdims=True)


def fit(data, band):
    trace = trace_hz(data, band)
    condition = keys(data, CONDITION)
    table = {key: trace[rows].mean(axis=0) for key, rows in groups_for(data, CONDITION).items()}
    residual = trace - np.stack([table[k] for k in condition])
    residual = residual.reshape(-1, 6)
    scale = residual.std(axis=0)
    design = residual / scale
    design -= design.mean(axis=0)
    _, singular, rotation = np.linalg.svd(design, full_matrices=False)
    eigenvalues = singular**2 / len(design)
    noise = eigenvalues[3:].mean()
    loading = rotation[:3].T * np.sqrt(eigenvalues[:3] - noise)
    covariance = loading @ loading.T + noise * np.eye(6)

    maps = []
    for opened in THREE_OPEN:
        held = np.setdiff1d(np.arange(6), opened)
        projector = np.linalg.solve(covariance[np.ix_(opened, opened)], covariance[np.ix_(opened, held)]).T
        x, y = design[:, opened], design[:, held]
        ridge = np.linalg.lstsq(
            np.vstack((x, np.sqrt(len(design) * 0.25) * np.eye(3))),
            np.vstack((y, np.zeros((3, 3)))),
            rcond=None,
        )[0].T
        units = scale[held, None] / scale[opened]
        maps.append((opened, held, projector * units, ridge * units))
    return table, maps


def paired_swap(data):
    pairs = np.empty(len(data["subject"]), dtype=int)
    for rows in groups_for(data, PAIR_FIELDS).values():
        assert len(rows) == 2
        assert sorted(data["repetition"][rows].tolist()) == [1, 2]
        pairs[rows] = rows[::-1]
    return pairs


def losses(model, data, band):
    table, maps = model
    trace = trace_hz(data, band)
    template = np.stack([table[k] for k in keys(data, CONDITION)])
    swap = paired_swap(data)
    squared = defaultdict(list)
    for opened, held, projector, ridge in maps:
        reference = template[:, :, held]
        open_template = template[:, :, opened]
        fixed = reference - open_template @ projector.T

        def predict(spectrum):
            x = spectrum[:, :, opened]
            dynamic = x @ projector.T
            p = {"zero": np.zeros_like(reference), "template": reference, "fixed_only": fixed,
                 "ridge_original": reference + (x - open_template) @ ridge.T,
                 "ridge_removed": x @ ridge.T}
            for name, weight in (("removed", 0), ("half", 0.5), ("original", 1)):
                p[name] = dynamic + weight * fixed
                p[name + "_swap"] = dynamic[swap] + weight * fixed
                p[name + "_shift"] = np.roll(dynamic, 2, axis=1) + weight * fixed
            return p

        predictions = predict(trace)
        sentinel = trace.copy()
        sentinel[:, :, held] = np.nan
        masked = predict(sentinel)
        target = trace[:, :, held]
        for name, value in predictions.items():
            np.testing.assert_array_equal(value, masked[name])
            np.testing.assert_allclose(value.mean(axis=1), 0, atol=1e-11)
            squared[name].append((target - value)**2)
        squared["fixed_energy"].append(fixed**2)
        squared["twice_alignment"].append(2 * (target - predictions["removed"]) * fixed)
        np.testing.assert_allclose(
            squared["original"][-1] - squared["removed"][-1],
            squared["fixed_energy"][-1] - squared["twice_alignment"][-1],
            atol=1e-11,
        )
    return {k: np.stack(v, axis=1) for k, v in squared.items()}


def summarize(data, loss, seed):
    rng = np.random.default_rng(seed)
    people = np.unique(data["subject"])
    grouped = groups_for(data, ("subject", *CONDITION))
    plan = []
    for person in people:
        pairs = np.asarray([grouped[k] for k in sorted(grouped) if k[0] == person])
        assert pairs.shape[1] == 2
        plan.append((pairs, rng.integers(len(pairs), size=(DRAWS, len(pairs)))))

    def summarize_vector(value):
        means = [value[rows].mean(axis=1) for rows, _ in plan]
        person_values = np.array([v.mean() for v in means])
        resampled = np.stack([v[draws].mean(axis=1) for v, (_, draws) in zip(means, plan)]).mean(axis=0)
        result = {"estimate": float(person_values.mean()), "conditional_ci95": np.quantile(resampled, [0.025, 0.975]),
                  "by_person": dict(zip(map(str, people), person_values))}
        if len(people) == 3:
            ensemble = np.asarray(list(product(person_values, repeat=3))).mean(axis=1)
            result["exact_27_means_range"] = [ensemble.min(), ensemble.max()]
        return result, resampled

    parts = ("fixed_energy", "twice_alignment")
    mse = {name: value.mean(axis=(1, 2, 3)) for name, value in loss.items()}
    worst = {name: np.sqrt(value.mean(axis=2)).max(axis=-1).mean(axis=1)
             for name, value in loss.items() if name not in parts}
    contrasts = {f"removed_vs_{key}": mse[method] - mse["removed"] for key, method in (
        ("zero", "zero"), ("template", "template"), ("original", "original"),
        ("swap", "removed_swap"), ("shift", "removed_shift"), ("ridge_removed", "ridge_removed"))}
    contrasts.update({f"worst_removed_vs_{name}": worst[name] - worst["removed"]
                      for name in ("zero", "original")})
    contrasts.update({name: mse[name] for name in parts})
    estimates, samples = {}, {}
    for name, values in contrasts.items():
        estimates[name], samples[name] = summarize_vector(values)
    layout_gains = {}
    for name in ("removed", "half", "original"):
        gain = loss["zero"] - loss[name]
        layout_gains[name] = np.stack([gain[data["subject"] == p].mean(axis=(0, 2)) for p in people]).mean(axis=0)
    return ({"rmse_hz": {k: np.sqrt(summarize_vector(v)[0]["estimate"]) for k, v in mse.items() if k not in parts},
             "worst_rmse_hz": {k: summarize_vector(v)[0]["estimate"] for k, v in worst.items()},
             "event_ids": data["event_id"].tolist(),
             "events_by_person": {str(p): int((data["subject"] == p).sum()) for p in people},
             "contrasts": estimates, "layout_gains": layout_gains}, samples)


class Comparison:
    def __init__(self):
        self.count = 0
        self.largest_error = 0.0

    def check(self, expected, reported, context):
        np.testing.assert_allclose(expected, reported, atol=1e-12, rtol=1e-12, err_msg=context)
        self.count += np.size(expected)
        self.largest_error = max(self.largest_error, float(np.max(np.abs(np.asarray(expected) - reported))))

    def fit(self, model, source, official):
        assert source["event_id"].tolist() == official["source_ids"]
        table, maps = model
        assert len(maps) == len(official["layouts"]) == 20
        assert set(table) == {tuple(item["key"]) for item in official["templates"]}
        for item in official["templates"]:
            self.check(table[tuple(item["key"])].T, item["value"], "source template")
        for (opened, held, ppca, ridge), entry in zip(maps, official["layouts"]):
            assert opened.tolist() == entry["opened"] and held.tolist() == entry["held"]
            self.check(ppca, entry["ppca_hz_map"], "PPCA operator")
            self.check(ridge, entry["ridge_hz_map"], "ridge operator")

    def score(self, computed, official):
        assert computed["event_ids"] == official["event_ids"]
        assert len(computed["event_ids"]) == official["events"]
        assert computed["events_by_person"] == official["events_by_person"]
        for category in ("rmse_hz", "worst_rmse_hz"):
            assert computed[category].keys() == official[category].keys()
            for method, value in computed[category].items():
                self.check(value, official[category][method], category + "/" + method)
        for name, contrast in computed["contrasts"].items():
            recorded = official["contrasts"][name]
            assert contrast["by_person"].keys() == recorded["by_person"].keys()
            for statistic in ("estimate", "conditional_ci95", "exact_27_means_range"):
                if statistic in contrast:
                    self.check(contrast[statistic], recorded[statistic], f"{name}/{statistic}")
            self.check(list(contrast["by_person"].values()), list(recorded["by_person"].values()), f"{name}/persons")
        assert len(official["by_layout"]) == len(THREE_OPEN)
        for opened, row in zip(THREE_OPEN, official["by_layout"]):
            assert row["open_rx"] == (opened + 1).tolist()
            assert row["held_rx"] == np.setdiff1d(np.arange(1, 7), opened + 1).tolist()
        for name, values in computed["layout_gains"].items():
            self.check(values, [r[name + "_gain_vs_zero_hz2"] for r in official["by_layout"]], f"{name}/layout")
            assert int((values > 0).all(axis=1).sum()) == official["all_three_improved_layouts"][name]
        if "joint_prediction_supported" in official:
            c = computed["contrasts"]
            improvement = c["removed_vs_original"]
            assert official["removal_supported"] == (improvement["conditional_ci95"][0] > 0 and
                                                       min(improvement["by_person"].values()) > 0)
            guards = [c[f"removed_vs_{k}"] for k in ("zero", "template", "swap", "shift")]
            guards.append(c["worst_removed_vs_zero"])
            joint = all(k["conditional_ci95"][0] > 0 for k in guards)
            joint &= all(min(k["by_person"].values()) > 0 for k in (guards[0], guards[-1]))
            assert official["joint_prediction_supported"] == joint


def main():
    reference = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    for name in ("protocol", "observations_protocol"):
        digest = hashlib.sha256((HERE / f"{name}.md").read_bytes()).hexdigest()
        recorded = (HERE / f"{name}.sha256").read_text(encoding="ascii").split()[0]
        assert digest == recorded == reference[name + "_sha256"]
    assert hashlib.sha256(FROZEN.read_bytes()).hexdigest() == FROZEN_SHA256 == reference["frozen_snapshot_sha256"]
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))["bands"]

    first, second = (read(p, 5) for p in SOURCE)
    source = {key: np.concatenate((first[key], second[key])) for key in first}
    source_without_user3 = take(source, source["subject"] != 3)
    assert len(source["subject"]) == 188 and len(source_without_user3["subject"]) == 150
    panel = read(HERE / ROOMS[3], 4, (7, 8, 9))
    align = {i: read(HERE / filename, 4, (3,)) for i, filename in ROOMS.items()}
    fields = (*CONDITION, "repetition")
    shared = sorted(set.intersection(*(set(keys(rows, fields)) for rows in align.values())))
    assert len(shared) == 16
    for room, rows in align.items():
        keyed = {key: i for i, key in enumerate(keys(rows, fields))}
        align[room] = take(rows, [keyed[key] for key in shared])

    check = Comparison()
    for name, official in reference["bands"].items():
        band = int(name)
        model = fit(source, band)
        check.fit(model, source, frozen[name]["source_state"])
        summary, _ = summarize(panel, losses(model, panel, band), 1801)
        check.score(summary, official["panel"])
        bridge = official["bridge"]
        np.testing.assert_array_equal(shared, bridge["matched_cells"])
        refit = fit(source_without_user3, band)
        check.fit(refit, source_without_user3, bridge["source_state"])
        by_room = {}
        for room, data in align.items():
            summary, trials = summarize(data, losses(refit, data, band), 1802)
            check.score(summary, bridge["rooms"][str(room)])
            by_room[room] = summary, trials
        for first, second in combinations(align, 2):
            before, before_draws = by_room[first]
            after, after_draws = by_room[second]
            official_delta = bridge["differences"][f"{second}_minus_{first}"]
            for key, row in official_delta.items():
                check.check(after["contrasts"][key]["estimate"] - before["contrasts"][key]["estimate"],
                            row["estimate"], "room difference")
                check.check(np.quantile(after_draws[key] - before_draws[key], [0.025, 0.975]),
                            row["conditional_ci95"], "room difference CI")
        print(f"{band} Hz: independent source maps, panel, matched rooms, intervals, layouts and gates verified")
    print(f"{check.count:,} numeric elements verified. Maximum absolute difference {check.largest_error:.3g}.")


if __name__ == "__main__":
    main()
