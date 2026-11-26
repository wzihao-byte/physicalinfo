"""Rebuild and verify round 21 from the two archived observation caches."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "20"
METHODS = (("mean04", 4, np.mean), ("median02", 2, np.median),
           ("median04", 4, np.median), ("median06", 6, np.median))
BANDS = ("60", "45")
PANELS = ("fresh_room1", "historical_room2")

spec = importlib.util.spec_from_file_location("round20_check", PRIOR / "verify_independent.py")
prior_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior_check)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def resolve_windows(meta, raw):
    windows = {}
    for experiment in np.unique(raw["experiment"]):
        take = np.flatnonzero(raw["experiment"] == experiment)
        order = take[np.argsort(raw["time_s"][take], kind="stable")]
        starts = {float(raw["time_s"][r]): i for i, r in enumerate(order)}
        windows[int(experiment)] = (order, starts)
    rows = []
    for exp, t in zip(meta["experiment"], meta["time_s"]):
        order, starts = windows[int(exp)]
        start = starts[float(t)]
        rows.append(order[start:start+40])
    rows = np.stack(rows)
    assert np.unique(rows).size == rows.size
    for key in ("experiment", "room", "activity", "person"):
        assert (raw[key][rows] == meta[key][:, None]).all(), key
        np.testing.assert_array_equal(meta[key], meta[key][meta["swap"]])
    times = raw["time_s"][rows]
    np.testing.assert_array_equal(meta["swap"][meta["swap"]], np.arange(len(rows)))
    assert (np.abs(times[:, 0] - times[meta["swap"], 0]) >= 8 - 1e-10).all()
    assert ((np.diff(times) > 0) & (np.diff(times) <= .2 + 1e-10)).all()
    times = times + raw["kinect_delta_ms"][rows] / 1000
    points = np.stack([raw[name][rows] for name in ("markers1", "markers2")], axis=1)
    return points, times


def optical_bank(points, times):
    complete = np.isfinite(points).all(axis=(2, 3, 4)) & ~np.all(points == 0, axis=(3, 4)).any(axis=2)
    complete &= (np.isfinite(times).all(axis=1) & (np.diff(times, axis=1) > 0).all(axis=1))[:, None]
    blocks = points.reshape(-1, 2, 4, 10, 19, 3)
    clocks = times.reshape(-1, 1, 4, 10, 1, 1)
    bank = {}
    for label, offset, reduce in METHODS:
        elapsed = clocks[:, :, :, offset:] - clocks[:, :, :, :-offset]
        with np.errstate(invalid="ignore", divide="ignore"):
            velocities = (blocks[:, :, :, offset:] - blocks[:, :, :, :-offset]) / elapsed
        centroid = velocities.mean(axis=-2, keepdims=True)
        magnitudes = [np.linalg.norm(v, axis=-1).mean(axis=-1) for v in
                      (velocities, centroid, velocities - centroid)]
        result = prior_check.center(np.stack([reduce(v, axis=-1) for v in magnitudes], axis=-1))
        result[~complete] = np.nan
        bank[label] = result
    return bank, complete.all(axis=1)


def ccc(series):
    first, second = series.transpose(1, 0, 2).reshape(2, -1)
    total = first.var() + second.var() + (first.mean() - second.mean())**2
    return 2 * np.mean((first-first.mean()) * (second-second.mean())) / total if total > 0 else 0.0


def calibration(source, targets, eligible, everyone):
    results = {}
    for holdout in everyone:
        allowed = (source["room"] == 1) & (source["person"] != holdout)
        optical = allowed & eligible
        assert not np.any(source["person"][allowed] == holdout)
        optical_people = np.unique(source["person"][optical])
        raw_ranking = {name: {str(p): ccc(y[optical & (source["person"] == p), :, :, 0])
                              for p in optical_people} for name, y in targets.items()}
        means = {k: float(np.mean(list(v.values()))) for k, v in raw_ranking.items()}
        selected = max(means, key=means.get)
        learn = np.flatnonzero(allowed)
        results[holdout] = {"method": selected, "learn": learn, "means": means,
                            "learn_people": np.unique(source["person"][learn]).tolist(),
                            "learn_experiments": np.unique(source["experiment"][learn]).tolist(),
                            "optical_people": optical_people.tolist(), "optical_events": int(optical.sum())}
    return results


def fit(traces, target, people):
    names, indices, counts = np.unique(people, return_inverse=True, return_counts=True)
    event_weight = 1 / (len(names) * counts[indices])
    scale = np.sqrt((np.square(traces).mean(axis=1) * event_weight[:, None]).sum(axis=0))
    multiplier = np.sqrt(event_weight)[:, None, None]
    bases = prior_check.design(traces / scale)
    y = (target * multiplier).reshape(-1, 3)
    coefficients = {name: prior_check.solve((basis * multiplier).reshape(-1, basis.shape[-1]), y)
                    for name, basis in bases.items()}
    return scale, coefficients


def assign(panel, bank, choices):
    result = np.empty_like(bank["mean04"])
    for person in np.unique(panel["person"]):
        take = panel["person"] == person
        result[take] = bank[choices.get(int(person), choices[None])["method"]][take]
    return result


def moments(y, people):
    output = {}
    for person in np.unique(people):
        label = y[people == person, :, :, 0]
        first, second = np.mean(label**2, axis=(0, 2))
        output[str(person)] = {"ccc": ccc(label), "mse": np.mean((label[:, 0]-label[:, 1])**2),
                               "camera1_ms": first, "camera2_ms": second}
    return output


def optical_interval(by_person):
    d = np.array(list(by_person.values()))
    draws = np.random.default_rng(2101).integers(len(d), size=(20000, len(d)))
    return {"estimate": float(d.mean()), "ci95": np.quantile(d[draws].mean(axis=1), [.025, .975]).tolist(),
            "by_person": by_person}


def optical_stats(y, people):
    groups = moments(y, people)
    rms = {key: float(np.sqrt(np.mean([person[key] for person in groups.values()])))
           for key in ("mse", "camera1_ms", "camera2_ms")}
    return {"ccc": optical_interval({p: row["ccc"] for p, row in groups.items()}), "rmse_mps": rms["mse"],
            "camera_rms_mps": [rms["camera1_ms"], rms["camera2_ms"]], "person_moments": groups}


def frozen_models(source, bank, choices):
    model = {}
    for i, band in enumerate(BANDS):
        fits = {}
        for person, fold in choices.items():
            rows = fold["learn"]
            method = fold["method"]
            scale, coefficients = fit(source["rf"][rows, i], bank[method][rows, 0], source["person"][rows])
            fits[person] = {"scale_hz": scale.tolist(), "coefficients": {k: v.tolist() for k, v in coefficients.items()}}
        model[band] = fits
    return model


def evaluate(panel, bank, use, choices, model, coverage):
    chosen = assign(panel, bank, choices)
    people = panel["person"][use]
    before, after = (optical_stats(target[use], people) for target in (bank["mean04"], chosen))
    quality = len(np.unique(people)) >= 2 and after["ccc"]["ci95"][0] > .5
    bands = {}
    gates = {}
    for i, band in enumerate(BANDS):
        trace = panel["rf"][:, i]
        predicted = {name: np.empty((len(trace), 4, 3)) for name in prior_check.METHODS}
        for person in np.unique(people):
            active = panel["person"] == person
            fold = model[band].get(int(person), model[band][None])
            source = choices.get(int(person), choices[None])
            assert person not in source["learn_people"]
            assert not (set(panel["experiment"][active]) & set(source["learn_experiments"]))
            x = prior_check.design(trace[active] / np.array(fold["scale_hz"]))
            for name in predicted:
                predicted[name][active] = x[name] @ np.array(fold["coefficients"][name])
        swapped = {name: value[panel["swap"][use]] for name, value in predicted.items()}
        primary = {name: value[use] for name, value in predicted.items()}
        bands[band] = {f"camera{c+1}": prior_check.score(chosen[use, c], primary, swapped, people) for c in (0, 1)}
        gates[band] = {"optical": quality}
        for model_gate, joint_gate in (("common_supported", "repeatable_common"),
                                       ("additional_supported", "repeatable_link_increment")):
            passes = [bands[band][f"camera{c}"]["targets"]["joint_speed"][model_gate] for c in (1, 2)]
            gates[band][joint_gate] = quality and all(passes)
    delta = {p: value - before["ccc"]["by_person"][p] for p, value in after["ccc"]["by_person"].items()}
    manifest = {key: panel[key] for key in prior_check.METADATA if key != "room"}
    manifest["dual"] = use
    coverage["dual_events"] = int(use.sum())
    for field, keys in (("activity", np.unique(panel["activity"])), ("experiment", coverage["recordings_in_cache"])):
        counts = Counter(map(str, panel[field]))
        both = Counter(map(str, panel[field][use]))
        coverage[f"paired_by_{field}"] = {str(k): {"all": counts[str(k)], "dual": both[str(k)]} for k in keys}
    return {"coverage": coverage, "optical": {"baseline": before, "selected": after, "delta_ccc": optical_interval(delta)},
            "bands": bands, "gates": gates, "events": manifest}


def lock_hash(path):
    actual = prior_check.digest(path)
    assert actual == path.with_suffix(".sha256").read_text(encoding="ascii").split()[0], path
    return actual


def independent():
    old_path = PRIOR / "observations.npz"
    fresh_path = HERE / "observations.npz"
    source_record = read_json(PRIOR / "results.json")
    source_hash = prior_check.digest(old_path)
    hashes = {"protocol_sha256": lock_hash(HERE / "protocol.md"),
              "observations_protocol_sha256": lock_hash(HERE / "observations_protocol.md"),
              "source_cache_sha256": source_hash, "fresh_cache_sha256": prior_check.digest(fresh_path),
              "models_sha256": prior_check.digest(HERE / "source_models.json")}
    assert source_hash == source_record["observations_sha256"]
    qa_path = HERE / "observations_qa.json"
    qa = read_json(qa_path)
    hashes["observations_qa_sha256"] = prior_check.digest(qa_path)
    hashes["decode_addendum_sha256"] = lock_hash(HERE / "observations_decode_addendum.md")
    assert qa["protocol_sha256"] == hashes["observations_protocol_sha256"]
    assert qa["decode_addendum_sha256"] == hashes["decode_addendum_sha256"]
    assert qa["acquisition_manifest_sha256"] == prior_check.digest(HERE / "operanet_acquisition.json")
    assert qa["prior_acquisition_manifest_sha256"] == prior_check.digest(PRIOR / "operanet_acquisition.json")
    old_raw, fresh_raw = load_npz(old_path), load_npz(fresh_path)
    assert set(fresh_raw["room"]) == {1}
    assert len(fresh_raw["time_s"]) == qa["cached_rows"]
    assert not (set(old_raw["experiment"]) & set(fresh_raw["experiment"]))
    old, old_selection = prior_check.retained_events(old_raw)
    fresh, fresh_selection = prior_check.retained_events(fresh_raw)
    for key in prior_check.METADATA:
        np.testing.assert_array_equal(old[key], source_record["events"][key])
    assert old_selection == source_record["event_selection"]
    def describe(raw):
        data, count = prior_check.retained_events(raw)
        count["cache_rows"] = len(raw["time_s"])
        count["recordings_in_cache"] = np.unique(raw["experiment"]).tolist()
        bank, valid = optical_bank(*resolve_windows(data, raw))
        if not np.any(raw["kinect_delta_ms"][np.isfinite(raw["kinect_delta_ms"])]):
            np.testing.assert_allclose(bank["mean04"], data["target"], atol=1e-12)
        return data, bank, valid & valid[data["swap"]], count

    by_room = {room: {k: v[old_raw["room"] == room] for k, v in old_raw.items() if v.shape[0] == len(old_raw["room"])}
               for room in (1, 2)}
    source, train_bank, train_dual, source_count = describe(by_room[1])
    history, history_bank, history_dual, history_count = describe(by_room[2])
    fresh, fresh_bank, fresh_dual, fresh_count = describe(fresh_raw)
    choices = calibration(source, train_bank, train_dual, [*map(int, np.unique(source["person"])), None])
    models = frozen_models(source, train_bank, choices)
    fold_key = {person: str(person) if person is not None else "default" for person in choices}
    common = {"protocol_sha256": hashes["protocol_sha256"], "source_cache_sha256": source_hash,
              "source_experiments": source_count["recordings_in_cache"]}
    source_optical = {**common, "source_person_moments": {k: moments(v[train_dual], source["person"][train_dual])
                                                          for k, v in train_bank.items()},
                      "folds": {fold_key[p]: {"selected": f["method"], "candidate_mean_ccc": f["means"],
                                              "source_people": f["optical_people"], "source_events": f["optical_events"]}
                                for p, f in choices.items()}}
    source_models = {**common, "calibration_sha256": prior_check.digest(HERE / "calibration.json"),
                     "folds": {fold_key[p]: {"reference": f["method"], "train_people": f["learn_people"],
                                             "train_experiments": f["learn_experiments"], "train_events": len(f["learn"]),
                                             "bands": {b: models[b][p] for b in BANDS}} for p, f in choices.items()}}
    panels = {"fresh_room1": evaluate(fresh, fresh_bank, fresh_dual, choices, models, fresh_count),
              "historical_room2": evaluate(history, history_bank, history_dual, choices, models, history_count)}
    return source_optical, source_models, {**hashes, "panels": panels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write standalone verification summary (optional).")
    args = parser.parse_args()
    optical, models, scorecard = independent()
    stats = {"count": 0, "max_diff": 0.0}
    for filename, values in (("calibration.json", optical), ("source_models.json", models), ("results.json", scorecard)):
        prior_check.compare(values, read_json(HERE / filename), stats, filename)
    print(f"Verified {stats['count']:,} numeric elements. Maximum absolute difference {stats['max_diff']:.3g}.")
    summary = {"statistics": stats,
               "verified_sha256": {name: prior_check.digest(HERE / name)
                                   for name in ("calibration.json", "source_models.json", "results.json")},
               "selected_by_fold": {key: f["selected"] for key, f in optical["folds"].items()}, "panels": {}}
    for name, panel in scorecard["panels"].items():
        score = panel["bands"]["60"]
        summary["panels"][name] = {"coverage": panel["coverage"], "optical": panel["optical"], "gates": panel["gates"],
                                   "main_band_joint_speed": {k: v["targets"]["joint_speed"] for k, v in score.items()}}
        print(f"{name}: {panel['coverage']['dual_events']} dual-camera events; "
              f"CCC {panel['optical']['baseline']['ccc']['estimate']:.4f} to {panel['optical']['selected']['ccc']['estimate']:.4f}.")
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2, default=lambda value: value.tolist()) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
