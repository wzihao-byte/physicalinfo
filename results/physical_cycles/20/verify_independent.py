"""Independently check the OPERAnet event tube, fit, and all recorded comparisons."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import struct

import numpy as np


HERE = Path(__file__).resolve().parent
EXPERIMENTS = (18, 29, 30, 31, 32, 33, 56, 57, 58, 59, 60, 61)
ACTIONS = {"walk", "sit", "stand", "liedown", "standfromlie", "bodyrotate"}
METHODS = ("common", "full", "difference")
TARGETS = ("joint_speed", "centroid_speed", "relative_joint_speed")
METADATA = ("person", "room", "experiment", "time_s", "activity", "swap")
PERSON_NAMES = ("One", "Two", "Three", "Four", "Five", "Six", "Seven")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(expected, recorded, stats, context=""):
    if isinstance(expected, dict):
        assert expected.keys() == recorded.keys(), (context, expected.keys() ^ recorded.keys())
        for name, value in expected.items():
            compare(value, recorded[name], stats, context + "/" + name)
    elif isinstance(expected, (tuple, list, np.ndarray)):
        a, b = np.asarray(expected), np.asarray(recorded)
        if a.dtype.kind in "fiu":
            np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-11, equal_nan=True, err_msg=context)
            stats["count"] += a.size
            finite = np.isfinite(a) & np.isfinite(b)
            if finite.any():
                stats["max_diff"] = max(stats["max_diff"], float(np.max(np.abs(a[finite] - b[finite]))))
        else:
            np.testing.assert_array_equal(a, b, err_msg=context)
    elif isinstance(expected, (float, np.floating)):
        compare([expected], [recorded], stats, context)
    else:
        assert expected == recorded, (context, expected, recorded)


def scalar(v):
    while isinstance(v, np.ndarray):
        assert v.size == 1
        v = v.item()
    return str(v)


def time_ms(text):
    h, m, s = text.split(":")
    sec, ms = s.split(".")
    return ((60 * int(h) + int(m)) * 60 + int(sec)) * 1000 + int(ms)


def matlab_table(path, variable, experiment):
    from scipy.io import loadmat

    d = loadmat(path, variable_names=[variable, "__function_workspace__"])
    row = d[variable]
    cells = row[1:]
    assert {scalar(x) for x in cells[:, 0]} == {f"exp_{experiment:03d}"}
    workspace = d["__function_workspace__"].tobytes()
    names = Counter(x.decode("utf-16-le") for x in re.findall(rb"(?:[A-Za-z]\x00){3,}", workspace))
    names = {name: n for name, n in names.items() if name in PERSON_NAMES}
    assert len(names) == 1 and sum(names.values()) == len(cells)
    # Independently count the two documented room labels in scalar UTF-16 records.
    room_count = {i: workspace.count(struct.pack("<QQQ", 1, 1, 1) + f"{i}".encode("utf-16-le") + b"\x00" * 6)
                  for i in (1, 2)}
    (room,) = [i for i, n in room_count.items() if n == len(cells)]
    assert room == (1 if experiment <= 54 else 2)
    absolute = np.fromiter((time_ms(scalar(t)) for t in cells[:, 1]), dtype=int)
    absolute += 86400000 * np.cumsum(np.r_[False, np.diff(absolute) < -43200000])
    activity = np.array(list(map(scalar, cells[:, 2])))
    header = list(map(scalar, row[0]))
    return cells, header, absolute, activity, PERSON_NAMES.index(next(iter(names))) + 1, room


def align(alabel, atime, blabel, btime):
    """Independently match exact rows, then globally sort nearby unused candidates."""
    options = defaultdict(list)
    for j, row in enumerate(zip(blabel, btime)):
        options[row].append(j)
    matched = np.full(len(atime), -1, dtype=int)
    used = np.zeros(len(btime), dtype=bool)
    for i, key in enumerate(zip(alabel, atime)):
        j = next((v for v in options[key] if not used[v]), None)
        if j is not None:
            matched[i], used[j] = j, True
    if (matched >= 0).all() or used.all():
        return matched
    candidates = []
    for i in np.flatnonzero(matched < 0):
        delay = np.abs(btime - atime[i])
        near = np.flatnonzero((delay <= 50) & (blabel == alabel[i]) & ~used)
        candidates.extend((delay[j], i, j) for j in near)
    for _, i, j in sorted(candidates):
        if matched[i] < 0 and not used[j]:
            matched[i], used[j] = j, True
    return matched


def kinect_columns(cells, columns, matching):
    result = {}
    for camera in (1, 2):
        label = f"Kinect{camera}_Markers"
        data = np.full((len(matching), 19, 3), np.nan)
        if label in columns:
            source = cells[:, columns.index(label)]
            for i, j in enumerate(matching):
                if j >= 0 and source[j].shape == (19, 3):
                    row = source[j]
                    if np.isfinite(row).all() and np.any(row):
                        data[i] = row
        result[f"markers{camera}"] = data
    return result


def pwr_columns(cells, columns):
    grid = np.arange(-99, 101)
    channels = []
    for index in (columns.index(f"PWR_ch{i}") for i in (1, 2, 3)):
        row = np.full((len(cells), len(grid)), np.nan)
        for i, value in enumerate(cells[:, index]):
            if value.shape == (len(grid), 1):
                row[i] = value[:, 0]
        channels.append(row)
    amp = np.stack(channels, axis=1)
    result = {}
    for band in (60, 45):
        inside = (np.abs(grid) <= band) & (np.abs(grid) >= 5)
        power = amp[..., inside]**2
        valid = (np.isfinite(power) & (amp[..., inside] >= 0)).all(axis=-1) & (power.sum(-1) > 0)
        value = np.full(amp.shape[:2], np.nan)
        value[valid] = np.sqrt(np.average(np.broadcast_to(grid[inside]**2, power[valid].shape),
                                         weights=power[valid], axis=-1))
        result[f"rms{band}"] = value
    return result


def verify_raw(root, cache, stats):
    duplicates = {}
    for experiment in EXPERIMENTS:
        pwr = root / "pwr" / f"PWR_exp_{experiment:03d}.mat"
        kin = root / "kinect" / f"Kinect_exp_{experiment:03d}.mat"
        a, an, ta, act, person, room = matlab_table(pwr, "PWR", experiment)
        b, bn, tb, bact, person2, room2 = matlab_table(kin, "Kinect", experiment)
        assert (person, room) == (person2, room2)
        matches = align(act, ta, bact, tb)
        valid = matches >= 0
        delay = np.full(len(ta), np.nan)
        delay[valid] = tb[matches[valid]] - ta[valid]
        raw = {"time_s": (ta - ta[0]) / 1000, "activity": act,
               "person": np.full(len(ta), person), "room": np.full(len(ta), room),
               "kinect_source_row": matches, "kinect_delta_ms": delay,
               **pwr_columns(a, an), **kinect_columns(b, bn, matches)}
        rows = cache["experiment"] == experiment
        assert rows.sum() == len(ta)
        for name, value in raw.items():
            compare(value, cache[name][rows], stats, f"raw/{experiment:03}/{name}")
        k1, k2 = raw["markers1"], raw["markers2"]
        joint = np.isfinite(k1).all(axis=(1, 2)) & np.isfinite(k2).all(axis=(1, 2))
        duplicates[experiment] = (int(joint.sum()), int((joint & (k1 == k2).all(axis=(1, 2))).sum()))
    print("Raw archive identity, timestamp alignment, frequency moments and Kinect markers verified across 12 experiments.")
    print("Camera frames (both finite, exactly equal) by experiment:", duplicates)


def speed_labels(x, t):
    if not np.isfinite(x).all() or np.any(np.all(x == 0, axis=(1, 2))):
        return np.full((4, 3), np.nan)
    values = []
    for start in (0, 10, 20, 30):
        index = np.arange(start + 2, start + 8)
        velocity = (x[index + 2] - x[index - 2]) / (t[index + 2] - t[index - 2])[:, None, None]
        centroid = velocity.mean(axis=1)
        relative = velocity - centroid[:, None]
        values.append([np.linalg.norm(v, axis=-1).mean() for v in (velocity, centroid, relative)])
    return np.array(values)


def center(x):
    return x - x.mean(axis=-2, keepdims=True)


def segment(rows, raw):
    block = []
    previous = None
    for r in rows:
        stamp = raw["time_s"][r]
        key = tuple(raw[k][r] for k in ("activity", "person", "room"))
        if previous is not None:
            old_stamp, old_key = previous
            if key != old_key or not 0 < stamp - old_stamp <= 0.2 + 1e-10:
                yield block, old_key
                block = []
        block.append(r)
        previous = stamp, key
    if previous:
        yield block, previous[1]


def retained_events(raw):
    candidates = defaultdict(list)
    counts = dict(candidate=0, bad_duration=0, bad_primary=0, valid_unpaired=0, paired=0)
    for experiment in sorted(set(raw["experiment"])):
        rows = np.flatnonzero(raw["experiment"] == experiment)
        rows = sorted(rows, key=lambda i: raw["time_s"][i])
        for block, (activity, person, room) in segment(rows, raw):
            if activity not in ACTIONS:
                continue
            for start in range(0, len(block) - 39, 40):
                window = np.array(block[start:start + 40])
                time = raw["time_s"][window]
                counts["candidate"] += 1
                if not 3.7 - 1e-10 <= time[-1] - time[0] <= 4.1 + 1e-10:
                    counts["bad_duration"] += 1
                    continue
                pwr = np.array([[raw[f"rms{band}"][idx].mean(0) for idx in np.split(window, 4)]
                                for band in (60, 45)])
                camera = np.array([speed_labels(raw[f"markers{n}"][window], time) for n in (1, 2)])
                if not np.isfinite(pwr).all() or not np.isfinite(camera[0]).all():
                    counts["bad_primary"] += 1
                    continue
                candidates[(experiment, room, person, activity)].append((time[0], center(pwr), center(camera)))

    rows = []
    swaps = []
    for (experiment, room, person, activity), items in candidates.items():
        mid = len(items) // 2
        for before, after in zip(items[:mid], items[len(items) - mid:]):
            if after[0] - before[0] >= 8 - 1e-10:
                first = len(rows)
                for time, rf, targets in (before, after):
                    rows.append({"experiment": experiment, "room": room, "person": person,
                                 "time_s": time, "activity": activity, "rf": rf, "target": targets})
                swaps.extend((first + 1, first))
    events = {key: np.asarray([r[key] for r in rows]) for key in rows[0]}
    events["swap"] = np.asarray(swaps)
    n_valid = sum(map(len, candidates.values()))
    counts["paired"] = len(rows)
    counts["valid_unpaired"] = n_valid - len(rows)
    return events, counts


def design(features):
    average = features.mean(axis=2, keepdims=True)
    return dict(common=average, full=features, difference=features-average)


def solve(x, y):
    u, s, vh = np.linalg.svd(x, full_matrices=False)
    keep = s > s.max() * 1e-12
    return (vh[keep].T / s[keep]) @ (u[:, keep].T @ y)


def folds(data, column):
    traces = data["rf"][:, column]
    truth = data["target"][:, 0]
    persons, rooms, swaps = (data[x] for x in ("person", "room", "swap"))
    result = {method: np.empty_like(truth) for method in METHODS}
    controls = {method: np.empty_like(truth) for method in METHODS}
    fit_log = []
    for participant in np.unique(persons):
        learn = (rooms == 1) & (persons != participant)
        held = persons == participant
        np.testing.assert_array_equal(persons[swaps[held]], persons[held])
        assert not np.any(persons[learn] == participant)
        training_people = np.unique(persons[learn])
        weight = np.array([np.count_nonzero(persons[learn] == who) for who in persons[learn]])
        row_weight = np.sqrt(1 / (len(training_people) * weight))
        scale = np.sqrt(np.mean([np.mean(traces[learn & (persons == p)]**2, axis=(0, 1))
                                 for p in training_people], axis=0))
        feature = design(traces[learn] / scale)
        sample = design(traces[held] / scale)
        swapped = design(traces[swaps[held]] / scale)
        y = (truth[learn] * row_weight[:, None, None]).reshape(-1, 3)
        coeff = {}
        for name in METHODS:
            z = feature[name] * row_weight[:, None, None]
            weight = solve(z.reshape(-1, z.shape[-1]), y)
            result[name][held] = sample[name] @ weight
            controls[name][held] = swapped[name] @ weight
            coeff[name] = weight.tolist()
        fit_log.append({"test_person": int(participant), "train_people": training_people.tolist(),
                        "train_events": int(learn.sum()), "scale_hz": scale.tolist(), "coefficients": coeff})
    for method in METHODS:
        np.testing.assert_allclose(result[method][swaps], controls[method], atol=1e-12)
    return fit_log, result, controls


def score(reference, predicted, swapped, people):
    names, counts = np.unique(people, return_counts=True)
    if len(names) == 0:
        return {"people": [], "events": 0}
    errors = {"zero": reference**2, **{k: (v-reference)**2 for k, v in predicted.items()},
              **{k + "_swap": (v-reference)**2 for k, v in swapped.items()}}
    losses = {name: np.array([err[people == p].reshape(-1, 3).mean(axis=0) for p in names])
              for name, err in errors.items()}
    draws = np.random.default_rng(2001).integers(len(names), size=(20000, len(names)))
    results = {}
    pairs = [(f"{model}_vs_{b}", model, "zero" if b == "zero" else model + "_swap")
             for model in METHODS for b in ("zero", "swap")]
    pairs.append(("full_vs_common", "full", "common"))
    for i, target in enumerate(TARGETS):
        contrasts = {}
        for name, model, control in pairs:
            gain = losses[control][:, i] - losses[model][:, i]
            contrasts[name] = {"estimate": gain.mean(), "ci95": np.quantile(gain[draws].mean(axis=1), [.025, .975]),
                               "positive_people": int(np.count_nonzero(gain > 0)),
                               "by_person": dict(zip(map(str, names), gain))}
        strong = {name for name, row in contrasts.items() if len(names) >= 2 and row["ci95"][0] > 0}
        results[target] = {"rmse_mps": {k: math.sqrt(v[:, i].mean()) for k, v in losses.items()},
                           "contrasts_mse": contrasts,
                           "common_supported": {"common_vs_zero", "common_vs_swap"} <= strong,
                           "additional_supported": ({"full_vs_common", "full_vs_zero", "full_vs_swap"} <= strong
                                                    and contrasts["full_vs_common"]["positive_people"] >= math.ceil(len(names)*2/3))}
    return {"people": names.tolist(), "events": len(people),
            "events_by_person": dict(zip(map(str, names), counts.tolist())), "targets": results}


def agreement(k1, k2, people):
    output = {}
    for i, name in enumerate(TARGETS):
        key = map(str, np.unique(people))
        both = [(k1[people == p, :, i].ravel(), k2[people == p, :, i].ravel()) for p in np.unique(people)]
        corr = {p: np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else None
                for p, (a, b) in zip(key, both)}
        rmse = math.sqrt(np.mean([np.mean((a-b)**2) for a, b in both])) if both else None
        output[name] = {"correlation_by_person": corr, "paired_rmse_mps": rmse}
    return output


def activity_summary(data, room, pred, swapped):
    output = {}
    for action in np.unique(data["activity"][room]):
        take = room & (data["activity"] == action)
        y = data["target"][take, 0, :, 0]
        people = data["person"][take]
        names = np.unique(people)
        losses = np.array([y**2, (y - pred["common"][take, :, 0])**2,
                           (y - pred["full"][take, :, 0])**2, (y - swapped["common"][take, :, 0])**2])
        zero, common, full, swap = np.mean([losses[:, people == p].mean(axis=(1, 2)) for p in names], axis=0)
        output[str(action)] = {"events": int(take.sum()), "people": names.tolist(),
                               "common_vs_zero": zero-common, "full_vs_common": common-full,
                               "common_vs_swap": swap-common}
    return output


def run(data):
    results = {}
    for j, band in enumerate(("60", "45")):
        models, model, swapped = folds(data, j)
        panel = {}
        for room in (1, 2):
            actual = data["room"] == room
            second = np.isfinite(data["target"][:, 1]).all(axis=(1, 2))
            dual = actual & second & second[data["swap"]]
            panels = {}
            for name, mask, camera in (("primary", actual, 0), ("camera2", dual, 1), ("camera1_on_both", dual, 0)):
                panels[name] = score(data["target"][mask, camera], {k: v[mask] for k, v in model.items()},
                                     {k: v[mask] for k, v in swapped.items()}, data["person"][mask])
            panels["camera_agreement"] = agreement(data["target"][dual, 0], data["target"][dual, 1], data["person"][dual])
            panels["activity_points_primary"] = activity_summary(data, actual, model, swapped)
            panel[str(room)] = panels
        results[band] = {"models": models, "rooms": panel}
    return results


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--raw-source", type=Path, help="Also recheck source MAT files under this folder.")
    options = args.parse_args()
    original = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    for protocol in ("protocol", "protocol_addendum", "observations_protocol"):
        actual = digest(HERE / (protocol + ".md"))
        assert actual == (HERE / (protocol + ".sha256")).read_text("ascii").split()[0]
        assert actual == original[protocol + "_sha256"]
    cache_path = HERE / "observations.npz"
    assert digest(cache_path) == original["observations_sha256"]
    with np.load(cache_path, allow_pickle=False) as archive:
        cached = dict(archive)
    stats = {"count": 0, "max_diff": 0.0}
    if options.raw_source:
        verify_raw(options.raw_source, cached, stats)
    events, selection = retained_events(cached)
    compare(selection, original["event_selection"], stats, "candidate selection")
    compare({k: events[k] for k in METADATA}, original["events"], stats, "ordered paired event IDs")
    computed = run(events)
    for band, scorecard in computed.items():
        recorded = original["bands"][band]
        for kind in ("models", "rooms"):
            if kind == "models":
                assert len(scorecard[kind]) == len(recorded[kind])
                for fold, reference in zip(scorecard[kind], recorded[kind]):
                    compare(fold, reference, stats, f"{band}/{kind}/person{fold['test_person']}")
            else:
                compare(scorecard[kind], recorded[kind], stats, f"{band}/{kind}")
    print(f"{selection['paired']} scored events. {stats['count']:,} numeric elements verified. "
          f"Maximum absolute difference {stats['max_diff']:.3g}.")


if __name__ == "__main__":
    main()
