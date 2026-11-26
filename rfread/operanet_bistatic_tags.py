"""Validate signed passive Doppler using independently tracked UWB tags."""

import csv
import json
from collections import Counter, defaultdict

import numpy as np

from .operanet_direction_transfer import interval
from .operanet_observations import FREQ_HZ, ROUND as ROUND20, pwr_signals, read_mat, sha256_file

OUT = ROUND20.parent / "26"
EXPERIMENTS = (2, 6, 10, 14, 20, 24)
# OPERAnet paper Figure 1, Room 1. Coordinates use the labelled anchor frame.
TX = np.array([2.66, 7.2])
RX = np.array([[4.2, 7.1], [1.5, 6.4], [4.2, 4.7]])
ANCHORS = np.array([[.71, 10.02], [2.36, 9.76], [5.09, 8.61], [5.09, 6.52], [5.09, 4.7],
                    [5.09, 2.2], [3.2, 0], [0, 1.66], [0, 3.38], [.2, 5.73], [0, 7.41]])
TAG_COLUMNS = ("tag4422_x", "tag4422_y", "tag89b3_x", "tag89b3_y")
CHANNELS = ("rx2", "rx3", "rx4")
METHODS = ("signed", "physical_scale", "folded", "masked", "swap", "wrong_receiver")
WAVELENGTH = 299792458 / 5.745e9


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def manifest(modality):
    return {member["experiment"]: member
            for member in read_json(OUT / f"{modality}_acquisition.json")["archives"][modality]["members"]}


def clock_us(value):
    hours, minutes, seconds = value.split(":")
    whole, fraction = seconds.split(".")
    return ((int(hours)*60 + int(minutes))*60 + int(whole))*1_000_000 + int(fraction.ljust(6, "0"))


def align_day(clock, origin_us):
    day_us = 24 * 60 * 60 * 1_000_000
    return origin_us + (clock - origin_us + day_us // 2) % day_us - day_us // 2


def load_tags(entry, identity, exp, origin_us, *, room=1, expected_anchors=ANCHORS):
    """Use uniform time bins to limit repeated carrier packets per tag update."""
    from pathlib import Path

    path = Path(entry["path"])
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"Tag source digest mismatch: {path}")
    bins = defaultdict(list)
    clock_min, clock_max, prev_clock = None, None, None
    previous_walk_position = None
    counts = Counter()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        names = next(reader)
        columns = {name: names.index(name) for name in
                   ("timestamp", "activity", "exp_no", "person_id", "room_no",
                    "anchor_node_xy_positions", "left_arm_tag_id", "right_arm_tag_id", *TAG_COLUMNS)}
        expected = {"exp_no": f"exp_{exp:03}", "person_id": identity, "room_no": str(room)}
        anchor_strings, tag_arms = set(), set()
        for row in reader:
            counts["rows"] += 1
            if any(row[columns[key]] != value for key, value in expected.items()):
                raise ValueError(f"UWB record identity mismatch: {path} row {reader.line_num}")
            anchor_strings.add(row[columns["anchor_node_xy_positions"]])
            arms = tuple(row[columns[key]] for key in ("left_arm_tag_id", "right_arm_tag_id"))
            tag_arms.add(arms)
            tick = align_day(clock_us(row[columns["timestamp"]]), origin_us)
            clock_min = tick if clock_min is None else min(clock_min, tick)
            clock_max = tick if clock_max is None else max(clock_max, tick)
            if prev_clock is not None:
                counts["clock_repeats"] += tick == prev_clock
                counts["clock_reversals"] += tick < prev_clock
            prev_clock = tick
            if row[columns["activity"]] != "walk":
                continue
            counts["walk_rows"] += 1
            point = np.array([float(row[columns[name]] or "nan") for name in TAG_COLUMNS]).reshape(2, 2)
            if not np.isfinite(point).all() or (point == 0).all(axis=1).any():
                counts["invalid_tag_rows"] += 1
                continue
            position = tuple(point.ravel())
            counts["walk_repeated_positions"] += position == previous_walk_position
            previous_walk_position = position
            bins[tick // 100_000].append(point)
    if len(anchor_strings) != 1:
        raise ValueError(f"Variable anchor geometry in {path}")
    [anchor_string] = anchor_strings
    anchors = np.array([p.split(",") for p in anchor_string.strip("[]").split("][")], dtype=float)
    np.testing.assert_allclose(anchors, expected_anchors, rtol=0, atol=1e-12)
    if len(tag_arms) != 1 or not all(sum(tag in arm.upper() for arm in next(iter(tag_arms))) == 1
                                    for tag in ("4422", "89B3")):
        raise ValueError(f"Could not confirm two tag IDs in {path}")
    keys = sorted(bins)
    centers_us = np.asarray(keys, dtype=np.int64) * 100_000 + 50_000
    tracks = np.array([np.median(bins[key], axis=0) for key in keys]).reshape(-1, 2, 2)
    points = np.concatenate([tracks.mean(axis=1, keepdims=True), tracks], axis=1)
    dt_s = np.diff(centers_us) / 1e6
    contiguous = dt_s < .101
    steps = np.linalg.norm(np.diff(points[:, 0], axis=0), axis=1)[contiguous]
    qa = dict(counts, seconds=[clock_min / 1e6, clock_max / 1e6],
              digest=entry["sha256"], arm_ids=list(next(iter(tag_arms))), walk_bins=len(keys),
              contiguous_midpoint_step_m_p50_p95_max=(np.quantile(steps, [.5, .95, 1]).tolist()
                                                       if len(steps) else None))
    return centers_us, points, qa


def pwr_windows(cells, names, meta):
    amplitude, _ = pwr_signals(cells, names)
    band = (abs(FREQ_HZ) >= 5) & (abs(FREQ_HZ) <= 60)
    mag = amplitude[:, :, band]
    power = mag**2
    with np.errstate(invalid="ignore", divide="ignore"):
        weights = power / power.sum(axis=-1, keepdims=True)
    weights[(mag < 0).any(axis=-1)] = np.nan
    signed, folded = weights @ FREQ_HZ[band], weights @ abs(FREQ_HZ[band])
    ticks = meta["time_ms"] * 1000
    walk = meta["activity"] == "walk"
    gaps = np.diff(ticks)
    stops = np.flatnonzero((walk[:-1] != walk[1:]) | (gaps <= 0) | (gaps > 200_000)) + 1
    windows = []
    for run in np.split(np.arange(len(ticks)), stops):
        if not walk[run[0]]:
            continue
        for start in range(0, len(run) - 19, 20):
            window = run[start:start + 20]
            time = ticks[window]
            if 1_700_000 <= time[-1] - time[0] <= 2_100_000:
                windows.append((time[0], time[:5].mean(), time[-5:].mean(),
                                signed[window].mean(axis=0), folded[window].mean(axis=0)))
    return windows


def locate(ticks, positions, time):
    left, right = ticks.searchsorted([time - 250_000, time + 250_000])
    if right - left < 3 or ticks[left] >= time or ticks[right - 1] <= time:
        return None
    return np.median(positions[left:right], axis=0)


def distance_sum(points, tx=TX, rx=RX):
    return (np.linalg.norm(points - tx, axis=-1)[..., None]
            + np.linalg.norm(points[..., None, :] - rx, axis=-1))


def join(windows, tags, exp, person, *, tx=TX, rx=RX):
    ticks, xy, _ = tags
    aligned = []
    for origin, start, end, signed, folded in windows:
        first, last = locate(ticks, xy, start), locate(ticks, xy, end)
        if first is None or last is None:
            continue
        delta = distance_sum(last, tx, rx) - distance_sum(first, tx, rx)
        duration_s = (end - start) / 1e6
        aligned.append((exp, person, origin / 1e6, duration_s, first, last, delta, signed, folded))
    return aligned


def prepare():
    from pathlib import Path

    main_tags, backup = manifest("uwb2"), manifest("uwb1")
    audits = {audit["experiment"]: audit for audit in
              read_json(ROUND20.parent / "21" / "observations_qa.json")["experiments"]}
    rows, qa = [], {}
    for exp in EXPERIMENTS:
        audit = audits[exp]
        pwr = Path(audit["paths"]["pwr"])
        if sha256_file(pwr) != audit["source_sha256"]["pwr"]:
            raise ValueError(f"Changed original PWR for experiment {exp}")
        cells, names, meta = read_mat(pwr, "PWR", exp)
        if meta["room"] != 1 or meta["person"] != audit["person"]:
            raise ValueError(f"Unexpected PWR identity in experiment {exp}")
        origin = int(meta["time_ms"][0]) * 1000
        windows = pwr_windows(cells, names, meta)
        tags = load_tags(main_tags[exp], meta["person_string"], exp, origin)
        aligned = join(windows, tags, exp, meta["person"])
        summary = {"pwr_sha256": audit["source_sha256"]["pwr"],
                   "pwr_seconds": (meta["time_ms"][[0, -1]] / 1000).tolist(),
                   "pwr_candidate_windows": len(windows),
                   "uwb2": tags[2] | {"aligned_reference_windows": len(aligned)}, "chosen": "uwb2"}
        if exp == 20 and len(aligned) < 30:
            tags = load_tags(backup[exp], meta["person_string"], exp, origin)
            aligned = join(windows, tags, exp, meta["person"])
            summary["uwb1"] = tags[2] | {"aligned_reference_windows": len(aligned)}
            summary["chosen"] = "uwb1"
        qa[exp] = summary
        rows.extend(aligned)
    return rows, qa


def fit_gain(features, target, train, people):
    gains = []
    for person in np.unique(people[train.any(axis=1)]):
        mask = train & (people[:, None] == person)
        count = mask.sum(axis=0)
        w = np.divide(1, count, out=np.zeros(3), where=count > 0)
        gains.append(((features[mask] * target[mask]) @ np.broadcast_to(w, mask.shape)[mask],
                      (features[mask] ** 2) @ np.broadcast_to(w, mask.shape)[mask]))
    a, b = np.sum(gains, axis=0)
    return float(a / b)


def predict(reference, signed, folded, valid, people, experiments):
    pred = {method: np.full_like(signed, np.nan) for method in METHODS}
    models = {}
    swapped = signed.copy()
    for exp in np.unique(experiments):
        scene = experiments == exp
        swapped[scene] = np.roll(signed[scene], scene.sum() // 2, axis=0)
    for person in np.unique(people):
        test = people == person
        train = (people[:, None] != person) & valid
        gain = fit_gain(signed, reference, train, people)
        folded_gain = fit_gain(folded, reference, train, people)
        models[int(person)] = {"signed_m_per_hz_s": gain, "folded_m_per_hz_s": folded_gain,
                               "train_people": np.unique(people[train.any(axis=1)]).tolist()}
        pred["signed"][test] = gain * signed[test]
        pred["physical_scale"][test] = np.sign(gain) * WAVELENGTH * signed[test]
        pred["folded"][test] = folded_gain * folded[test]
        pred["masked"][test] = 0
        pred["swap"][test] = gain * swapped[test]
        pred["wrong_receiver"][test] = gain * np.roll(signed[test], 1, axis=1)
    return pred, models


def score(rows):
    experiments, people, clocks, durations, first, last, deltas, signed, folded = map(np.asarray, zip(*rows))
    duration = durations[:, None]
    target = deltas[:, 0] / duration
    valid = (abs(deltas[:, 0]) >= .25) & np.isfinite(signed) & np.isfinite(folded)
    # Keep paired comparisons on identical valid rows for all methods.
    valid &= np.isfinite(signed).all(axis=1, keepdims=True)
    preds, models = predict(target, signed, folded, valid, people, experiments)
    labels = target > 0
    # Where each reference would ask for a different answer, cycle RF as the placebo.
    discordant = valid & np.roll(valid, 1, axis=1) & (labels != np.roll(labels, 1, axis=1))
    references = []
    for tag in (1, 2):
        match = (deltas[:, tag] > 0) == labels
        match &= deltas[:, tag] != 0
        references.append({"agreement": float(match[valid].mean()),
                           "by_receiver": [float(match[:, j][valid[:, j]].mean()) for j in range(3)]})
    per_person, coverage = [], {}
    for person in np.unique(people):
        mask = valid & (people[:, None] == person)
        coverage[int(person)] = {name: [int((mask[:, j] & ~labels[:, j]).sum()),
                                         int((mask[:, j] & labels[:, j]).sum())] for j, name in enumerate(CHANNELS)}
        if min(min(counts) for counts in coverage[int(person)].values()) < 5:
            continue
        person_score = {"person": int(person), "methods": {}}
        for method, values in preds.items():
            hit = (values >= 0) == labels
            recalls = [[float(hit[:, j][mask[:, j] & (labels[:, j] == sign)].mean())
                        for sign in (False, True)] for j in range(3)]
            mse = [float(np.mean((values[:, j][mask[:, j]] - target[:, j][mask[:, j]])**2)) for j in range(3)]
            person_score["methods"][method] = {"balanced": float(np.mean(recalls)),
                                              "receiver_balanced": np.mean(recalls, axis=1).tolist(),
                                              "mse": float(np.mean(mse))}
        per_person.append(person_score)
    metrics, gains = {}, {}
    if per_person:
        draws = np.random.default_rng(26001).integers(len(per_person), size=(10000, len(per_person)))
        vectors = {method: np.array([row["methods"][method]["balanced"] for row in per_person])
                   for method in METHODS}
        for method in METHODS:
            metrics[method] = {"balanced": interval(vectors[method], draws),
                               "rmse_mps": float(np.sqrt(np.mean([row["methods"][method]["mse"] for row in per_person]))),
                               "receiver_balanced": np.mean([row["methods"][method]["receiver_balanced"]
                                                             for row in per_person], axis=0).tolist()}
        gains = {method: interval(vectors["signed"] - vectors[method], draws)
                 for method in METHODS if method not in ("signed", "physical_scale")}
    passed = (len(per_person) >= 4 and min(item["agreement"] for item in references) >= .80
              and metrics["signed"]["balanced"][1] > .50
              and min(gains[m][1] for m in ("folded", "swap")) > 0)
    summary = {"aligned_windows": len(rows), "eligible_link_windows": int(valid.sum()), "coverage": coverage,
               "tag_reference": references, "by_person": per_person, "models": models, "metrics": metrics,
               "balanced_gain": gains, "passed": passed,
               "discordant_receiver": {"link_windows": int(discordant.sum()),
                   **{method: (float(((preds[method] >= 0) == labels)[discordant].mean()) if discordant.any() else None)
                      for method in ("signed", "wrong_receiver")}}}
    with (OUT / "windows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment", "person", "start_s_of_day", "duration_s", "receiver", "eligible",
                         "reference_delta_m", "tag4422_delta_m", "tag89b3_delta_m", "signed_hz", "folded_hz",
                         *(f"start_{point}_{axis}" for point in ("middle", "4422", "89b3") for axis in ("x", "y")),
                         *(f"end_{point}_{axis}" for point in ("middle", "4422", "89b3") for axis in ("x", "y")),
                         *(f"{method}_mps" for method in METHODS)])
        for i, j in np.ndindex(signed.shape):
            row = [int(experiments[i]), int(people[i]), clocks[i], durations[i], CHANNELS[j], int(valid[i, j]),
                   *deltas[i, :, j], signed[i, j], folded[i, j], *first[i].ravel(), *last[i].ravel(),
                   *(values[i, j] for values in preds.values())]
            writer.writerow([value if not isinstance(value, float) or np.isfinite(value) else "" for value in row])
    return summary


def main():
    protocol = sha256_file(OUT / "protocol.md")
    if protocol != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol digest mismatch")
    rows, acquisition = prepare()
    results = {
        "protocol_sha256": protocol,
        "geometry_figure": "https://www.nature.com/articles/s41597-022-01573-2/figures/1",
        "anchors_m": ANCHORS.tolist(), "tx_m": TX.tolist(), "rx_m": dict(zip(CHANNELS, RX.tolist())),
        "files": acquisition, "results": score(rows),
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in results["results"].items() if k not in ("by_person", "models")}, indent=2))


if __name__ == "__main__":
    main()
