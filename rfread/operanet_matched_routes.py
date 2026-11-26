"""Evaluate frozen walking-direction scores on optical reversed-route pairs."""

import csv
import json
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from .operanet_direction_transfer import OUT as ROUND24, interval
from .operanet_observations import sha256_file
from .operanet_walking_direction import fit

OUT = ROUND24.parent / "25"
LANDMARK_SLICES = (slice(0, 5), slice(7, 12), slice(15, 20))
METHODS = ("signed", "folded", "reverse", "location", "masked", "transfer", "transfer_reverse")


def recover_landmarks(windows, raw):
    """Recover three ordered XY landmarks from archived window identities."""
    result = np.full((len(windows), 3, 2), np.nan)
    for experiment in np.unique(windows["experiment"]):
        rows = np.flatnonzero(raw["experiment"] == experiment)
        times = raw["time_s"][rows]
        for index in np.flatnonzero(windows["experiment"] == experiment):
            start = windows["start_s"][index]
            matches = np.flatnonzero(np.isclose(times, start, rtol=0, atol=1e-10))
            if len(matches) != 1 or matches[0] + 20 > len(rows):
                raise ValueError(f"Cannot uniquely recover experiment {experiment}, start {start}")
            window = rows[matches[0]:matches[0] + 20]
            if not np.all(raw["activity"][window] == "walk"):
                raise ValueError(f"Activity changed in experiment {experiment}, start {start}")
            skeleton = raw["markers1"][window]
            frame_ok = np.isfinite(skeleton).all(axis=(1, 2))
            xy = skeleton[:, :, :2].mean(axis=1)
            for landmark, span in enumerate(LANDMARK_SLICES):
                if frame_ok[span].sum() >= 4:
                    result[index, landmark] = xy[span][frame_ok[span]].mean(axis=0)
            if np.isfinite(result[index, [0, -1], 0]).all():
                np.testing.assert_allclose(result[index, -1, 0] - result[index, 0, 0],
                                           windows["axis_displacement_m"][index], rtol=0, atol=1e-12)
    return result


def match_routes(windows, landmarks, valid, tolerance):
    """Maximize pair count, then minimize the total of reversed distances."""
    pairs, distances = [], []
    for experiment in np.unique(windows["experiment"]):
        same = valid & (windows["experiment"] == experiment)
        plus = np.flatnonzero(same & (windows["axis_displacement_m"] > 0))
        minus = np.flatnonzero(same & (windows["axis_displacement_m"] < 0))
        if not len(plus) or not len(minus):
            continue
        plus = plus[np.argsort(windows["start_s"][plus], kind="stable")]
        minus = minus[np.argsort(windows["start_s"][minus], kind="stable")]
        reverse_distance = np.linalg.norm(landmarks[plus, None] - landmarks[None, minus, ::-1], axis=-1)
        time_gap = abs(windows["start_s"][plus, None] - windows["start_s"][None, minus])
        allowed = (reverse_distance.max(axis=-1) <= tolerance) & (time_gap >= 4 - 1e-10)
        cost = reverse_distance.sum(axis=-1)
        penalty = 1 + min(len(plus), len(minus)) * 3 * tolerance
        a, b = linear_sum_assignment(np.where(allowed, cost, penalty))
        keep = allowed[a, b]
        pairs.extend(zip(plus[a[keep]], minus[b[keep]]))
        distances.extend(reverse_distance[a[keep], b[keep]])
    return np.asarray(pairs, dtype=int).reshape(-1, 2), np.asarray(distances, dtype=float).reshape(-1, 3)


def model_score(x, model):
    return ((x - model["center"]) / model["scale"]) @ model["coefficients"] + model["bias"]


def frozen_scores(windows, landmarks, valid, record):
    signed = np.column_stack([windows[f"signed{j}"] for j in range(1, 4)])
    folded = np.column_stack([windows[f"folded{j}"] for j in range(1, 4)])
    people = windows["person"].astype(int)
    labels = np.sign(windows["axis_displacement_m"])
    location = landmarks.mean(axis=1)
    scores = {method: np.full(len(windows), np.nan) for method in METHODS}
    for panel, method in (("within_room1", "signed"), ("transfer", "transfer")):
        for model in record["panels"][panel]["models"]:
            held = model["test_person"]
            assert held not in model["train_people"]
            test = people == held
            scores[method][test] = model_score(signed[test], model["signed"])
            reverse_key = "reverse" if method == "signed" else "transfer_reverse"
            scores[reverse_key][test] = model_score(-signed[test], model["signed"])
            np.testing.assert_array_equal(np.where(scores[method][test] >= 0, 1, -1),
                                          windows[f"{panel}_signed"][test])
            np.testing.assert_array_equal(np.where(scores[reverse_key][test] >= 0, 1, -1),
                                          windows[f"{panel}_reverse"][test])
            if method == "signed":
                scores["folded"][test] = model_score(folded[test], model["folded"])
                np.testing.assert_array_equal(np.where(scores["folded"][test] >= 0, 1, -1),
                                              windows[f"{panel}_folded"][test])
    for person in np.unique(people):
        train = valid & (people != person)
        test = valid & (people == person)
        center, scale, coefficients, bias = fit(location[train], labels[train], people[train])
        scores["location"][test] = ((location[test] - center) / scale) @ coefficients + bias
    scores["masked"][:] = 0
    return scores


def summarize(windows, pairs, distances, scores, tolerance):
    plus, minus = pairs.T
    people = windows["person"][plus].astype(int)
    np.testing.assert_array_equal(people, windows["person"][minus])
    if len(np.unique(pairs)) != 2 * len(pairs):
        raise ValueError("Windows have been used more than once")
    coverage = dict(sorted(Counter(people.tolist()).items()))
    stats = {}
    for method, values in scores.items():
        if not np.isfinite(values[pairs]).all():
            raise ValueError(f"Missing {method} score on a matched pair")
        positive, negative = values[plus], values[minus]
        correct = positive >= 0, negative < 0
        stats[method] = {
            "rank": (positive > negative) + .5 * (positive == negative),
            "both": correct[0] & correct[1],
            "balanced": .5 * correct[0] + .5 * correct[1],
        }
    eligible = [person for person, count in coverage.items() if count >= 5]
    people_stats = {person: {method: {name: float(values[people == person].mean())
                                      for name, values in results.items()}
                             for method, results in stats.items()}
                    for person in coverage}
    averages, contrasts = {}, {}
    if eligible:
        rng = np.random.default_rng(25001)
        draws = rng.integers(len(eligible), size=(10000, len(eligible)))
        averages = {method: {name: interval(np.array([people_stats[p][method][name] for p in eligible]), draws)
                             for name in results}
                    for method, results in stats.items()}
        contrasts = {other: interval(np.array([people_stats[p]["signed"]["rank"]
                                               - people_stats[p][other]["rank"] for p in eligible]), draws)
                     for other in ("folded", "location", "masked")}
    return {
        "tolerance_m": tolerance, "pairs": len(pairs), "paired_people": coverage,
        "eligible_people": eligible, "per_person": people_stats,
        "distance_m_max_median_p90": (np.quantile(distances.max(axis=1), [.5, .9]).tolist()
                                     if len(pairs) else None),
        "median_gap_s": (float(np.median(abs(windows["start_s"][plus] - windows["start_s"][minus])))
                         if len(pairs) else None),
        "metrics": averages, "signed_rank_minus_control": contrasts,
        "passed": bool(len(eligible) >= 4 and contrasts["masked"][1] > 0 and contrasts["folded"][1] > 0),
    }


def main():
    protocol = sha256_file(OUT / "protocol.md")
    if protocol != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol digest mismatch")
    window_path, record_path = ROUND24 / "windows.csv", ROUND24 / "results.json"
    windows = np.genfromtxt(window_path, names=True, delimiter=",")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if len(windows) != record["target_scoring_windows"]:
        raise ValueError("Expected one archived row per scored target window")
    cache = ROUND24.parent / "21" / "observations.npz"
    cache_digest = sha256_file(cache)
    if cache_digest != record["target"]["cache_sha256"]:
        raise ValueError("Optical cache digest mismatch")
    with np.load(cache) as archive:
        raw = {name: archive[name] for name in ("time_s", "experiment", "activity", "markers1")}
    landmarks = recover_landmarks(windows, raw)
    valid = np.isfinite(landmarks).all(axis=(1, 2))
    scores = frozen_scores(windows, landmarks, valid, record)
    output = {"protocol_sha256": protocol, "optical_cache_sha256": cache_digest,
              "round24_windows_sha256": sha256_file(window_path), "round24_results_sha256": sha256_file(record_path),
              "candidate_windows": len(windows), "valid_optical_windows": int(valid.sum()), "panels": {}}
    with (OUT / "pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tolerance_m", "experiment", "person", "increase_start_s", "decrease_start_s",
                         "start_end_m", "middle_m", "end_start_m", "increase_delta_x_m", "decrease_delta_x_m",
                         *(f"{direction}_{method}_score" for method in METHODS
                           for direction in ("increase", "decrease"))])
        for tolerance in (.50, .35):
            pairs, distances = match_routes(windows, landmarks, valid, tolerance)
            output["panels"][str(tolerance)] = summarize(windows, pairs, distances, scores, tolerance)
            for (a, b), distance in zip(pairs, distances):
                writer.writerow([tolerance, int(windows["experiment"][a]), int(windows["person"][a]),
                                 windows["start_s"][a], windows["start_s"][b], *distance,
                                 windows["axis_displacement_m"][a], windows["axis_displacement_m"][b],
                                 *(score[index] for score in scores.values() for index in (a, b))])
    (OUT / "results.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for key, panel in output["panels"].items():
        print(key, panel["pairs"], panel["passed"], panel["metrics"].get("signed"))


if __name__ == "__main__":
    main()
