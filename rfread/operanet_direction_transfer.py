"""Test a frozen walking-direction readout across OPERAnet rooms."""

import csv
import json
from collections import Counter

import numpy as np

from .operanet_observations import sha256_file
from .operanet_walking_direction import OUT as ROUND23, PRIOR, extract, fit

OUT = ROUND23.parent / "24"
METHODS = ("signed", "folded", "swap", "masked", "reverse")
DISPLACEMENTS = ("decrease", "increase")


def load_events(directory, room, cache_hash):
    cache = directory / "observations.npz"
    if sha256_file(cache) != cache_hash:
        raise ValueError(f"Observation cache changed for Room {room}")
    with np.load(cache) as archive:
        raw = {name: archive[name] for name in ("time_s", "markers1", "experiment", "activity")}
    qa_path = directory / "observations_qa.json"
    audits = [entry for entry in json.loads(qa_path.read_text(encoding="utf-8"))["experiments"]
              if entry["room"] == room]
    counts = Counter()
    rows = [row for audit in audits for row in extract(raw, audit, counts, axis=0)]
    events = np.asarray(rows, dtype=float).reshape(-1, 11)
    people = events[:, 1].astype(int)
    labels = np.sign(events[:, 3])
    coverage = {
        int(person): {name: int(np.count_nonzero((people == person) & (labels == sign)))
                      for name, sign in zip(DISPLACEMENTS, (-1, 1))}
        for person in sorted({entry["person"] for entry in audits})
    }
    info = {
        "cache_sha256": cache_hash,
        "qa_sha256": sha256_file(qa_path),
        "pwr_sha256_by_experiment": {entry["experiment"]: entry["source_sha256"]["pwr"]
                                     for entry in audits},
        "selection": dict(counts),
        "coverage": coverage,
    }
    return events, info


def eligible(info):
    return [person for person, count in info["coverage"].items() if min(count.values()) >= 5]


def score(source, target, source_people, target_people):
    """One fold per target identity, excluding that identity from training."""
    predicted = {method: np.full(len(target), np.nan) for method in METHODS}
    source_labels = np.sign(source[:, 3])
    target_labels = np.sign(target[:, 3])
    models, per_person = [], []
    for person in target_people:
        train = np.isin(source[:, 1], source_people) & (source[:, 1] != person)
        test = target[:, 1] == person
        fold = {"test_person": person, "train_people": np.unique(source[train, 1]).astype(int).tolist(),
                "train_windows": int(train.sum())}
        if not train.any():
            raise ValueError(f"No independent training records for person {person}")
        for method, columns in (("signed", slice(5, 8)), ("folded", slice(8, 11))):
            center, scale, coefficients, bias = fit(source[train, columns], source_labels[train],
                                                    source[train, 1].astype(int))
            values = target[test, columns]
            fold[method] = dict(center=center.tolist(), scale=scale.tolist(),
                                coefficients=coefficients.tolist(), bias=float(bias))

            def decide(features):
                response = ((features - center) / scale) @ coefficients + bias
                return np.where(response >= 0, 1, -1)

            predicted[method][test] = decide(values)
            if method == "signed":
                predicted["reverse"][test] = decide(-values)
                predicted["masked"][test] = decide(center)
                for experiment in np.unique(target[test, 0]):
                    same_record = test & (target[:, 0] == experiment)
                    order = np.flatnonzero(same_record)
                    order = order[np.argsort(target[order, 2], kind="stable")]
                    predicted["swap"][order] = np.roll(predicted[method][order], len(order) // 2)
        models.append(fold)
        per_person.append({
            "person": person,
            **{method: float(np.mean([np.mean(predictions[test & (target_labels == sign)] == sign)
                                      for sign in (-1, 1)]))
               for method, predictions in predicted.items()}
        })
    return predicted, models, per_person


def summaries(scores, draws):
    means = {method: np.array([row[method] for row in scores]) for method in METHODS}
    contrasts = {f"signed_minus_{control}": means["signed"] - means[control]
                 for control in ("folded", "swap", "masked")}
    return {name: interval(values, draws) for name, values in (means | contrasts).items()}


def interval(values, draws):
    return [float(values.mean()), *np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()]


def main():
    protocol = sha256_file(OUT / "protocol.md")
    if protocol != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol digest mismatch")
    round21 = PRIOR.parent / "21"
    record21 = json.loads((round21 / "results.json").read_text(encoding="utf-8"))
    record23 = json.loads((ROUND23 / "horizontal_results.json").read_text(encoding="utf-8"))
    if sha256_file(round21 / "observations_qa.json") != record21["observations_qa_sha256"]:
        raise ValueError("Room 1 QA digest mismatch")
    source, source_info = load_events(PRIOR, 2, record23["cache_sha256"])
    target, target_info = load_events(round21, 1, record21["fresh_cache_sha256"])
    source_archive = np.loadtxt(ROUND23 / "horizontal_windows.csv", delimiter=",",
                                usecols=range(11), skiprows=1)
    np.testing.assert_allclose(source, source_archive, atol=2e-12, rtol=0, equal_nan=True)
    if set(target[:, 0]) & set(source[:, 0]):
        raise ValueError("Source and target contain a shared experiment ID")
    source_people, target_people = eligible(source_info), eligible(target_info)
    scorable = np.isin(target[:, 1], target_people)
    checked = scorable & np.isfinite(target[:, 4])
    agreement = (float(np.mean(np.sign(target[checked, 3]) == np.sign(target[checked, 4])))
                 if checked.any() else None)
    enough_people = len(target_people) >= 4
    scored_people = target_people if enough_people else []
    draws = (np.random.default_rng(24001).integers(len(scored_people), size=(10000, len(scored_people)))
             if scored_people else None)
    panels = {}
    csv_predictions = {}
    for panel, training, pool in (("transfer", source, source_people),
                                  ("within_room1", target, target_people)):
        predictions, models, scores = score(training, target, pool, scored_people)
        csv_predictions.update({f"{panel}_{method}": predictions[method] for method in METHODS})
        metrics = summaries(scores, draws) if scores else {}
        panels[panel] = {
            "passed": bool(enough_people and agreement is not None and agreement >= .95
                           and metrics["signed"][1] > .50
                           and metrics["signed_minus_folded"][1] > 0
                           and metrics["signed_minus_swap"][1] > 0),
            "metrics": metrics,
            "people": scores,
            "models": models,
        }
    gap = np.array([local["signed"] - cross["signed"] for local, cross in
                    zip(panels["within_room1"]["people"], panels["transfer"]["people"])])
    output = {
        "protocol_sha256": protocol,
        "source": source_info,
        "target": target_info,
        "source_matches_round23_windows": len(source),
        "target_eligible_people": target_people,
        "target_scoring_windows": int(scorable.sum()),
        "endpoint_checked": int(checked.sum()),
        "endpoint_agreement": agreement,
        "panels": panels,
        "within_minus_transfer_signed": interval(gap, draws) if len(gap) else None,
    }
    with (OUT / "windows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment", "person", "start_s", "axis_displacement_m",
                         "axis_displacement_3_m", "signed1", "signed2", "signed3",
                         "folded1", "folded2", "folded3", *csv_predictions])
        for row in np.column_stack((target, *csv_predictions.values())):
            writer.writerow([value if np.isfinite(value) else "" for value in row])
    (OUT / "results.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")
    for panel, summary in panels.items():
        print(panel, summary["passed"], summary["metrics"].get("signed"))


if __name__ == "__main__":
    main()
