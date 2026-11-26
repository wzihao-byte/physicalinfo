"""Classify complete MM-Fi human action recordings with people and rooms held out."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .common import ENVS, NSEQ, NWIN, RUNS, fold_test_subjects, window_table


OUT = Path("results/human_recognition/mmfi_room_holdout")
LABELS = np.arange(27)
DOPPLER = (1, 2, 3, 4)


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_features(runs, modality, width):
    path = runs / f"{modality}_simple" / "features.npz"
    with np.load(path, allow_pickle=False) as pack:
        features = pack["h"]
    if features.shape != (NSEQ * NWIN, width) or not np.isfinite(features).all():
        raise ValueError(f"Unexpected fixed MM-Fi {modality} feature table")
    return features.reshape(NSEQ, NWIN, width), digest(path)


def recording_summary(features):
    blocks = features.reshape(NSEQ, 4, NWIN // 4, features.shape[-1]).astype(np.float64)
    return np.concatenate((blocks.mean(axis=2), blocks.std(axis=2)), axis=-1).reshape(NSEQ, -1)


def cohort():
    windows = window_table()
    rows = {}
    for name in ("seq", "subject", "env", "label"):
        field = windows[name].reshape(NSEQ, NWIN)
        if not np.all(field == field[:, :1]):
            raise ValueError(f"Windows in a recording disagree on {name}")
        rows[name] = field[:, 0]
    return rows


def summarize(reference, predicted):
    conf = confusion_matrix(reference, predicted, labels=LABELS)
    return {"recordings": len(reference), "accuracy": float(np.mean(reference == predicted)),
            "macro_f1": float(f1_score(reference, predicted, labels=LABELS, average="macro", zero_division=0)),
            "per_action_accuracy": (np.diag(conf) / conf.sum(axis=1)).tolist(), "confusion": conf.tolist()}


def evaluate(table, features, masks):
    if not np.all(np.sum(masks, axis=0) == 1):
        raise ValueError("A recording must be tested once per split scheme")
    labels, person, rooms = (table[key] for key in ("label", "subject", "env"))
    predictions = {name: np.full(NSEQ, -1, dtype=int) for name in (*features, "no_rf")}
    folds = []
    for held in masks:
        train, test = ~held, held
        training_subjects, test_subjects = np.unique(person[train]), np.unique(person[test])
        if np.intersect1d(training_subjects, test_subjects).size:
            raise ValueError("A test participant leaked into training")
        folds.append({"train_subjects": training_subjects.tolist(), "test_subjects": test_subjects.tolist(),
                      "train_environments": np.unique(rooms[train]).tolist(), "test_environments": np.unique(rooms[test]).tolist()})
        predictions["no_rf"][test] = np.bincount(labels[train]).argmax()
        for name, x in features.items():
            model = make_pipeline(StandardScaler(), SVC(C=10, gamma="scale"))
            model.fit(x[train], labels[train])
            predictions[name][test] = model.predict(x[test])
    return {"folds": folds, "overall": {n: summarize(labels, p) for n, p in predictions.items()},
            "by_environment": {name: {n: summarize(labels[rooms == env], p[rooms == env]) for n, p in predictions.items()}
                               for env, name in enumerate(ENVS, 1)}}, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    args = parser.parse_args()
    table = cohort()
    mm, mm_sha = read_features(args.runs, "mm", 11)
    csi, csi_sha = read_features(args.runs, "csi", 21)
    features = {"radar_all": recording_summary(mm), "radar_doppler": recording_summary(mm[..., DOPPLER]),
                "wifi_amplitude": recording_summary(csi)}
    masks = {"held_person_known_environment": [np.isin(table["subject"], fold_test_subjects(fold)) for fold in range(5)],
             "held_environment_and_people": [table["env"] == env for env in range(1, len(ENVS) + 1)]}
    splits, predictions = {}, {}
    for name, split in masks.items():
        splits[name], predictions[name] = evaluate(table, features, split)
    held = splits["held_environment_and_people"]
    for fold in held["folds"]:
        if np.intersect1d(fold["train_environments"], fold["test_environments"]).size:
            raise ValueError("A test environment leaked into training")
    gate = {name: held["overall"][name]["accuracy"] - held["overall"]["no_rf"]["accuracy"] >= .05
            and all(room[name]["accuracy"] > room["no_rf"]["accuracy"] for room in held["by_environment"].values())
            for name in features}
    result = {"protocol_sha256": digest(OUT / "protocol.md"), "input_feature_sha256": {"mm": mm_sha, "csi": csi_sha},
              "label_ids": LABELS.tolist(), "recordings": NSEQ, "splits": splits, "held_environment_gate": gate}
    with (OUT / "results.json").open("w", encoding="utf-8", newline="\n") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    with (OUT / "predictions.json").open("w", encoding="utf-8", newline="\n") as file:
        json.dump({"data": {key: value.tolist() for key, value in table.items()},
                   "predictions": {split: {name: values.tolist() for name, values in scores.items()} for split, scores in predictions.items()}},
                  file, separators=(",", ":"), allow_nan=False)
        file.write("\n")
    print(json.dumps({key: {name: s["accuracy"] for name, s in row["overall"].items()} for key, row in splits.items()}))


if __name__ == "__main__":
    main()
