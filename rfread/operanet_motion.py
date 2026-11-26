"""Predict within-action changes in optically measured speed from three passive Wi-Fi radar views."""
import argparse
import json
from pathlib import Path

import numpy as np

from .widar_fixed_term import RESULTS, digest, write_json


ROUND = RESULTS / "20"
ACTIONS = ("walk", "sit", "stand", "liedown", "standfromlie", "bodyrotate")
TARGETS = ("joint_speed", "centroid_speed", "relative_joint_speed")
METHODS = ("common", "full", "difference")


def speeds(markers, times):
    if not np.isfinite(markers).all() or (markers == 0).all(axis=(1, 2)).any():
        return np.full((4, 3), np.nan)
    xyz = markers.reshape(4, 10, 19, 3)
    t = times.reshape(4, 10)
    vel = (xyz[:, 4:] - xyz[:, :-4]) / (t[:, 4:] - t[:, :-4])[:, :, None, None]
    center = vel.mean(axis=2, keepdims=True)
    return np.column_stack([np.linalg.norm(v, axis=-1).mean(axis=(1, 2)) for v in (vel, center, vel-center)])


def events(raw):
    bank = []
    count = dict(candidate=0, bad_duration=0, bad_primary=0, valid_unpaired=0, paired=0)
    for exp in np.unique(raw["experiment"]):
        rows = np.flatnonzero(raw["experiment"] == exp)
        rows = rows[np.argsort(raw["time_s"][rows], kind="stable")]
        dt = np.diff(raw["time_s"][rows])
        cuts = (dt <= 0) | (dt > .2 + 1e-10)
        for key in ("activity", "person", "room"):
            labels = raw[key][rows]
            cuts |= labels[1:] != labels[:-1]
        for run in np.split(rows, np.where(cuts)[0] + 1):
            activity = str(raw["activity"][run[0]])
            if activity not in ACTIONS:
                continue
            for i in range(0, len(run) - 39, 40):
                selected = run[i:i + 40]
                t = raw["time_s"][selected]
                count["candidate"] += 1
                if not 3.7 - 1e-10 <= t[-1] - t[0] <= 4.1 + 1e-10:
                    count["bad_duration"] += 1
                    continue
                rf = np.stack([raw[k][selected].reshape(4, 10, 3).mean(1) for k in ("rms60", "rms45")])
                cam = np.stack([speeds(raw[k][selected], t) for k in ("markers1", "markers2")])
                if not np.isfinite(rf).all() or not np.isfinite(cam[0]).all():
                    count["bad_primary"] += 1
                    continue
                bank.append({"experiment": int(exp), "time_s": float(t[0]), "room": int(raw["room"][selected[0]]),
                             "person": int(raw["person"][selected[0]]), "activity": activity,
                             "rf": rf - rf.mean(axis=1, keepdims=True), "target": cam - cam.mean(axis=1, keepdims=True)})
    if not bank:
        raise ValueError("No complete optical/RF windows.")
    groups = {}
    for i, row in enumerate(bank):
        key = tuple(row[k] for k in ("experiment", "room", "person", "activity"))
        groups.setdefault(key, []).append(i)
    keep = []
    for indices in groups.values():
        half = len(indices) // 2
        for a, b in zip(indices[:half], indices[len(indices) - half:]):
            if bank[b]["time_s"] - bank[a]["time_s"] >= 8 - 1e-10:
                keep.extend((a, b))
    if not keep:
        raise ValueError("No same-person, same-activity exchange pairs.")
    data = {k: np.array([bank[i][k] for i in keep]) for k in bank[0]}
    data["swap"] = np.arange(len(keep)).reshape(-1, 2)[:, ::-1].ravel()
    for k in ("activity", "person", "room", "experiment"):
        np.testing.assert_array_equal(data[k], data[k][data["swap"]])
    count["paired"], count["valid_unpaired"] = len(keep), len(bank)-len(keep)
    return data, count


def features(z):
    q = z.mean(axis=-1, keepdims=True)
    return {"common": q, "full": z, "difference": z-q}


def fit_views(x, y, persons):
    """Estimate scales and coefficients using only the supplied source events."""
    people, inverse, sizes = np.unique(persons, return_inverse=True, return_counts=True)
    if not len(people):
        raise ValueError("No independent Room 1 source.")
    weights = 1 / (len(people) * sizes[inverse])
    scale = np.sqrt(np.einsum("n,ntc->c", weights, x**2) / x.shape[1])
    if not np.all(scale > 0):
        raise ValueError("Invalid source scale.")
    w = np.sqrt(weights)[:, None, None]
    coeff = {}
    for name, values in features(x / scale).items():
        design = (values * w).reshape(-1, values.shape[-1])
        coeff[name] = np.linalg.lstsq(design, (y*w).reshape(-1, y.shape[-1]), rcond=1e-12)[0]
    return scale, coeff


def predict(data, band):
    x = data["rf"][:, band]
    y = data["target"][:, 0]
    pred = {m: np.full_like(y, np.nan) for m in METHODS}
    swapped = {m: np.full_like(y, np.nan) for m in METHODS}
    models = []
    for person in np.unique(data["person"]):
        test = data["person"] == person
        train = (data["room"] == 1) & ~test
        people = np.unique(data["person"][train])
        scale, coefficients = fit_views(x[train], y[train], data["person"][train])
        observed = features(x[test] / scale)
        other = features(x[data["swap"][test]] / scale)
        coeff = {}
        for name, coef in coefficients.items():
            pred[name][test] = observed[name] @ coef
            swapped[name][test] = other[name] @ coef
            coeff[name] = coef.tolist()
        models.append({"test_person": int(person), "train_people": people.tolist(), "train_events": int(train.sum()),
                       "scale_hz": scale.tolist(), "coefficients": coeff})
    for m in METHODS:
        np.testing.assert_allclose(swapped[m], pred[m][data["swap"]], rtol=0, atol=1e-12)
    return pred, swapped, models


def summarize(y, preds, controls, people):
    names, sizes = np.unique(people, return_counts=True)
    if not len(names):
        return {"people": [], "events": 0}
    masks = [people == p for p in names]
    draws = np.random.default_rng(2001).integers(len(names), size=(20000, len(names)))
    all_preds = {"zero": np.zeros_like(y), **preds, **{k + "_swap": v for k, v in controls.items()}}
    mse = {k: np.array([np.mean((y[t] - v[t])**2, axis=(0, 1)) for t in masks]) for k, v in all_preds.items()}
    reports = {}
    for j, target in enumerate(TARGETS):
        contrasts = {}
        for name, ref in [(m, c) for m in METHODS for c in ("zero", m + "_swap")] + [("full", "common")]:
            values = mse[ref][:, j] - mse[name][:, j]
            label = "swap" if ref.endswith("_swap") else ref
            contrasts[name + "_vs_" + label] = {
                "estimate": float(values.mean()), "ci95": np.quantile(values[draws].mean(1), [.025, .975]).tolist(),
                "positive_people": int((values > 0).sum()), "by_person": dict(zip(map(str, names), values.tolist()))}
        is_positive = lambda k: len(names) >= 2 and contrasts[k]["ci95"][0] > 0
        reports[target] = {
            "rmse_mps": {k: float(np.sqrt(v[:, j].mean())) for k, v in mse.items()},
            "contrasts_mse": contrasts, "common_supported": is_positive("common_vs_zero") and is_positive("common_vs_swap"),
            "additional_supported": (is_positive("full_vs_common") and 3*contrasts["full_vs_common"]["positive_people"] >= 2*len(names)
                                     and is_positive("full_vs_zero") and is_positive("full_vs_swap"))}
    return {"people": names.tolist(), "events": len(y), "events_by_person": dict(zip(map(str, names), sizes.tolist())),
            "targets": reports}


def camera_agreement(a, b, people):
    result = {}
    for i, target in enumerate(TARGETS):
        correlations, errors = {}, []
        for p in np.unique(people):
            x, y = a[people == p, :, i].ravel(), b[people == p, :, i].ravel()
            correlations[str(p)] = float(np.corrcoef(x, y)[0, 1]) if min(x.std(), y.std()) > 0 else None
            errors.append(np.mean((x-y)**2))
        result[target] = {"correlation_by_person": correlations, "paired_rmse_mps": float(np.sqrt(np.mean(errors))) if errors else None}
    return result


def activity_points(data, take, pred, swaps):
    rows = {}
    for activity in np.unique(data["activity"][take]):
        mask = take & (data["activity"] == activity)
        y = data["target"][mask, 0, :, 0]
        people = data["person"][mask]
        losses = {k: ((y - v)**2).mean(1) for k, v in
                  (("zero", 0), ("common", pred["common"][mask, :, 0]), ("full", pred["full"][mask, :, 0]),
                   ("common_swap", swaps["common"][mask, :, 0]))}
        names = np.unique(people)
        means = {k: float(np.mean([v[people == p].mean() for p in names])) for k, v in losses.items()}
        rows[str(activity)] = {"events": int(mask.sum()), "people": names.tolist(),
                               "common_vs_zero": means["zero"] - means["common"], "full_vs_common": means["common"] - means["full"],
                               "common_vs_swap": means["common_swap"] - means["common"]}
    return rows


def analyze(path):
    with np.load(path, allow_pickle=False) as raw:
        data, coverage = events(dict(raw))
    output = {}
    for idx, band in enumerate(("60", "45")):
        pred, swaps, models = predict(data, idx)
        rooms = {}
        for room in (1, 2):
            take = data["room"] == room
            complete = np.isfinite(data["target"][:, 1]).all(axis=(1, 2))
            both = take & complete & complete[data["swap"]]
            def panel(mask, camera):
                return summarize(data["target"][mask, camera], {k: v[mask] for k, v in pred.items()},
                                 {k: v[mask] for k, v in swaps.items()}, data["person"][mask])
            rooms[str(room)] = {"primary": panel(take, 0), "camera2": panel(both, 1), "camera1_on_both": panel(both, 0),
                                "activity_points_primary": activity_points(data, take, pred, swaps),
                                "camera_agreement": camera_agreement(data["target"][both, 0], data["target"][both, 1], data["person"][both])}
        output[band] = {"models": models, "rooms": rooms}
    metadata = {k: data[k].tolist() for k in ("person", "room", "experiment", "time_s", "activity", "swap")}
    return {"event_selection": coverage, "events": metadata, "bands": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, default=ROUND / "observations.npz")
    parser.add_argument("--out", type=Path, default=ROUND / "results.json")
    args = parser.parse_args()
    hashes = {}
    for name in ("protocol", "protocol_addendum", "observations_protocol"):
        value = digest(ROUND / (name + ".md"))
        if (ROUND / (name + ".sha256")).read_text("ascii").split()[0] != value:
            raise ValueError("Protocol checksum mismatch: " + name)
        hashes[name + "_sha256"] = value
    qa = json.loads((ROUND / "observations_qa.json").read_text(encoding="utf8"))
    if qa["protocol_sha256"] != hashes["observations_protocol_sha256"]:
        raise ValueError("Observation QA and protocol disagree.")
    result = analyze(args.observations)
    write_json(args.out, {**hashes, "observations_sha256": digest(args.observations), **result})
    print("Retained paired events:", result["event_selection"]["paired"])


if __name__ == "__main__":
    main()
