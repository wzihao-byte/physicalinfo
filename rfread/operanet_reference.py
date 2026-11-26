"""Freeze optical speed estimators on source subjects; transfer the references and radar models."""
import argparse
import json

import numpy as np

from .operanet_motion import METHODS, TARGETS, events, features, fit_views, summarize
from .widar_fixed_term import RESULTS, digest, write_json


ROUND = RESULTS / "21"
OLD = RESULTS / "20" / "observations.npz"
NEW = ROUND / "observations.npz"
ESTIMATORS = {"mean04": 4, "median02": 2, "median04": 4, "median06": 6}
BANDS = ("60", "45")


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def locked_protocol():
    value = digest(ROUND / "protocol.md")
    if value != (ROUND / "protocol.sha256").read_text(encoding="ascii").split()[0]:
        raise ValueError("Scoring protocol checksum mismatch")
    return value


def event_indices(raw, data):
    indices = np.empty((len(data["room"]), 40), dtype=int)
    for exp in np.unique(data["experiment"]):
        orig = np.flatnonzero(raw["experiment"] == exp)
        orig = orig[np.argsort(raw["time_s"][orig], kind="stable")]
        ev = data["experiment"] == exp
        start = np.searchsorted(raw["time_s"][orig], data["time_s"][ev])
        windows = orig[start[:, None] + np.arange(40)]
        np.testing.assert_array_equal(raw["time_s"][windows[:, 0]], data["time_s"][ev])
        for key in ("person", "room", "activity"):
            if not (raw[key][windows] == data[key][ev, None]).all():
                raise ValueError(f"Window crosses {key} boundary")
        indices[ev] = windows
    return indices


def reference_targets(raw, indices):
    # Compute all estimators on exactly the same endpoints and camera support.
    first = indices.shape[0]
    out = {name: np.full((first, 2, 4, len(TARGETS)), np.nan) for name in ESTIMATORS}
    for cam, key in enumerate(("markers1", "markers2")):
        for start in range(0, first, 64):
            window = indices[start:start+64]
            pos = raw[key][window]
            t = raw["time_s"][window] + raw["kinect_delta_ms"][window] / 1000
            valid = np.isfinite(pos).all(axis=(1, 2, 3)) & ~(pos == 0).all(axis=(2, 3)).any(axis=1)
            valid &= np.isfinite(t).all(axis=1) & (np.diff(t, axis=1) > 0).all(axis=1)
            if not valid.any():
                continue
            xyz = pos[valid].reshape(-1, 4, 10, 19, 3)
            ts = t[valid].reshape(-1, 4, 10)
            for name, lag in ESTIMATORS.items():
                dt = ts[:, :, lag:] - ts[:, :, :-lag]
                v = (xyz[:, :, lag:] - xyz[:, :, :-lag]) / dt[..., None, None]
                center = v.mean(axis=-2, keepdims=True)
                inst = np.stack([np.linalg.norm(u, axis=-1).mean(axis=-1)
                                 for u in (v, center, v-center)], axis=-1)
                block = inst.mean(axis=2) if name == "mean04" else np.median(inst, axis=2)
                out[name][start + np.flatnonzero(valid), cam] = block - block.mean(axis=1, keepdims=True)
    return out


def load_panel(cache, room):
    with np.load(cache, allow_pickle=False) as arch:
        mask = arch["room"] == room
        fields = ("room", "experiment", "person", "activity", "time_s", "kinect_delta_ms",
                  "rms60", "rms45", "markers1", "markers2")
        raw = {k: arch[k][mask] for k in fields}
    data, count = events(raw)
    indices = event_indices(raw, data)
    targets = reference_targets(raw, indices)
    if (raw["kinect_delta_ms"][indices] == 0).all():
        np.testing.assert_allclose(targets["mean04"], data["target"], rtol=1e-11, atol=1e-12)
    count["cache_rows"] = len(raw["time_s"])
    count["recordings_in_cache"] = np.unique(raw["experiment"]).tolist()
    return data, targets, count


def dual_support(data, target):
    good = np.isfinite(target).all(axis=(1, 2, 3))
    return good & good[data["swap"]]


def by_person_optical(y, persons):
    rows = {}
    for p in np.unique(persons):
        a, b = y[persons == p, 0, :, 0].ravel(), y[persons == p, 1, :, 0].ravel()
        va, vb = a.var(), b.var()
        den = va + vb + (a.mean() - b.mean())**2
        cov = np.mean((a - a.mean()) * (b - b.mean()))
        rows[str(p)] = {"ccc": float(2*cov/den) if den else 0.0,
                        "mse": float(np.mean((a-b)**2)),
                        "camera1_ms": float(np.mean(a**2)), "camera2_ms": float(np.mean(b**2))}
    return rows


def interval(values):
    a = np.array(list(values.values()))
    draws = np.random.default_rng(2101).integers(len(a), size=(20000, len(a)))
    return {"estimate": float(a.mean()), "ci95": np.quantile(a[draws].mean(1), [.025, .975]).tolist(),
            "by_person": values}


def optical_summary(rows):
    def rms(key):
        return float(np.sqrt(np.mean([v[key] for v in rows.values()])))
    return {"ccc": interval({p: v["ccc"] for p, v in rows.items()}),
            "rmse_mps": rms("mse"), "camera_rms_mps": [rms("camera1_ms"), rms("camera2_ms")],
            "person_moments": rows}


def select_references(data, targets):
    both = dual_support(data, targets["mean04"])
    candidates = {name: by_person_optical(y[both], data["person"][both]) for name, y in targets.items()}
    folds = {}
    for p in [*np.unique(data["person"]), None]:
        key = str(p) if p is not None else "default"
        ids = [i for i in candidates["mean04"] if i != str(p)]
        if not ids:
            raise ValueError("No independent source optical reference")
        scores = {name: float(np.mean([rows[i]["ccc"] for i in ids])) for name, rows in candidates.items()}
        folds[key] = {"selected": max(scores, key=scores.get), "candidate_mean_ccc": scores,
                      "source_people": list(map(int, ids)),
                      "source_events": int((both & np.isin(data["person"], list(map(int, ids)))).sum())}
    return {"source_person_moments": candidates, "folds": folds}


def freeze():
    protocol = locked_protocol()
    if digest(OLD) != read_json(RESULTS / "20" / "results.json")["observations_sha256"]:
        raise ValueError("Historical observations differ from the Round 20 scored cache")
    data, targets, counts = load_panel(OLD, 1)
    calib = select_references(data, targets)
    common_meta = {"protocol_sha256": protocol, "source_cache_sha256": digest(OLD),
                   "source_experiments": counts["recordings_in_cache"]}
    write_json(ROUND / "calibration.json", {**common_meta, **calib})
    models = {}
    for key, fold in calib["folds"].items():
        use = np.ones(len(data["room"]), bool) if key == "default" else data["person"] != int(key)
        name = fold["selected"]
        y = targets[name][use, 0]
        if not np.isfinite(y).all():
            raise ValueError("Incomplete source camera 1")
        models[key] = {"reference": name, "train_people": np.unique(data["person"][use]).tolist(),
                       "train_experiments": np.unique(data["experiment"][use]).tolist(),
                       "train_events": int(use.sum()), "bands": {}}
        for i, band in enumerate(BANDS):
            scale, coeff = fit_views(data["rf"][use, i], y, data["person"][use])
            models[key]["bands"][band] = {"scale_hz": scale.tolist(),
                                          "coefficients": {m: coef.tolist() for m, coef in coeff.items()}}
    write_json(ROUND / "source_models.json", {**common_meta, "calibration_sha256": digest(ROUND / "calibration.json"),
                                               "folds": models})


def score_panel(data, targets, counts, models):
    people, swap = data["person"], data["swap"]
    ref = np.full_like(targets["mean04"], np.nan)
    preds = {band: {m: np.full_like(ref[:, 0], np.nan) for m in METHODS} for band in BANDS}
    for person in np.unique(people):
        use = people == person
        fold = models.get(str(person), models["default"])
        if int(person) in fold["train_people"]:
            raise ValueError("Test subject in RF training data")
        ref[use] = targets[fold["reference"]][use]
        for i, band in enumerate(BANDS):
            model = fold["bands"][band]
            z = features(data["rf"][use, i] / model["scale_hz"])
            for name in METHODS:
                preds[band][name][use] = z[name] @ model["coefficients"][name]
    both = dual_support(data, ref)
    np.testing.assert_array_equal(both, dual_support(data, targets["mean04"]))
    counts["dual_events"] = int(both.sum())
    counts["paired_by_activity"] = {str(a): {"all": int((data["activity"] == a).sum()),
                                               "dual": int(((data["activity"] == a) & both).sum())}
                                    for a in np.unique(data["activity"])}
    counts["paired_by_experiment"] = {str(exp): {"all": int((data["experiment"] == exp).sum()),
                                                   "dual": int(((data["experiment"] == exp) & both).sum())}
                                       for exp in counts["recordings_in_cache"]}
    if not both.any():
        return {"coverage": counts, "optical": None, "bands": {}, "gates": {}}
    optical = {}
    for label, y in (("baseline", targets["mean04"]), ("selected", ref)):
        optical[label] = optical_summary(by_person_optical(y[both], people[both]))
    delta = {k: v - optical["baseline"]["ccc"]["by_person"][k]
             for k, v in optical["selected"]["ccc"]["by_person"].items()}
    optical["delta_ccc"] = interval(delta)
    adequate = len(delta) >= 2 and optical["selected"]["ccc"]["ci95"][0] > .5
    bands, gates = {}, {}
    for band, pred in preds.items():
        bands[band] = {}
        for i, cam in enumerate(("camera1", "camera2")):
            bands[band][cam] = summarize(ref[both, i], {m: v[both] for m, v in pred.items()},
                                         {m: v[swap[both]] for m, v in pred.items()}, people[both])
        primary = [camera["targets"]["joint_speed"] for camera in bands[band].values()]
        gates[band] = {"optical": adequate, "repeatable_common": adequate and all(c["common_supported"] for c in primary),
                       "repeatable_link_increment": adequate and all(c["additional_supported"] for c in primary)}
    manifest = {k: data[k].tolist() for k in ("person", "experiment", "time_s", "activity", "swap")}
    manifest["dual"] = both.tolist()
    return {"coverage": counts, "optical": optical, "bands": bands, "gates": gates, "events": manifest}


def score():
    protocol = locked_protocol()
    models = read_json(ROUND / "source_models.json")
    if (models["protocol_sha256"] != protocol or models["calibration_sha256"] != digest(ROUND / "calibration.json")
            or models["source_cache_sha256"] != digest(OLD)):
        raise ValueError("Source model, protocol or calibration has changed")
    qa = read_json(ROUND / "observations_qa.json")
    obs_hash = digest(ROUND / "observations_protocol.md")
    if obs_hash != (ROUND / "observations_protocol.sha256").read_text("ascii").split()[0] or qa["protocol_sha256"] != obs_hash:
        raise ValueError("Fresh observation protocol checksum mismatch")
    addendum = digest(ROUND / "observations_decode_addendum.md")
    if (addendum != (ROUND / "observations_decode_addendum.sha256").read_text("ascii").strip()
            or qa["decode_addendum_sha256"] != addendum
            or qa["acquisition_manifest_sha256"] != digest(ROUND / "operanet_acquisition.json")):
        raise ValueError("Fresh observation decode or acquisition checksum mismatch")
    panels = {}
    for label, cache, room in (("fresh_room1", NEW, 1), ("historical_room2", OLD, 2)):
        data, targets, counts = load_panel(cache, room)
        if set(counts["recordings_in_cache"]) & set(models["source_experiments"]):
            raise ValueError("A source recording has entered the test panel")
        panels[label] = score_panel(data, targets, counts, models["folds"])
    write_json(ROUND / "results.json", {"protocol_sha256": protocol, "models_sha256": digest(ROUND / "source_models.json"),
                                        "source_cache_sha256": models["source_cache_sha256"], "fresh_cache_sha256": digest(NEW),
                                        "observations_protocol_sha256": obs_hash, "decode_addendum_sha256": addendum,
                                        "observations_qa_sha256": digest(ROUND / "observations_qa.json"), "panels": panels})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score"))
    stage = parser.parse_args().stage
    if stage == "freeze":
        freeze()
    else:
        score()
