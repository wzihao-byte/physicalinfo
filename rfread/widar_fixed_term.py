"""Isolate the source-template contribution to the three-to-three Wi-Fi predictor."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .widar_confirmation import RESULTS
from .widar_joint_views import fit_joint, interval
from .widar_latent_traces import lookup, read_cohort

ROUND = RESULTS / "17"
HISTORY = {
    "seen": (RESULTS / "13" / "room1panel.npz", [1, 2]),
    "clap": (RESULTS / "15" / "room1clap.npz", [3]),
    "slide": (RESULTS / "16" / "room1slide.npz", [4]),
}
PANEL = tuple(range(10, 18))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def source_state(high, *, exclude_subject=None):
    paths = (RESULTS / "06" / "observations.npz", RESULTS / "07" / "confirmation.npz")
    cohorts = [read_cohort(p, 4, high, eligible_windows=5) for p in paths]
    source = {k: np.concatenate([c[k] for c in cohorts]) for k in ("ids", "trace", "keys", "person", "gesture")}
    np.testing.assert_array_equal(np.unique(source["person"]), [1, 2, 3, 4, 6])
    np.testing.assert_array_equal(np.unique(source["gesture"]), [1, 2])
    if len(source["ids"]) != 188 or len(set(source["ids"])) != 188:
        raise ValueError("Unexpected source cohort.")
    if exclude_subject is not None:
        keep = source["person"] != exclude_subject
        if keep.all() or not keep.any():
            raise ValueError("Invalid source subject exclusion.")
        source = {key: value[keep] for key, value in source.items()}
    table, sd, fitted = fit_joint(source["trace"], source["keys"])
    layouts = []
    for opened, held, direct, posterior in fitted:
        encoder, decoder = posterior[3]
        scale = sd[held, None] / sd[opened]
        layouts.append({"opened": opened.tolist(), "held": held.tolist(),
                        "ppca_hz_map": ((decoder @ encoder) * scale).tolist(),
                        "ridge_hz_map": (direct["ridge"] * scale).tolist()})
    return {"source_ids": source["ids"].tolist(), "layouts": layouts,
            "templates": [{"key": [int(x) for x in key], "value": value.tolist()} for key, value in table.items()]}


def predict_parts(trace, template, swap, layout, calibrated_weights):
    opened, held = layout["opened"], layout["held"]
    k = np.asarray(layout["ppca_hz_map"])
    ridge = np.asarray(layout["ridge_hz_map"])
    x = trace[:, opened]
    d = k @ x
    ref = template[:, held]
    f = ref - k @ template[:, opened]
    ridge_d = ridge @ x
    out = {"zero": np.zeros_like(d), "template": ref, "fixed_only": f, "ridge_removed": ridge_d,
           "ridge_original": ridge_d + (ref - ridge @ template[:, opened])}
    weights = {"removed": 0.0, "half": 0.5, "original": 1.0}
    if calibrated_weights is not None:
        weights["calibrated"] = calibrated_weights
    shifted = np.roll(d, 2, axis=-1)
    for name, w in weights.items():
        out[name] = d + w * f
        out[name + "_swap"] = d[swap] + w * f
        out[name + "_shift"] = shifted + w * f
    return out


def collect(data, state, weights):
    template = lookup({tuple(t["key"]): np.asarray(t["value"]) for t in state["templates"]}, data["keys"])
    swap, trace = data["swap"], data["trace"]
    for k in ("person", "keys", "gesture", "session"):
        np.testing.assert_array_equal(data[k][swap], data[k])
    if np.any(swap == np.arange(len(swap))):
        raise ValueError("Invalid paired-event exchange.")
    w = None if weights is None else np.array([weights[str(p)] for p in data["person"]])[:, None, None]
    errors, energy, alignment = {}, [], []
    for layout in state["layouts"]:
        h = layout["held"]
        pred = predict_parts(trace, template, swap, layout, w)
        hidden = trace.copy()
        hidden[:, h] = np.nan
        masked = predict_parts(hidden, template, swap, layout, w)
        y = trace[:, h]
        for name, values in pred.items():
            np.testing.assert_array_equal(values, masked[name])
            np.testing.assert_allclose(values.mean(axis=-1), 0, atol=1e-10)
            errors.setdefault(name, []).append((y - values)**2)
        f = pred["fixed_only"]
        en, cross = f**2, 2 * (y - pred["removed"]) * f
        np.testing.assert_allclose(errors["original"][-1] - errors["removed"][-1], en - cross, atol=1e-10)
        energy.append(en)
        alignment.append(cross)
    return {k: np.stack(v, axis=1) for k, v in errors.items()}, np.stack(energy, 1), np.stack(alignment, 1)


def analyze(path, gestures, high, state, weights=None):
    data = read_cohort(path, 4, high, eligible_windows=4)
    np.testing.assert_array_equal(np.unique(data["session"]), ["20181130"])
    np.testing.assert_array_equal(np.unique(data["gesture"]), gestures)
    people, counts = np.unique(data["person"], return_counts=True)
    if not set(people).issubset(PANEL) or set(data["ids"]) & set(state["source_ids"]):
        raise ValueError("Unexpected test cohort.")
    errors, energy, cross = collect(data, state, weights)
    masks = [data["person"] == p for p in people]
    draws = np.random.default_rng(1701).integers(len(people), size=(20000, len(people)))
    # event x layout x hidden receiver x time; held indexes depend on layout.
    layout_mse = {k: np.stack([v[m].mean(axis=(0, 3)) for m in masks]) for k, v in errors.items()}
    mse = {k: v.mean(axis=(1, 2)) for k, v in layout_mse.items()}
    worst = {k: np.array([np.sqrt(v[m].mean(3)).max(2).mean() for m in masks]) for k, v in errors.items()}
    parts = {k: interval(np.array([v[m].mean() for m in masks]), draws, people)
             for k, v in (("energy", energy), ("twice_alignment", cross))}
    contrasts = {}
    for name in ("removed", "half", "original", "calibrated"):
        if name not in mse:
            continue
        for b in ("zero", "original", "template", "ridge_removed", name + "_swap", name + "_shift"):
            if name == b:
                continue
            label = b.removeprefix(name + "_")
            contrasts[f"{name}_vs_{label}"] = interval(mse[b] - mse[name], draws, people)
        contrasts[f"worst_{name}_vs_zero"] = interval(worst["zero"] - worst[name], draws, people)
    contrasts["worst_removed_vs_original"] = interval(worst["original"] - worst["removed"], draws, people)
    for comparison in ("removed", "half"):
        if "calibrated" in mse:
            contrasts["calibrated_vs_" + comparison] = interval(mse[comparison] - mse["calibrated"], draws, people)
    by_layout = []
    for i, layout in enumerate(state["layouts"]):
        row = {"open_rx": [u + 1 for u in layout["opened"]], "held_rx": [u + 1 for u in layout["held"]]}
        for name in ("removed", "half", "original", "calibrated"):
            if name in mse:
                row[name + "_vs_zero_hz2"] = (layout_mse["zero"][:, i] - layout_mse[name][:, i]).mean(0).tolist()
        row["removed_vs_original_hz2"] = (layout_mse["original"][:, i] - layout_mse["removed"][:, i]).mean(0).tolist()
        by_layout.append(row)
    criteria = ["removed_vs_zero", "removed_vs_template", "removed_vs_swap", "removed_vs_shift", "worst_removed_vs_zero"]
    return {
        "event_ids": data["ids"].tolist(), "events": len(data["ids"]),
        "events_by_person": dict(zip(map(str, people), counts.tolist())),
        "rmse_hz": {k: float(np.sqrt(v.mean())) for k, v in mse.items()},
        "worst_rmse_hz": {k: float(v.mean()) for k, v in worst.items()},
        "decomposition": parts, "contrasts": contrasts, "by_layout": by_layout,
        "all_three_improved_layouts": {k: sum(min(r[k + "_vs_zero_hz2"]) > 0 for r in by_layout)
                                       for k in ("removed", "half", "original", "calibrated") if k in mse},
        "removal_supported": contrasts["removed_vs_original"]["ci95"][0] > 0,
        "joint_prediction_supported": all(contrasts[k]["ci95"][0] > 0 for k in criteria),
    }


def calibrate(history):
    weights, donor_ids = {}, {}
    for p in PANEL:
        terms = []
        donor_ids[str(p)] = {}
        for gesture in ("clap", "slide"):
            part = history[gesture]["decomposition"]
            donors = sorted(set(part["energy"]["by_person"]) - {str(p)}, key=int)
            donor_ids[str(p)][gesture] = donors
            if not donors:
                raise ValueError("No independent historical donors.")
            terms.append([np.mean([part[k]["by_person"][d] for d in donors]) for k in ("energy", "twice_alignment")])
        energy, cross = np.mean(terms, axis=0)
        weights[str(p)] = float(np.clip(cross / (2 * energy), 0, 1)) if energy > 0 else 0.0
    return weights, donor_ids


def prepare(protocol_hash, calibration_path):
    previous = json.loads((RESULTS / "16" / "results.json").read_text(encoding="utf8"))
    bands = {}
    for high in (60, 45):
        state = source_state(high)
        old = previous["bands"][str(high)]
        np.testing.assert_array_equal(state["source_ids"], old["source_ids"])
        history = {label: analyze(path, gestures, high, state) for label, (path, gestures) in HISTORY.items()}
        for label, score in history.items():
            np.testing.assert_array_equal(score["event_ids"], old[label]["event_ids"])
            for now, prior in (("original", "rank3"), ("original_swap", "rank3_swap"), ("ridge_original", "ridge")):
                for field in ("rmse_hz", "worst_rmse_hz"):
                    np.testing.assert_allclose(score[field][now], old[label][field][prior], rtol=0, atol=1e-10)
        weights, donors = calibrate(history)
        bands[str(high)] = {"source_state": state, "history": history, "weights": weights, "donors": donors}
    write_json(calibration_path, {"protocol_sha256": protocol_hash, "bands": bands})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "test", "all"), default="all")
    parser.add_argument("--calibration", type=Path, default=ROUND / "calibration.json")
    parser.add_argument("--out", type=Path, default=ROUND / "results.json")
    args = parser.parse_args()
    protocol_hash = digest(ROUND / "protocol.md")
    if (ROUND / "protocol.sha256").read_text("ascii").split()[0].lower() != protocol_hash:
        raise ValueError("Protocol checksum mismatch.")
    if args.stage in ("prepare", "all"):
        prepare(protocol_hash, args.calibration)
    if args.stage == "prepare":
        print("Saved source models and historical calibration:", digest(args.calibration))
        return
    calibration = json.loads(args.calibration.read_text(encoding="utf8"))
    if calibration["protocol_sha256"] != protocol_hash:
        raise ValueError("The historical calibration refers to a different protocol.")
    bands = {}
    for high, saved in calibration["bands"].items():
        score = analyze(ROUND / "room1drawo.npz", [5], int(high), saved["source_state"], saved["weights"])
        if any(set(score["event_ids"]) & set(old["event_ids"]) for old in saved["history"].values()):
            raise ValueError("New gesture overlaps a historical event.")
        bands[high] = {"drawo": score, "weights": saved["weights"]}
    write_json(args.out, {"protocol_sha256": protocol_hash, "calibration_sha256": digest(args.calibration), "bands": bands})
    print("Scored new Draw-O events:", bands["60"]["drawo"]["events"])


if __name__ == "__main__":
    main()
