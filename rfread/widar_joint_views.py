"""Estimate one latent trajectory from three open receivers and predict three withheld receivers."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from .widar_confirmation import RESULTS
from .widar_holdout import RIDGE
from .widar_latent_traces import (RANKS, fit_model, lookup, losses, ppca_loadings,
                                  read_cohort, source_statistics)

ROUND = RESULTS / "16"
LAYOUTS = tuple(itertools.combinations(range(6), 3))


def fit_joint(trace, keys):
    table, sd, cov = source_statistics(trace, keys)
    eig, vec = np.linalg.eigh(cov)
    factors = {k: ppca_loadings(eig, vec, k) for k in RANKS}
    layouts = []
    for subset in LAYOUTS:
        opened = np.asarray(subset)
        held = np.setdiff1d(np.arange(6), opened)
        c_oo, c_oh = cov[np.ix_(opened, opened)], cov[np.ix_(opened, held)]
        direct = {"covariance": np.linalg.solve(c_oo, c_oh).T,
                  "ridge": np.linalg.solve(c_oo + RIDGE * np.eye(len(opened)), c_oh).T}
        posterior = {}
        for k, (w, noise) in factors.items():
            w_o = w[opened]
            encoder = np.linalg.solve(w_o.T @ w_o + noise * np.eye(k), w_o.T)
            decoder = w[held]
            # Separate check via Gaussian block conditioning.
            c = w @ w.T + noise * np.eye(len(sd))
            conditional = np.linalg.solve(c[np.ix_(opened, opened)], c[np.ix_(opened, held)]).T
            np.testing.assert_allclose(decoder @ encoder, conditional, atol=1e-10)
            posterior[k] = (encoder, decoder)
        layouts.append((opened, held, direct, posterior))
    return table, sd, layouts


def predict(layout, sd, trace, template, swap):
    opened, held, direct, posterior = layout
    x = (trace[:, opened] - template[:, opened]) / sd[opened, None]
    base, scale = template[:, held], sd[held, None]
    out = {"zero": np.zeros_like(base), "template": base, "mean": base + scale * x.mean(axis=1, keepdims=True)}
    for name, coef in direct.items():
        out[name] = base + scale * (coef @ x)
    for k, (encoder, decoder) in posterior.items():
        latent = encoder @ x
        out[f"rank{k}"] = base + scale * (decoder @ latent)
        if k >= 2:
            out[f"rank{k}_swap"] = base + scale * (decoder @ latent[swap])
            out[f"rank{k}_shift"] = base + scale * (decoder @ np.roll(latent, 2, axis=2))
    return out


def score_events(model, data, five_model):
    table, sd, layouts = model
    trace, swap = data["trace"], data["swap"]
    ref = lookup(table, data["keys"])
    for key in ("keys", "gesture", "person", "session"):
        np.testing.assert_array_equal(data[key][swap], data[key])
    if np.any(swap == np.arange(len(swap))):
        raise ValueError("Exchange must use a different event.")
    five = losses(five_model, trace, data["keys"])["rank3"]
    loss = {}
    for layout in layouts:
        _, held, _, _ = layout
        estimates = predict(layout, sd, trace, ref, swap)
        unseen = trace.copy()
        unseen[:, held] = np.nan
        checked = predict(layout, sd, unseen, ref, swap)
        for name, value in estimates.items():
            np.testing.assert_array_equal(value, checked[name])
            np.testing.assert_allclose(value.mean(axis=2), 0, atol=1e-10)
            loss.setdefault(name, []).append((trace[:, held] - value)**2)
        # This reference has five open receivers for each output, a different information budget.
        loss.setdefault("five_view_rank3", []).append(five[:, held])
    return {k: np.stack(v, axis=1) for k, v in loss.items()}


def interval(diff, samples, people):
    return {"estimate": float(diff.mean()),
            "ci95": np.quantile(diff[samples].mean(axis=1), [0.025, 0.975]).tolist(),
            "by_person": dict(zip(map(str, people), diff.tolist()))}


def joint_summary(data, loss):
    people, counts = np.unique(data["person"], return_counts=True)
    masks = [data["person"] == p for p in people]
    draws = np.random.default_rng(1601).integers(len(people), size=(20000, len(people)))
    # Each array is event x directed layout x hidden receiver x time.
    layout_mse = {k: np.stack([v[m].mean(axis=(0, 3)) for m in masks]) for k, v in loss.items()}
    mses = {k: v.mean(axis=(1, 2)) for k, v in layout_mse.items()}
    worst = {k: np.array([np.sqrt(v[m].mean(axis=3)).max(axis=2).mean() for m in masks])
             for k, v in loss.items()}
    contrasts = {f"ridge_vs_{b}": interval(mses[b] - mses["ridge"], draws, people) for b in ("zero", "template")}
    decisions = {}
    for rank in ("rank2", "rank3"):
        for name in ("zero", "template", "mean", "ridge", "covariance", "swap", "shift", "five_view_rank3"):
            baseline = rank + "_" + name if name in ("swap", "shift") else name
            contrasts[f"{rank}_vs_{name}"] = interval(mses[baseline] - mses[rank], draws, people)
            contrasts[f"worst_{rank}_vs_{name}"] = interval(worst[baseline] - worst[rank], draws, people)
        for base in ("zero", "template"):
            margin = 0.1 * mses[base] + 0.9 * mses["ridge"] - mses[rank]
            contrasts[f"{rank}_retention_{base}"] = interval(margin, draws, people)
        prediction_keys = [f"{rank}_vs_{k}" for k in ("zero", "template", "swap", "shift")]
        prediction_keys.append(f"worst_{rank}_vs_zero")
        retention_keys = [f"{rank}_retention_{k}" for k in ("zero", "template")]
        decisions[rank] = {
            "joint_prediction": all(contrasts[k]["ci95"][0] > 0 for k in prediction_keys),
            "retention": (all(contrasts[f"ridge_vs_{k}"]["estimate"] > 0 for k in ("zero", "template"))
                          and all(contrasts[k]["ci95"][0] > 0 for k in retention_keys)),
        }
    contrasts["rank3_vs_rank2"] = interval(mses["rank2"] - mses["rank3"], draws, people)
    by_layout = []
    average = {k: v.mean(axis=0) for k, v in layout_mse.items()}
    for idx, subset in enumerate(LAYOUTS):
        held = sorted(set(range(6)) - set(subset))
        row = {"open_rx": [r + 1 for r in subset], "held_rx": [r + 1 for r in held],
               "rmse_hz": {k: float(np.sqrt(v[idx].mean())) for k, v in average.items()}}
        for rank in ("rank2", "rank3"):
            row[rank + "_gain_vs_zero_by_held_hz2"] = (average["zero"][idx] - average[rank][idx]).tolist()
        by_layout.append(row)
    return {
        "events": len(data["ids"]), "event_ids": data["ids"].tolist(),
        "events_by_person": dict(zip(map(str, people), counts.tolist())),
        "rmse_hz": {k: float(np.sqrt(v.mean())) for k, v in mses.items()},
        "worst_rmse_hz": {k: float(v.mean()) for k, v in worst.items()}, "contrasts": contrasts,
        "by_layout": by_layout, "criteria": decisions,
        "all_three_improved_layout_count": {
            rank: sum(min(row[rank + "_gain_vs_zero_by_held_hz2"]) > 0 for row in by_layout)
            for rank in ("rank2", "rank3")},
    }


def run_band(high):
    source_paths = (RESULTS / "06" / "observations.npz", RESULTS / "07" / "confirmation.npz")
    cohorts = [read_cohort(path, 4, high, eligible_windows=5) for path in source_paths]
    src = {k: np.concatenate([c[k] for c in cohorts]) for k in ("ids", "trace", "keys", "person", "gesture", "session")}
    np.testing.assert_array_equal(np.unique(src["gesture"]), [1, 2])
    np.testing.assert_array_equal(np.unique(src["person"]), [1, 2, 3, 4, 6])
    if len(set(src["ids"])) != 188:
        raise ValueError("Unexpected training event count.")
    model = fit_joint(src["trace"], src["keys"])
    five = fit_model(src["trace"], src["keys"])
    out = {"source_ids": src["ids"].tolist()}
    for label, path, gestures in (("seen", RESULTS / "13" / "room1panel.npz", [1, 2]),
                                  ("clap", RESULTS / "15" / "room1clap.npz", [3]),
                                  ("slide", ROUND / "room1slide.npz", [4])):
        data = read_cohort(path, 4, high, eligible_windows=4)
        np.testing.assert_array_equal(np.unique(data["session"]), ["20181130"])
        np.testing.assert_array_equal(np.unique(data["gesture"]), gestures)
        if not set(data["person"]).issubset(range(10, 18)) or set(data["person"]) & set(src["person"]):
            raise ValueError("Unexpected target subject.")
        out[label] = joint_summary(data, score_events(model, data, five))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROUND / "results.json")
    args = parser.parse_args()
    digest = hashlib.sha256((ROUND / "protocol.md").read_bytes()).hexdigest()
    if digest != (ROUND / "protocol.sha256").read_text("ascii").split()[0].lower():
        raise ValueError("Protocol checksum mismatch.")
    result = {"protocol_sha256": digest, "bands": {str(h): run_band(h) for h in (60, 45)}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print("Slide events scored:", result["bands"]["60"]["slide"]["events"])


if __name__ == "__main__":
    main()
