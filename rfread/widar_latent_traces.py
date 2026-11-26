"""Predict within-event receiver RMS traces from a source-trained shared latent model."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .widar_capped_transfer import rms_frequency
from .widar_confirmation import RESULTS
from .widar_holdout import RIDGE, paired_cohort

ROUND = RESULTS / "15"
RANKS = (1, 2, 3)


def read_cohort(path, nwin, band, *, eligible_windows):
    with np.load(path, allow_pickle=False) as raw:
        keys = {k: raw[k] for k in ("subject", "session", "position", "orientation", "gesture", "repetition")}
        ids, swap, _ = paired_cohort({**keys, "valid": raw["valid"][:, :, :eligible_windows]})
        power = raw["power"][ids, :, :nwin, :]
        rms = rms_frequency({"power": power, "freq_hz": raw["freq_hz"]}, band)
        np.testing.assert_allclose(raw["centers_s"][:nwin], [0.25, 0.45, 0.65, 0.85, 1.05][:nwin])
        np.testing.assert_array_equal(raw["receiver_id"], np.arange(1, 7))
        return {"trace": rms - rms.mean(axis=2, keepdims=True),
                "keys": np.column_stack([keys[k][ids] for k in ("position", "orientation")]),
                "person": keys["subject"][ids], "ids": raw["event_id"][ids],
                "session": keys["session"][ids], "gesture": keys["gesture"][ids],
                "repetition": keys["repetition"][ids], "swap": swap}


def lookup(table, keys):
    return np.stack([table[tuple(k)] for k in keys])


def source_statistics(trace, keys):
    table = {tuple(k): trace[np.all(keys == k, axis=1)].mean(0) for k in np.unique(keys, axis=0)}
    residual = trace - lookup(table, keys)
    sd = residual.std(axis=(0, 2))
    if np.any(sd <= 1e-10):
        raise ValueError("Degenerate source receiver.")
    samples = (residual / sd[None, :, None]).transpose(0, 2, 1).reshape(-1, len(sd))
    cov = samples.T @ samples / len(samples)
    return table, sd, cov


def ppca_loadings(eig, vec, rank):
    noise = eig[:-rank].mean()
    w = vec[:, -rank:] * np.sqrt(np.maximum(0, eig[-rank:] - noise))
    return w, noise


def fit_model(trace, keys):
    table, sd, cov = source_statistics(trace, keys)
    eig, vec = np.linalg.eigh(cov)
    covariances = {"covariance": cov, "ridge": cov + RIDGE * np.eye(len(sd))}
    for k in RANKS:
        w, noise = ppca_loadings(eig, vec, k)
        covariances[f"rank{k}"] = w @ w.T + noise * np.eye(len(sd))
    weights = {name: [] for name in covariances}
    for h in range(len(sd)):
        other = np.arange(len(sd)) != h
        for name, matrix in covariances.items():
            weights[name].append(np.linalg.solve(matrix[np.ix_(other, other)], matrix[other, h]))
    return table, sd, weights, eig[::-1].tolist()


def predict_hidden(model, template, trace, h, swap=None, rank=None):
    """Compute hidden channel h using only the other five. All predictions are signed deviations."""
    _, sd, weights, _ = model
    other = np.arange(len(sd)) != h
    opened = (trace[:, other] - template[:, other]) / sd[other][None, :, None]
    ref = template[:, h]
    out = {"zero": np.zeros_like(ref), "template": ref, "mean": ref + sd[h] * opened.mean(axis=1)}
    for name, links in weights.items():
        out[name] = ref + sd[h] * np.einsum("i,nit->nt", links[h], opened)
    if swap is not None:
        w = weights[f"rank{rank}"][h]
        out["swap"] = ref + sd[h] * np.einsum("i,nit->nt", w, opened[swap])
        out["shift"] = ref + sd[h] * np.einsum("i,nit->nt", w, np.roll(opened, 2, axis=2))
    return out


def losses(model, trace, keys, swap=None, rank=None):
    template = lookup(model[0], keys)
    if swap is not None:
        np.testing.assert_array_equal(keys[swap], keys)
    errors = {}
    for h in range(trace.shape[1]):
        pred = predict_hidden(model, template, trace, h, swap, rank)
        if swap is not None:
            masked = trace.copy()
            masked[:, h] = np.nan
            check = predict_hidden(model, template, masked, h, swap, rank)
            for name in pred:
                np.testing.assert_array_equal(pred[name], check[name])
        for name, value in pred.items():
            np.testing.assert_allclose(value.mean(axis=1), 0, atol=1e-10)
            errors.setdefault(name, []).append((trace[:, h] - value)**2)
    return {k: np.stack(v, axis=1) for k, v in errors.items()}


def select_rank(source):
    people = source["person"]
    folds = {}
    for p in np.unique(people):
        held = people == p
        fitted = fit_model(source["trace"][~held], source["keys"][~held])
        err = losses(fitted, source["trace"][held], source["keys"][held])
        folds[str(p)] = {name: float(value.mean()) for name, value in err.items()}
    mse = {k: np.mean([f[k] for f in folds.values()]) for k in next(iter(folds.values()))}
    threshold = 0.1 * mse["template"] + 0.9 * mse["ridge"]
    passed = [k for k in RANKS if mse[f"rank{k}"] <= threshold and mse["template"] > mse["ridge"]]
    selected = min(passed) if passed else min(RANKS, key=lambda k: mse[f"rank{k}"])
    return selected, {"any_rank_passed": bool(passed), "mse_hz2": mse, "fold_mse_hz2": folds}


def summarize(err, people, selected, take):
    people = people[take]
    names, counts = np.unique(people, return_counts=True)
    sample = np.random.default_rng(1501).integers(len(names), size=(20000, len(names)))
    mse = {k: np.stack([v[take][people == p].mean(axis=(0, 2)) for p in names]) for k, v in err.items()}
    latent = mse[f"rank{selected}"]
    differences = {f"vs_{k}": mse[k] - latent for k in (
        "zero", "template", "mean", "ridge", "covariance", "swap", "shift")}
    differences["ridge_vs_template"] = mse["template"] - mse["ridge"]
    differences["retention_margin"] = 0.1 * mse["template"] + 0.9 * mse["ridge"] - latent
    contrasts = {}
    for key, values in differences.items():
        by_person = values.mean(axis=1)
        contrasts[key] = {
            "gain_hz2": float(by_person.mean()),
            "ci95_hz2": np.quantile(by_person[sample].mean(axis=1), [0.025, 0.975]).tolist(),
            "by_person": dict(zip(map(str, names), by_person.tolist())), "by_rx_hz2": values.mean(0).tolist(),
        }
    denominator = differences["ridge_vs_template"].mean()
    return {"events": int(take.sum()), "events_by_person": dict(zip(map(str, names), counts.tolist())),
            "rmse_hz": {k: float(np.sqrt(v.mean())) for k, v in mse.items()}, "contrasts": contrasts,
            "retained_fraction": float(differences["vs_template"].mean() / denominator) if denominator > 0 else None}


def evaluate(train_paths, test_paths, band, horizon, full_clap_ids=None):
    cohorts = [read_cohort(p, horizon, band, eligible_windows=5) for p in train_paths]
    source = {k: np.concatenate([c[k] for c in cohorts]) for k in ("trace", "keys", "person", "ids", "gesture", "session")}
    np.testing.assert_array_equal(np.unique(source["gesture"]), [1, 2])
    selected, selection = select_rank(source)
    model = fit_model(source["trace"], source["keys"])
    out = {"source_ids": source["ids"].tolist(), "selected_rank": selected, "source_selection": selection,
           "spectrum_eigenvalues": model[3], "source_link_scales_hz": model[1].tolist()}
    cached = {}
    for name, path in test_paths.items():
        d = read_cohort(path, horizon, band, eligible_windows=horizon)
        np.testing.assert_array_equal(np.unique(d["session"]), ["20181130"])
        np.testing.assert_array_equal(np.unique(d["gesture"]), [3] if name == "clap" else [1, 2])
        if np.intersect1d(d["person"], source["person"]).size or np.intersect1d(d["session"], source["session"]).size:
            raise ValueError("Source and destination overlap.")
        np.testing.assert_array_equal(d["person"][d["swap"]], d["person"])
        np.testing.assert_array_equal(d["gesture"][d["swap"]], d["gesture"])
        err = losses(model, d["trace"], d["keys"], d["swap"], selected)
        out[name] = summarize(err, d["person"], selected, np.ones(len(d["person"]), dtype=bool))
        out[name]["event_ids"] = d["ids"].tolist()
        cached[name] = d, err
    seen, serr = cached["seen"]
    clap, cerr = cached["clap"]
    out["seen_on_clap_people"] = summarize(serr, seen["person"], selected, np.isin(seen["person"], clap["person"]))
    if full_clap_ids is not None:
        take = np.isin(clap["ids"], full_clap_ids)
        np.testing.assert_array_equal(np.sort(clap["ids"][take]), np.sort(full_clap_ids))
        out["four_on_five_clap_ids"] = summarize(cerr, clap["person"], selected, take)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROUND / "results.json")
    args = parser.parse_args()
    checks = {}
    for name in ("protocol", "coverage_amendment"):
        checks[name] = hashlib.sha256((ROUND / (name + ".md")).read_bytes()).hexdigest()
        if checks[name] != (ROUND / (name + ".sha256")).read_text("ascii").split()[0].lower():
            raise ValueError(f"Checksum mismatch: {name}")
    source = (RESULTS / "06" / "observations.npz", RESULTS / "07" / "confirmation.npz")
    tests = {"seen": RESULTS / "13" / "room1panel.npz", "clap": ROUND / "room1clap.npz"}
    bands = {str(high): evaluate(source, tests, high, 5) for high in (60, 45)}
    shorter = evaluate(source, tests, 60, 4, bands["60"]["clap"]["event_ids"])
    result = {"sha256": checks, "bands": bands, "four_window": {"60": shorter}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(f"Clap matched events: {bands['60']['clap']['events']} (five windows), {shorter['clap']['events']} (four).")


if __name__ == "__main__":
    main()
