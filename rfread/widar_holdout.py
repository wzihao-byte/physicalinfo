"""Predict a Widar3.0 spectrum from the other receivers of a held-out event."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROUND = ROOT / "results" / "physical_cycles" / "06"
RIDGE = 0.25
GEOMETRY_RIDGE = 0.05
BOOTSTRAP = 5000


def paired_cohort(data):
    """Use complete six-link events and derive a within-condition event exchange."""
    valid = data["valid"].all(axis=(1, 2))
    keys = np.column_stack([data[k] for k in ("subject", "session", "position", "orientation", "gesture")])
    candidates = np.unique(keys[valid], axis=0)
    keep, swaps, clusters = [], [], []
    for key in candidates:
        ids = np.flatnonzero(valid & (keys == key).all(axis=1))
        if len(ids) >= 2:
            ids = ids[np.argsort(data["repetition"][ids])]
            keep.extend(ids)
            swaps.extend(np.roll(ids, 1))
            clusters.extend([len(keep) - len(ids)] * len(ids))
    if not keep:
        raise ValueError("No matching complete events survive six-link eligibility.")
    if len(set(keep)) != len(keep):
        raise ValueError("Repeated event IDs in paired cohort.")
    mapped = {int(source): j for j, source in enumerate(keep)}
    return np.asarray(keep), np.array([mapped[other] for other in swaps]), np.asarray(clusters)


def normalize(a):
    a = np.maximum(a, 0)
    mass = a.sum(axis=-1, keepdims=True)
    if np.any(mass <= 0):
        raise ValueError("Spectrum has no mass.")
    return a / mass


def w1(target, prediction, freq):
    return (np.abs(np.cumsum(target - prediction, axis=-1)[..., :-1]) * np.diff(freq)).sum(-1)


def geometry(data, inputs):
    p = data["position_xy_m"][inputs]
    tx = p - data["transmitter_xy_m"]
    rx = p[:, None] - data["receiver_xy_m"]
    return tx[:, None] / np.linalg.norm(tx, axis=-1)[:, None, None] + rx / np.linalg.norm(
        rx, axis=-1, keepdims=True)


def centroid_prediction(a, other_links, hidden, observed, wrong=False):
    # A global common RF sign cancels. Mixed link-specific signs violate this model.
    seen = a[:, np.roll(other_links, 1) if wrong else other_links]
    gram = np.einsum("nli,nlj->nij", seen, seen)
    weight = np.linalg.solve(gram + GEOMETRY_RIDGE * np.eye(2), a[:, hidden, :, None])
    projected = (seen @ weight).squeeze(-1)
    return np.einsum("nl,nlt->nt", projected, observed)


def matching_template(values, metadata, train, query):
    """Per-window training-only template with condition and gesture fallbacks."""
    global_mean = values[train].mean(0)
    level_keys = (metadata, metadata[:, (0, 1)], metadata[:, :1])
    tables = []
    for keys in level_keys:
        rows = {}
        for k in np.unique(keys[train], axis=0):
            match = train[(keys[train] == k).all(axis=1)]
            rows[tuple(k)] = values[match].mean(0)
        tables.append(rows)
    result = np.empty((len(query), *values.shape[1:]))
    for j, i in enumerate(query):
        result[j] = next((table[tuple(keys[i])] for keys, table in zip(level_keys, tables)
                          if tuple(keys[i]) in table), global_mean)
    return result


def linear_map(x, y, penalty):
    """Train-standardized ridge with mean-loss penalty and an unpenalized intercept."""
    x = x.reshape(-1, x.shape[-1])
    y = y.reshape(len(x), -1)
    center = x.mean(0)
    sd = np.maximum(x.std(0), 0.0001)
    fit = (x - center) / sd
    gram = fit.T @ fit / len(fit)
    weights = np.linalg.solve(gram + penalty * np.eye(gram.shape[0]), fit.T @ (y - y.mean(0)) / len(fit))
    return lambda z: ((z - center) / sd) @ weights + y.mean(0)


def spectral_features(pdf, freq):
    masks = (np.floor((freq + 60) / 10).astype(int)[:, None] == np.arange(13))
    return np.concatenate((pdf @ masks, (pdf @ freq)[..., None], (pdf @ np.abs(freq))[..., None]), -1)


def spectrum_ridge(pdf, base, freq, other, hidden, train, query):
    """Fit on the training receiver targets and predict using only observed test receivers."""
    observed = spectral_features(pdf[:, other], freq) - spectral_features(base[:, other], freq)
    X = observed.transpose(0, 2, 1, 3).reshape(len(pdf), pdf.shape[2], -1)
    learned = linear_map(X[train], pdf[train, hidden] - base[train, hidden], RIDGE)
    proposal = np.maximum(0, base[query, hidden] + learned(X[query]))
    mass = proposal.sum(-1, keepdims=True)
    return np.divide(proposal, mass, out=base[query, hidden].copy(), where=mass > 0)


def methods(pdf, freqs, a, groups, test, train, swap, hidden):
    other = np.delete(np.arange(6), hidden)
    base = matching_template(pdf, groups, train, np.arange(len(pdf)))
    target = pdf[test, hidden]
    proposal = spectrum_ridge(pdf, base, freqs, other, hidden, train, np.r_[test, swap[test]])
    pred = {"template": base[test, hidden], "ridge_spectrum": proposal[:len(test)],
            "ridge_swap": proposal[len(test):]}

    loss = {}
    for name, p in pred.items():
        loss[name] = {"w1": w1(target, p, freqs),
                      "signed_sse": ((target - p) @ freqs) ** 2,
                      "unsigned_sse": ((target - p) @ np.abs(freqs)) ** 2}
    f = pdf @ freqs
    truth = f[test, hidden]
    test_geometry = a[test]
    for name, obs, wrong in (("geometry", test, False), ("geometry_swap", swap[test], False),
                             ("geometry_wrong", test, True)):
        p = centroid_prediction(test_geometry, other, hidden, f[obs][:, other], wrong)
        loss[name] = {"signed_sse": (truth - p) ** 2}
    loss["zero_signed"] = {"signed_sse": truth ** 2}
    return loss


def paired_interval(gain, subject, groups):
    """Resample full matched conditions within each held-out participant."""
    distinct = np.unique(groups)
    sums = np.array([gain[groups == group].sum() for group in distinct])
    sizes = np.array([gain[groups == group].size for group in distinct])
    strata = np.array([subject[np.flatnonzero(groups == group)[0]] for group in distinct])
    rng = np.random.default_rng(714)
    draws = np.concatenate([rng.choice(np.flatnonzero(strata == user),
                                      size=(BOOTSTRAP, int((strata == user).sum())))
                            for user in np.unique(strata)], axis=1)
    return np.quantile(sums[draws].sum(axis=1) / sizes[draws].sum(axis=1), [0.025, 0.975]).tolist()


def pack_scores(loss, subject, groups):
    output = {"metrics": {}, "comparisons": {}}
    for name, scores in loss.items():
        output["metrics"][name] = {
            key: float(values.mean() if key == "w1" else np.sqrt(values.mean()))
            for key, values in scores.items()
        }
    for a, b, key in (("template", "ridge_spectrum", "w1"), ("ridge_swap", "ridge_spectrum", "w1"),
                      ("template", "ridge_spectrum", "unsigned_sse"),
                      ("ridge_swap", "ridge_spectrum", "unsigned_sse"),
                      ("template", "ridge_spectrum", "signed_sse"),
                      ("ridge_swap", "ridge_spectrum", "signed_sse"),
                      ("template", "geometry", "signed_sse"), ("zero_signed", "geometry", "signed_sse"),
                      ("geometry_swap", "geometry", "signed_sse"), ("geometry_wrong", "geometry", "signed_sse")):
        gain = loss[a][key] - loss[b][key]
        output["comparisons"][f"{b}_vs_{a}/{key}"] = {
            "mean_gain": float(gain.mean()), "relative_loss_reduction": float(gain.mean() / loss[a][key].mean()),
            "conditional_group_bootstrap_ci95": paired_interval(gain, subject, groups),
            "gain_by_subject": {str(s): float(gain[subject == s].mean()) for s in np.unique(subject)},
        }
    return output


def evaluate(data):
    keep, swap, clusters = paired_cohort(data)
    power = normalize(data["power"][keep].astype(np.float64))
    subject = data["subject"][keep]
    groups = np.column_stack([data[k][keep] for k in ("gesture", "position", "orientation")])
    freq = data["freq_hz"]
    a = geometry(data, keep)
    if not np.isfinite(a).all():
        raise ValueError("Non-finite geometry.")
    condition = np.stack([np.linalg.cond(a[:, np.delete(np.arange(6), h)]) for h in range(6)], axis=1)
    result = {"setup": {"outer": "leave one participant out", "ridge": RIDGE,
                        "geometry_ridge": GEOMETRY_RIDGE, "bootstrap": BOOTSTRAP,
                        "receiver_axis": "r1..r6", "target": "one receiver hidden per test event"},
              "events": len(keep), "ids": data["event_id"][keep].tolist(),
              "excluded": len(data["subject"]) - len(keep), "subjects": {}, "conditions": {},
              "geometry_condition_p50_p90_p100": np.quantile(condition, [0.5, 0.9, 1]).tolist()}
    for user in np.unique(subject):
        use = subject == user
        result["subjects"][str(user)] = {"events": int(use.sum()),
                                        "sessions": np.unique(data["session"][keep][use]).tolist()}
    for mode, transformed in (("clip_mean", power.mean(2, keepdims=True)), ("timed", power)):
        losses = {}
        for user in np.unique(subject):
            test, train = np.flatnonzero(subject == user), np.flatnonzero(subject != user)
            for hidden in range(6):
                scores = methods(transformed, freq, a, groups, test, train, swap, hidden)
                for name, metrics in scores.items():
                    for metric, values in metrics.items():
                        shape = transformed.shape[:3]
                        slot = losses.setdefault(name, {}).setdefault(metric, np.full(shape, np.nan))
                        slot[test, hidden] = values
        if any(not np.isfinite(x).all() for v in losses.values() for x in v.values()):
            raise ValueError("Incomplete held-out predictions.")
        result["conditions"][mode] = pack_scores(losses, subject, clusters)
        # Retain link-level absolute errors without duplicating group bootstrap.
        result["conditions"][mode]["by_receiver"] = {
            name: {key: (values.mean(axis=(0, 2)) if key == "w1" else np.sqrt(values.mean(axis=(0, 2)))).tolist()
                   for key, values in scores.items()}
            for name, scores in losses.items()
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, default=ROUND / "observations.npz")
    parser.add_argument("--out", type=Path, default=ROUND / "results.json")
    args = parser.parse_args()
    with np.load(args.observations, allow_pickle=False) as data:
        result = evaluate(data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{result['events']} matched events; results written to {args.out}", flush=True)


if __name__ == "__main__":
    main()
