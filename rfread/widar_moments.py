"""Test sign-free second-moment projections with a hidden Widar receiver."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from .widar_confirmation import RESULTS, comparisons, load_cohorts
from .widar_holdout import RIDGE, geometry, linear_map, matching_template, normalize

STABILITY = 0.05
ROOT2 = np.sqrt(2)


def quadratic_rows(a):
    x, y = np.moveaxis(a, -1, 0)
    return np.stack((x * x, ROOT2 * x * y, y * y), axis=-1)


def project_moment(a, observed, hidden, samples, *, psd, penalty=STABILITY):
    """Infer a symmetric planar moment from the selected receivers and project it."""
    x = quadratic_rows(a[:, observed])
    gram = np.einsum("nki,nkj->nij", x, x)
    weights = np.linalg.solve(gram + penalty * np.eye(3), x.swapaxes(1, 2))
    q = np.einsum("nip,npt->nti", weights, samples)
    if psd:
        diag0, off, diag1 = np.moveaxis(q, -1, 0)
        off = off / ROOT2
        mat = np.stack((diag0, off, off, diag1), axis=-1).reshape(*q.shape[:-1], 2, 2)
        value, vec = np.linalg.eigh(mat)
        mat = (vec * np.maximum(value, 0)[..., None, :]) @ vec.swapaxes(-1, -2)
        q = np.stack((mat[..., 0, 0], ROOT2 * mat[..., 0, 1], mat[..., 1, 1]), axis=-1)
    return np.einsum("nti,ni->nt", q, quadratic_rows(a[:, hidden]))


def sqrt_width(variance):
    return np.sqrt(np.maximum(variance, 0))


def isotropic_projection(a, other, hidden, samples):
    """Use projection magnitudes with a single shared scale, Q = q I."""
    strength = (a[:, other] ** 2).sum(-1)
    scale = np.einsum("nl,nlt->nt", strength, samples) / (strength**2).sum(-1)[:, None]
    return scale * (a[:, hidden] ** 2).sum(-1)[:, None]


def evaluate(data, train, test, pair, cluster):
    pdf = normalize(data["power"].astype(np.float64))
    rms = sqrt_width(pdf @ (data["freq_hz"].astype(np.float64) ** 2))
    labels = np.column_stack([data[k] for k in ("gesture", "position", "orientation")])
    base = matching_template(rms, labels, train, np.arange(len(pdf)))
    rel = rms - base
    delta = rms**2 - base**2
    a = geometry(data, test)
    results, wrong = {}, {"raw": [], "delta": []}
    condition = []
    for hidden in range(6):
        other = np.delete(np.arange(6), hidden)
        condition.extend(np.linalg.cond(quadratic_rows(a[:, other])).tolist())
        target = rms[test, hidden]
        reference = base[test, hidden]
        x = rel[:, other].transpose(0, 2, 1)
        fit = linear_map(x[train], rel[train, hidden], RIDGE)
        seen = rms[test][:, other]
        second = seen**2
        correction = delta[test][:, other]
        preds = {
            "template": reference,
            "median": np.median(seen, axis=1),
            "ridge": np.maximum(0, reference + fit(x[test]).squeeze(-1)),
            "ridge_swap": np.maximum(0, reference + fit(x[pair[test]]).squeeze(-1)),
            "isotropic_raw": sqrt_width(isotropic_projection(a, other, hidden, second)),
            "isotropic_delta": sqrt_width(reference**2 + isotropic_projection(a, other, hidden, correction)),
            "raw": sqrt_width(project_moment(a, other, hidden, second, psd=True)),
            "raw_swap": sqrt_width(project_moment(a, other, hidden, rms[pair[test]][:, other]**2, psd=True)),
            "delta": sqrt_width(reference**2 + project_moment(a, other, hidden, correction, psd=False)),
            "delta_swap": sqrt_width(reference**2 + project_moment(a, other, hidden, delta[pair[test]][:, other],
                                                                  psd=False)),
        }
        wrong_rows = [np.asarray(idx) for idx in itertools.permutations(other)
                      if not np.array_equal(idx, other)]
        for name, values, initial, psd in (("raw", second, 0, True), ("delta", correction, reference**2, False)):
            losses = np.stack([(target - sqrt_width(initial + project_moment(a, idx, hidden, values, psd=psd)))**2
                               for idx in wrong_rows])
            wrong[name].append(losses)
            results.setdefault(name + "_wrong", []).append(losses.mean(0))
        for key, prediction in preds.items():
            results.setdefault(key, []).append((target - prediction)**2)
    sse = {k: np.stack(v, axis=1) for k, v in results.items()}
    summary = {
        "scored_events": len(test),
        "observation": "spectral RMS frequency in the selected 5–60 Hz passband",
        "wrong_permutation_count": len(wrong_rows),
        "stability": STABILITY,
        "quadratic_condition_p50_p90_p100": np.quantile(condition, [0.5, 0.9, 1]).tolist(),
        "rmse_hz": {k: float(np.sqrt(v.mean())) for k, v in sse.items()},
        "wrong_control": {},
    }
    for name, losses in wrong.items():
        variants = np.stack(losses, axis=2).mean(axis=(1, 2, 3))
        summary["wrong_control"][name] = {
            "wrong_rmse_percentiles_hz": np.sqrt(np.quantile(variants, [0, 0.25, 0.5, 0.75, 1])).tolist(),
            "wrong_better_than_nominal": int((variants < sse[name].mean()).sum()),
        }
    summary["paired_squared_error"] = comparisons(sse, data["subject"][test], cluster, (
        ("template", "raw"), ("median", "raw"), ("isotropic_raw", "raw"), ("raw_swap", "raw"),
        ("raw_wrong", "raw"), ("template", "delta"), ("ridge", "delta"), ("isotropic_delta", "delta"),
        ("delta_swap", "delta"), ("delta_wrong", "delta"),
        ("template", "ridge"), ("ridge_swap", "ridge"),
    ))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=RESULTS / "06" / "observations.npz")
    parser.add_argument("--confirm", type=Path, default=RESULTS / "07" / "confirmation.npz")
    parser.add_argument("--out", type=Path, default=RESULTS / "08" / "results.json")
    args = parser.parse_args()
    results = evaluate(*load_cohorts(args.train, args.confirm))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"{results['scored_events']} events scored; results written to {args.out}")


if __name__ == "__main__":
    main()
