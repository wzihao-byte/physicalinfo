"""Compare allocating matched calibration repetitions to one or two people."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from .widar_capped_transfer import rms_frequency
from .widar_confirmation import RESULTS, load_cohorts
from .widar_gain_audit import verify_unseen_receiver
from .widar_holdout import geometry, paired_interval
from .widar_shrinkage import components

ROUND = RESULTS / "14"
DONORS = (10, 11, 12, 13)
DESIGNS = ("one20", "one40", "two40", "two80")
WEIGHTS = np.linspace(0, 1, 11)


def allocations(people):
    """Each tuple specifies a donor and a complete, twenty-condition repetition."""
    return {
        "one20": [((p, r),) for p in people for r in (1, 2)],
        "one40": [((p, 1), (p, 2)) for p in people],
        "two40": [((p, 1), (q, 2)) for p, q in itertools.permutations(people, 2)],
        "two80": [((p, 1), (p, 2), (q, 1), (q, 2)) for p, q in itertools.combinations(people, 2)],
    }


def offsets(means, settings):
    return np.stack([np.mean([means[block] for block in recipe], axis=0) for recipe in settings])


def observations(cohort, band):
    data, train, target, exchange, groups = cohort
    rms = rms_frequency(data, band)
    pred = components(data, rms, train, target, geometry(data, target), exchange)
    verify_unseen_receiver(data, rms, train, target, exchange, pred)
    people = data["subject"][target]
    records = {}
    for person in np.unique(people):
        mask = people == person
        rows = target[mask]
        records[int(person)] = {
            "truth": rms[rows], "ridge": pred["ridge"][mask], "swap": pred["ridge_swap"][mask],
            "group": groups[mask], "repetition": data["repetition"][rows],
            "condition": np.column_stack([data[k][rows] for k in ("gesture", "position", "orientation")]),
        }
    return records


def donor_blocks(records):
    conditions = set(itertools.product((1, 2), range(1, 6), (1, 3)))
    means = {}
    for person in DONORS:
        rec = records[person]
        for repetition in (1, 2):
            keep = rec["repetition"] == repetition
            keys = rec["condition"][keep]
            if len(keys) != 20 or set(map(tuple, keys)) != conditions:
                raise ValueError(f"Donor {person}, repeat {repetition} lacks the locked condition support.")
            means[person, repetition] = (rec["truth"][keep] - rec["ridge"][keep]).mean(axis=(0, 2))
    return means


def squared_errors(rec, biases, *, weight=1, swapped=False, floor=True):
    # Return configuration x event x receiver x time. Labels enter only at the last line.
    base = rec["swap" if swapped else "ridge"]
    pred = base[None] + weight * biases[:, None, :, None]
    if floor:
        pred = np.maximum(pred, 0)
    return (rec["truth"][None] - pred)**2


def learn_weights(donors, means):
    risk = {design: np.zeros((len(DONORS), len(WEIGHTS))) for design in DESIGNS}
    for i, held in enumerate(DONORS):
        settings = allocations([p for p in DONORS if p != held])
        for design, configs in settings.items():
            bs = offsets(means, configs)
            risk[design][i] = [squared_errors(donors[held], bs, weight=w).mean() for w in WEIGHTS]
    mean_risk = {k: v.mean(axis=0) for k, v in risk.items()}
    return {k: float(WEIGHTS[np.argmin(v)]) for k, v in mean_risk.items()}, {
        k: v.tolist() for k, v in mean_risk.items()}


def check_dispersion(means, bs):
    one, two = bs["one40"], bs["two40"]
    np.testing.assert_allclose(one.mean(0), two.mean(0), atol=1e-12)
    gap = one.var(0) - two.var(0)
    repeat1, repeat2 = (np.stack([means[p, r] for p in DONORS]) for r in (1, 2))
    cov = ((repeat1 - repeat1.mean(0)) * (repeat2 - repeat2.mean(0))).mean(0)
    np.testing.assert_allclose(gap, len(DONORS) * cov / (2 * (len(DONORS) - 1)), atol=1e-12)
    return gap


def evaluate_person(person, rec, bs, configs, weights, variance_gap, fixed):
    base_loss = (rec["truth"] - rec["ridge"])**2
    designs = {}
    for name in DESIGNS:
        errors = squared_errors(rec, bs[name])
        unbounded = rec["ridge"][None] + bs[name][:, None, :, None]
        designs[name] = {
            "assignment_mse_hz2": errors.mean(axis=(1, 2, 3)).tolist(),
            "full_mse_hz2": float(errors.mean()), "clipped_fraction": float((unbounded < 0).mean()),
            "half_mse_hz2": float(squared_errors(rec, bs[name], weight=0.5).mean()),
            "selected_mse_hz2": float(squared_errors(rec, bs[name], weight=weights[name]).mean()),
        }
    raw_gap = (squared_errors(rec, bs["one40"], floor=False).mean(axis=(0, 1, 3))
               - squared_errors(rec, bs["two40"], floor=False).mean(axis=(0, 1, 3)))
    np.testing.assert_allclose(raw_gap, variance_gap, atol=1e-11)
    losses = {"ridge": base_loss}
    for name in ("one40", "two40"):
        bias = bs[name][[configs[name].index(fixed[name])]]
        for label, w in (("full", 1), ("half", 0.5), ("selected", weights[name])):
            losses[f"{name}_{label}"] = squared_errors(rec, bias, weight=w)[0]
        losses[name + "_swap"] = squared_errors(rec, bias, swapped=True)[0]
    contrasts = {}
    for a, b in (("one40_full", "two40_full"), ("ridge", "one40_full"), ("ridge", "two40_full"),
                 ("ridge", "two40_selected"), ("two40_full", "two40_selected"),
                 ("two40_half", "two40_selected"), ("two40_swap", "two40_full")):
        gain = losses[a] - losses[b]
        row = {"gain_hz2": float(gain.mean())}
        if person == 5:
            row["condition_ci95_hz2"] = paired_interval(gain, np.full(len(gain), person), rec["group"])
        contrasts[b + "_vs_" + a] = row
    return {"events": len(base_loss), "condition_groups": len(np.unique(rec["group"])),
            "ridge_mse_hz2": float(base_loss.mean()), "designs": designs,
            "fixed_mse_hz2": {k: float(v.mean()) for k, v in losses.items()}, "fixed_contrasts": contrasts}


def run_band(panel, check, high):
    pool = observations(panel, high)
    donors = {p: pool[p] for p in DONORS}
    means = donor_blocks(donors)
    weights, validation = learn_weights(donors, means)
    configs = allocations(DONORS)
    bs = {k: offsets(means, v) for k, v in configs.items()}
    gap = check_dispersion(means, bs)
    # The independent person's RF outcomes are first processed after fitting the rule.
    test = {p: pool[p] for p in range(14, 18)}
    test.update(observations(check, high))
    fixed = {"one40": ((10, 1), (10, 2)), "two40": ((10, 1), (11, 2))}
    return {
        "selected_weights": weights, "loo_risk_by_weight_hz2": validation,
        "unfloored_variance_gap_hz2_by_link": gap.tolist(), "unfloored_mean_gap_hz2": float(gap.mean()),
        "full_intercept_hz_by_assignment": {k: v.tolist() for k, v in bs.items()},
        "scoring": {p: evaluate_person(p, row, bs, configs, weights, gap, fixed) for p, row in test.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=RESULTS / "13" / "room1panel.npz")
    parser.add_argument("--check", type=Path, default=ROUND / "room1check5.npz")
    parser.add_argument("--out", type=Path, default=ROUND / "results.json")
    args = parser.parse_args()
    checksum = hashlib.sha256((ROUND / "protocol.md").read_bytes()).hexdigest()
    if checksum != (ROUND / "protocol.sha256").read_text("ascii").split()[0].lower():
        raise ValueError("Protocol checksum mismatch.")
    train = RESULTS / "06" / "observations.npz"
    extra = (RESULTS / "07" / "confirmation.npz",)
    panel, check = (load_cohorts(train, path, extra) for path in (args.panel, args.check))
    ids = {}
    for label, co, people in (("panel", panel, list(range(10, 18))), ("fresh", check, [5])):
        data, src, target, _, _ = co
        np.testing.assert_array_equal(np.unique(data["subject"][target]), people)
        np.testing.assert_array_equal(np.unique(data["session"][target]), ["20181130"])
        np.testing.assert_array_equal(data["event_id"][src], panel[0]["event_id"][panel[1]])
        ids[label] = data["event_id"][target].tolist()
    result = {"protocol_sha256": checksum, "source_ids": panel[0]["event_id"][panel[1]].tolist(), **ids,
              "donors": DONORS, "weight_grid": WEIGHTS.tolist(), "assignments": allocations(DONORS),
              "bands": {str(k): run_band(panel, check, k) for k in (60, 45)}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Scored {len(ids['fresh'])} previously unused events; wrote {args.out}")


if __name__ == "__main__":
    main()
