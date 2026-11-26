"""Audit MM-Fi's visual and hand-CSI readouts with whole environments held out."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .common import CACHE, ENVS, NWIN, fold_test_subjects, window_table
from .physical_holdout import (BOOTSTRAP_DRAWS, LAMBDA, ROOT, evaluate, interval,
                               load_observations, radar_contrasts, ridge, subject_bootstrap,
                               swap_indices, template)

ROUND4 = ROOT / "results" / "physical_cycles" / "04"
OUT = ROOT / "results" / "physical_cycles" / "audit_environment"
RADAR_METHODS = ("template", "visual_reference", "hand_blocks_state", "hand_blocks_direct", "hand_blocks_swap")
STATE_METHODS = ("template", "hand_blocks")


def environment_swap(table, test):
    subjects = table["subject"][test]
    people = np.unique(subjects)
    if len(people) != 10 or len(np.unique(table["env"][test])) != 1:
        raise ValueError("Expected ten people from one held-out environment.")
    next_person = np.searchsorted(people, subjects)
    other = np.roll(people, -1)[next_person]
    swap = test + (other - subjects) * (27 * NWIN)
    for field in ("env", "label", "start"):
        np.testing.assert_array_equal(table[field][swap], table[field][test], err_msg=field)
    if not np.isin(swap, test).all() or np.any(swap == test):
        raise ValueError("The same-environment derangement includes invalid events.")
    return swap


def predictions(table, state, phase, radar, valid, hand, split_name):
    subject, labels, envs = table["subject"], table["label"], table["env"]
    if split_name == "subjects_within_environments":
        masks = [np.isin(subject, fold_test_subjects(fold)) for fold in range(5)]
        replacement = swap_indices
    else:
        masks = [envs == env for env in range(1, len(ENVS) + 1)]
        replacement = environment_swap
    np.testing.assert_array_equal(np.stack(masks).sum(0), np.ones(len(subject), dtype=int))
    radar_result = {mode: {name: np.full_like(radar, np.nan) for name in RADAR_METHODS}
                    for mode in ("C", "CP")}
    state_result = {mode: {name: np.full_like(state, np.nan) for name in STATE_METHODS}
                    for mode in radar_result}
    splits = []
    for held in masks:
        train = np.flatnonzero(~held)
        train_radar = np.flatnonzero(~held & valid)
        test = np.flatnonzero(held)
        swap = replacement(table, test)
        people_train, people_test = np.unique(subject[train]), np.unique(subject[test])
        np.testing.assert_array_equal(np.intersect1d(people_train, people_test), [])
        env_train, env_test = np.unique(envs[train]), np.unique(envs[test])
        if split_name == "whole_environment":
            np.testing.assert_array_equal(np.intersect1d(env_train, env_test), [])
        splits.append({"training_environments": env_train.tolist(), "test_environments": env_test.tolist(),
                       "training_subjects": people_train.tolist(), "test_subjects": people_test.tolist(),
                       "train_windows": len(train), "train_scored_windows": len(train_radar),
                       "test_windows": len(test), "test_scored_windows": int(valid[test].sum())})
        for mode, target in radar_result.items():
            state_base = template(state, labels, phase, train, mode)
            radar_base = template(radar, labels, phase, train_radar, mode)
            state_residual, radar_residual = state - state_base, radar - radar_base
            state_to_radar = ridge(state_residual, radar_residual, train_radar)
            csi_to_state = ridge(hand, state_residual, train)
            csi_to_radar = ridge(hand, radar_residual, train_radar)
            test_state = csi_to_state(hand[test])
            state_result[mode]["template"][test] = state_base[test]
            state_result[mode]["hand_blocks"][test] = state_base[test] + test_state
            target["template"][test] = radar_base[test]
            target["visual_reference"][test] = radar_base[test] + state_to_radar(state_residual[test])
            target["hand_blocks_state"][test] = radar_base[test] + state_to_radar(test_state)
            target["hand_blocks_swap"][test] = radar_base[test] + state_to_radar(csi_to_state(hand[swap]))
            target["hand_blocks_direct"][test] = radar_base[test] + csi_to_radar(hand[test])
    return radar_result, state_result, splits


def score(radar_pred, state_pred, radar, state, mask, subject, sample):
    result = {}
    for mode, pred in radar_pred.items():
        radar_scores, counts = evaluate(pred, radar, mask, subject, sample)
        state_scores, _ = evaluate(state_pred[mode], state, mask, subject, sample)
        radar_comparisons = radar_contrasts(radar_scores, sample)
        result[mode] = {"radar": radar_scores, "visual_state": state_scores,
                        "radar_contrasts": radar_comparisons, "subject_scored_blocks": counts}
    return result


def verify_shared_round4(new, previous):
    for mode, values in new.items():
        old = previous["conditions"][mode]
        np.testing.assert_array_equal(values["subject_scored_blocks"], old["subject_scored_blocks"])
        for signal in ("radar", "visual_state"):
            for name, metrics in values[signal].items():
                for metric in ("rmse_mps", "r2_vs_template", "r2_vs_template_ci95", "subject_sse"):
                    np.testing.assert_allclose(metrics[metric], old[signal][name][metric], rtol=1e-12, atol=1e-12,
                                               err_msg=f"{mode}/{signal}/{name}/{metric}")
        for key, stats in values["radar_contrasts"].items():
            for metric, value in stats.items():
                np.testing.assert_allclose(value, old["radar_contrasts"][key][metric], rtol=1e-12, atol=1e-12)


def protocol_difference(same_env, held_env, samples):
    """Quantify change on the same held-out people and identical scoring windows."""
    output = {}
    for mode, original in same_env.items():
        held = held_env[mode]
        np.testing.assert_array_equal(original["subject_scored_blocks"], held["subject_scored_blocks"])
        n = np.asarray(held["subject_scored_blocks"])
        base_same = np.asarray(original["radar"]["template"]["subject_sse"])
        base_held = np.asarray(held["radar"]["template"]["subject_sse"])
        differences = {}
        for method in RADAR_METHODS:
            same = np.asarray(original["radar"][method]["subject_sse"])
            unseen = np.asarray(held["radar"][method]["subject_sse"])
            delta_rmse = np.sqrt(unseen[samples].sum(1) / n[samples].sum(1)) - np.sqrt(
                same[samples].sum(1) / n[samples].sum(1))
            delta_gain = same[samples].sum(1) / base_same[samples].sum(1) - (
                unseen[samples].sum(1) / base_held[samples].sum(1))
            differences[method] = {
                "rmse_difference_mps": float(np.sqrt(unseen.sum() / n.sum()) - np.sqrt(same.sum() / n.sum())),
                "rmse_difference_ci95": interval(delta_rmse),
                "relative_gain_difference": float(same.sum() / base_same.sum() - unseen.sum() / base_held.sum()),
                "relative_gain_difference_ci95": interval(delta_gain),
            }
        output[mode] = differences
    return output


def protocol_sha256():
    expected = (OUT / "protocol.sha256").read_text(encoding="ascii").split()[0]
    actual = hashlib.sha256((OUT / "protocol.md").read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError("The pre-run protocol differs from its recorded SHA256.")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--prep", type=Path, default=ROOT / "results" / "p0prime" / "prep.npz")
    parser.add_argument("--round4", type=Path, default=ROUND4 / "results.json")
    parser.add_argument("--out", type=Path, default=OUT / "results.json")
    args = parser.parse_args()
    digest = protocol_sha256()
    table = window_table()
    state, phase, radar, valid, hand, coverage = load_observations(args.cache, args.prep, table)
    old = json.loads(args.round4.read_text(encoding="utf-8"))
    if coverage != old["coverage"]:
        raise ValueError("The scoring cohort no longer reproduces the Round 4 coverage.")
    samples = subject_bootstrap()
    result = {"protocol_sha256": digest, "coverage": coverage, "ridge_mean_loss_l2": LAMBDA,
              "bootstrap_draws": BOOTSTRAP_DRAWS, "protocols": {}}
    for method in ("subjects_within_environments", "whole_environment"):
        radar_pred, state_pred, folds = predictions(table, state, phase, radar, valid, hand, method)
        metrics = score(radar_pred, state_pred, radar, state, valid, table["subject"], samples)
        if method == "subjects_within_environments":
            verify_shared_round4(metrics, old)
        per_env = {}
        for env, name in enumerate(ENVS, start=1):
            rows = table["env"] == env
            valid_env = valid & rows
            env_samples = samples[:, (env - 1) * 10:env * 10]
            per_env[name] = {"test_windows": int(rows.sum()), "scored_windows": int(valid_env.sum()),
                             "conditions": score(radar_pred, state_pred, radar, state, valid_env,
                                                 table["subject"], env_samples)}
        result["protocols"][method] = {"folds": folds, "conditions": metrics, "by_environment": per_env}
        print(f"{method}: {len(folds)} fits and {int(valid.sum())} matched windows", flush=True)
    result["round4_numeric_check"] = True
    result["whole_environment_minus_within"] = protocol_difference(
        *(result["protocols"][k]["conditions"] for k in result["protocols"]), samples)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}; protocol SHA256 {digest}")


if __name__ == "__main__":
    main()
