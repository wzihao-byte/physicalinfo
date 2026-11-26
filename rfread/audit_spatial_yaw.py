"""Independently audit the locked spatial-yaw archive and paired controls."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parents[1] / "results" / "physical_cycles" / "46"
YAW_DEG = np.array([-20., -10., 0., 10., 20.])
BOOTSTRAP_DRAWS = 4096
BOOTSTRAP_SEED = 469910


def require(condition, message):
    if not condition:
        raise ValueError(message)


def absolute_cycle_distance(cycles):
    return abs(cycles - np.rint(cycles))


def check_geometry(anchor, family):
    """Rotate both aliased rays by the same mechanical yaw, without the simulator."""
    other = anchor + 1.
    yaw = np.deg2rad(YAW_DEG)
    forward_difference = np.sqrt(1. - other**2) - np.sqrt(1. - anchor**2)
    # The orthogonal projection of [cos(theta), sin(theta)] onto the
    # rotated lateral axis gives the difference in d/lambda phase cycles.
    cycles = np.cos(yaw) - forward_difference[..., None] * np.sin(yaw)
    gap = absolute_cycle_distance(cycles)
    zero_yaw = int(np.flatnonzero(YAW_DEG == 0)[0])
    first_complex_difference = abs(
        np.exp(2j * np.pi * anchor) - np.exp(2j * np.pi * other)
    )
    require(np.max(first_complex_difference) <= 2e-15, "Clean first-phase aliases differ.")
    require(np.all(gap[..., zero_yaw] == 0), "Clean zero-yaw phase aliases differ.")
    winner = np.argmax(gap, axis=-1)
    expected = np.where(family == 0, 4, 0)
    require(np.array_equal(winner, expected), "The best yaw does not switch with alias family.")
    best = np.take_along_axis(gap, winner[..., None], axis=-1)[..., 0]
    wrong_end = np.take_along_axis(gap, (4 - winner)[..., None], axis=-1)[..., 0]
    second = np.sort(gap, axis=-1)[..., -2]
    return {
        "maximum_aliased_complex_discrepancy": float(np.max(first_complex_difference)),
        "maximum_static_gap_cycles": float(np.max(gap[..., zero_yaw])),
        "best_yaw_by_family_deg": {"0": 20., "1": -20.},
        "minimum_best_vs_next_gap_cycles": float(np.min(best - second)),
        "best_yaw_phase_gap_deg_min_max": [float(np.min(360 * best)), float(np.max(360 * best))],
        "opposite_yaw_phase_gap_deg_min_max": [
            float(np.min(360 * wrong_end)), float(np.max(360 * wrong_end))
        ],
        "average_wrapped_gap_cycles_by_yaw": {
            str(int(deg)): float(np.mean(gap[..., column])) for column, deg in enumerate(YAW_DEG)
        },
    }


def check_archive(trials):
    panels, methods = (list(map(str, trials[key])) for key in ("panels", "methods"))
    seeds, batches = (trials[key] for key in ("training_seeds", "batch_seeds"))
    require(len(panels) == len(set(panels)) and len(methods) == len(set(methods)), "Duplicate index names.")
    require(panels and methods and len(seeds) and len(batches), "Empty score archive.")
    labels, families, anchors = (trials[key] for key in ("label", "family", "base_u"))
    require(labels.ndim == 3 and labels.shape[:2] == (len(panels), len(batches)), "Invalid trial axes.")
    require(families.shape == labels.shape == anchors.shape, "Mismatched optical trial arrays.")
    shape = (len(panels), len(methods), len(seeds), len(batches), labels.shape[-1])
    for key in ("decision", "action", "reward"):
        require(trials[key].shape == shape, f"Invalid axes for {key}.")
    require(np.array_equal(seeds, np.arange(4601, 4606)), "Training seeds differ from protocol.")
    require(np.array_equal(batches, np.arange(46000, 46024)), "Batch seeds differ from protocol.")
    require(labels.shape[-1] == 1024, "Each batch must contain 512 adjacent twins.")
    require(np.all(np.isin(labels, [0, 1])) and np.all(np.isin(families, [0, 1])),
            "Invalid binary side or family.")
    require(np.all(labels[..., ::2] + labels[..., 1::2] == 1), "Unequal side priors within a pair.")
    require(np.array_equal(families[..., ::2], families[..., 1::2]), "Alias family changes between twins.")
    require(np.array_equal(anchors[..., ::2], anchors[..., 1::2]), "Alias anchor changes between twins.")
    require(np.all(labels == labels[0]) and np.all(families == families[0])
            and np.all(anchors == anchors[0]), "Panels no longer share their frozen geometry.")
    unfolded_anchor = np.where(families == 0, anchors, -1. - anchors)
    low_band = (-.71 - 1e-15 <= unfolded_anchor) & (unfolded_anchor <= -.69 + 1e-15)
    high_band = (-.61 - 1e-15 <= unfolded_anchor) & (unfolded_anchor <= -.59 + 1e-15)
    require(np.all(low_band | high_band), "A scored anchor lies outside the held-out angular bands.")
    return panels, methods, seeds, batches


def metric_cells(actions, decisions, archived_rewards, labels):
    require(np.all(np.isin(actions, [-1, 0, 1, 2, 3, 4])), "Invalid yaw action index.")
    require(np.all(np.isin(decisions, [0, 1])), "Invalid terminal side report.")
    correct = decisions == labels
    probed = actions >= 0
    costs = np.zeros(actions.shape, dtype=float)
    requested_yaw = YAW_DEG[actions[probed]]
    costs[probed] = .06 + .04 * abs(requested_yaw) / 20.
    recomputed = 2. * correct - 1. - costs
    reward_error = float(np.max(abs(recomputed - archived_rewards)))
    require(np.array_equal(recomputed.astype(archived_rewards.dtype), archived_rewards),
            "Stored rewards disagree with side reports or yaw costs at archive precision.")
    return {
        "accuracy": np.mean(correct, axis=-1),
        "net_return": np.mean(archived_rewards, axis=-1),
        "probe_rate": np.mean(probed, axis=-1),
    }, reward_error


def crossed_bootstrap_weights(seed_count, batch_count):
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    def weights(size):
        draws = rng.integers(0, size, (BOOTSTRAP_DRAWS, size))
        histograms = np.zeros((BOOTSTRAP_DRAWS, size), dtype=np.int16)
        np.add.at(histograms, (np.arange(BOOTSTRAP_DRAWS)[:, None], draws), 1)
        return histograms / size

    return weights(seed_count), weights(batch_count)


def triplet(mean, sampled):
    low, high = np.quantile(sampled, [.025, .975])
    return [float(mean), float(low), float(high)]


def check_triplet(found, target, description):
    require(np.allclose(found, target, rtol=0, atol=8e-8), f"Score or bootstrap mismatch in {description}.")


def check_controls(trials, panels, methods):
    actions = trials["action"]
    decisions = trials["decision"]
    zero_yaw = int(np.flatnonzero(YAW_DEG == 0)[0])
    rows = []
    shared_request = {
        "bayes_fake_yaw": "bayes_adaptive_forced",
        "learned_rf_masked": "learned",
        "learned_fake_yaw": "learned",
        "learned_yaw_bayes_report": "learned",
        "bayes_yaw_learned_report": "bayes_adaptive_optional",
    }
    for method_index, method in enumerate(methods):
        a = actions[:, method_index]
        d = decisions[:, method_index]
        twin_same_action = a[..., ::2] == a[..., 1::2]
        require(np.all(twin_same_action), f"Action on aliased initial RF depends on side in {method}.")
        half_wave = method == "passive_half_wave"
        natural_alias = (a[..., ::2] < 0) | (a[..., ::2] == zero_yaw)
        if not half_wave:
            require(np.all((d[..., ::2] == d[..., 1::2]) | ~natural_alias),
                    f"Alias-preserving observations decode the true side in {method}.")
        if method in shared_request:
            source_actions = actions[:, methods.index(shared_request[method])]
            require(np.array_equal(a, source_actions), f"Requests changed while testing {method}.")
        if method in ("immediate_guess", "passive_half_wave"):
            require(np.all(a == -1), f"A passive method requested a probe in {method}.")
        if method == "immediate_guess":
            require(np.all(d == 0), "The immediate guess must always report left.")
        if method.startswith(("fixed_forced_", "fixed_optional_", "second_only_")):
            yaw = float(method.rsplit("_", 1)[1])
            expected_index = int(np.flatnonzero(YAW_DEG == yaw)[0])
            allowed = [-1, expected_index] if method.startswith("fixed_optional_") else [expected_index]
            require(np.all(np.isin(a, allowed)), f"A fixed method requested a different yaw in {method}.")
        if method in ("bayes_fake_yaw", "learned_fake_yaw", "learned_rf_masked"):
            require(np.array_equal(d[..., ::2], d[..., 1::2]),
                    f"A sham or masked report reveals side in {method}.")
            rows.append({
                "method": method,
                "compared_request_to": shared_request[method],
                "panels": panels,
                "side_twins_have_identical_actions": True,
                "side_twins_have_identical_terminal_reports": True,
            })
    return rows


def digest(path):
    h = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_comparisons(by_metric, methods, stored, panel):
    forced = [name for name in methods if name.startswith("fixed_forced_")]
    optional = [name for name in methods if name.startswith("fixed_optional_")]
    second = [name for name in methods if name.startswith("second_only_")]
    require(len(forced) == len(optional) == len(second) == len(YAW_DEG),
            "A fixed-yaw or second-only comparison omits a permitted yaw.")
    groups = (
        ("best_fixed_forced", forced, "accuracy"),
        ("best_fixed_optional", optional, "net_return"),
        ("best_second_only", second, "accuracy"),
    )
    checked = {}
    draws = np.arange(BOOTSTRAP_DRAWS)
    for name, candidates, criterion in groups:
        preferred = max(candidates, key=lambda method: by_metric[criterion][method][0])
        sampled = np.stack([by_metric[criterion][method][1] for method in candidates])
        winners = np.argmax(sampled, axis=0)
        results = {}
        for metric, entries in by_metric.items():
            selected = np.stack([entries[method][1] for method in candidates])[winners, draws]
            results[metric] = triplet(entries[preferred][0], selected)
            check_triplet(results[metric], stored[name][metric], f"{panel} / {name} / {metric}")
        require(stored[name]["method"] == preferred and stored[name]["criterion"] == criterion,
                f"Best fixed selection mismatch in {panel} / {name}.")
        checked[name] = {"method": preferred, **results}
    comparisons = (
        ("bayes_forced_minus_best_fixed_accuracy", "bayes_adaptive_forced", forced, "accuracy"),
        ("learned_minus_best_fixed_net", "learned", optional, "net_return"),
        ("bayes_optional_minus_best_fixed_net", "bayes_adaptive_optional", optional, "net_return"),
        ("learned_minus_immediate_net", "learned", ["immediate_guess"], "net_return"),
        ("learned_minus_fake_accuracy", "learned", ["learned_fake_yaw"], "accuracy"),
        ("learned_minus_mask_accuracy", "learned", ["learned_rf_masked"], "accuracy"),
        ("bayes_forced_minus_second_only_accuracy", "bayes_adaptive_forced", second, "accuracy"),
    )
    for name, test, baselines, metric in comparisons:
        entries = by_metric[metric]
        point, samples = entries[test]
        best_point = max(entries[method][0] for method in baselines)
        best_sample = np.max(np.stack([entries[method][1] for method in baselines]), axis=0)
        checked[name] = triplet(point - best_point, samples - best_sample)
        check_triplet(checked[name], stored[name], f"{panel} / {name}")
    return checked


def audit(trial_path, summary_path):
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    fields = ("panels", "methods", "training_seeds", "batch_seeds", "label", "family",
              "base_u", "decision", "action", "reward")
    with np.load(trial_path, allow_pickle=False) as source:
        trials = {field: source[field] for field in fields}
    panels, methods, seeds, batches = check_archive(trials)
    geometry = check_geometry(trials["base_u"][0], trials["family"][0])
    controls = check_controls(trials, panels, methods)
    seed_weights, batch_weights = crossed_bootstrap_weights(len(seeds), len(batches))
    checks = {}
    comparisons = {}
    for pi, panel in enumerate(panels):
        checks[panel] = {}
        labels = trials["label"][pi]
        by_metric = {metric: {} for metric in ("accuracy", "net_return", "probe_rate")}
        stored = summary["panels"][panel]
        for mi, method in enumerate(methods):
            cells, error = metric_cells(
                trials["action"][pi, mi], trials["decision"][pi, mi], trials["reward"][pi, mi], labels
            )
            detailed = {}
            for metric, value in cells.items():
                point = value.mean()
                samples = np.einsum("ds,sb,db->d", seed_weights, value, batch_weights, optimize=True)
                by_metric[metric][method] = (point, samples)
                found = triplet(point, samples)
                check_triplet(found, stored[method][metric], f"{panel} / {method} / {metric}")
                detailed[metric] = found
            checks[panel][method] = {
                "maximum_reward_error": error,
                "metrics_recomputed": detailed,
            }
        comparisons[panel] = check_comparisons(by_metric, methods, stored, panel)
    primary = comparisons["primary"]
    physical = primary["bayes_forced_minus_best_fixed_accuracy"]
    learned = primary["learned_minus_best_fixed_net"]
    methods_primary = checks["primary"]
    accuracy = {method: row["metrics_recomputed"]["accuracy"][0] for method, row in methods_primary.items()}
    gates = {
        "physical": physical[0] >= .10 and physical[1] > 0
        and max(accuracy["fixed_forced_0"], accuracy["bayes_fake_yaw"]) <= .52,
        "learned": accuracy["learned"] >= .80 and learned[0] >= .05 and learned[1] > 0
        and max(accuracy["learned_rf_masked"], accuracy["learned_fake_yaw"]) <= .52,
    }
    require(gates == summary["main_criteria_passed"], "Protocol gate status mismatch.")
    return {
        "inputs": {"trials_sha256": digest(trial_path), "results_sha256": digest(summary_path)},
        "passed": True,
        "geometry": geometry,
        "sham_and_masked_control_checks": controls,
        "by_panel_and_method": checks,
        "paired_comparisons": comparisons,
        "main_criteria_recomputed": gates,
        "limitations": [
            "Trials archive terminal actions and decisions, so this audit tests their observable invariances "
            "rather than replaying learner training or reconstructing the exact RF shown to each policy.",
            "Closed-form geometry tests the clean, far-field, horizontal one-wavelength model. Coherent "
            "clutter is audited through archived actions, decisions, and aggregate scores.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=OUT / "trials.npz")
    parser.add_argument("--results", type=Path, default=OUT / "summary.json")
    parser.add_argument("--output", type=Path, default=OUT / "audit.json")
    args = parser.parse_args()
    report = audit(args.trials, args.results)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
