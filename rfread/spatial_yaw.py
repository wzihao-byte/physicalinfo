"""Freeze, score, and reproduce the one-turn spatial-alias experiment."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .spatial_yaw_bayes import HELD_INTERVALS, build_policy
from .spatial_yaw_env import ACTION_YAW_DEG, PANELS, PROBE_COST, draw_bank
from .spatial_yaw_learning import TRAINING_SEEDS, choose_first, choose_report, train


OUTPUT = Path("results/physical_cycles/46")
SOURCES = tuple(Path(f"rfread/spatial_yaw{suffix}.py") for suffix in ("", "_bayes", "_env", "_learning"))
BATCH_SEEDS = tuple(range(46000, 46024))
PAIRS = 512
BOOTSTRAP_DRAWS = 4096
BOOTSTRAP_SEED = 469910
TEST_PANELS = PANELS[1:]
FIXED_FORCED = [f"fixed_forced_{yaw:g}" for yaw in ACTION_YAW_DEG]
FIXED_OPTIONAL = [f"fixed_optional_{yaw:g}" for yaw in ACTION_YAW_DEG]
SECOND_ONLY = [f"second_only_{yaw:g}" for yaw in ACTION_YAW_DEG]
METHODS = (
    "immediate_guess", "passive_half_wave", "bayes_adaptive_forced", "bayes_adaptive_optional",
    "bayes_fake_yaw", "learned", "learned_rf_masked", "learned_fake_yaw",
    "learned_yaw_bayes_report", "bayes_yaw_learned_report",
    *FIXED_FORCED, *FIXED_OPTIONAL, *SECOND_ONLY,
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_inputs(directory):
    return {str(path).replace("\\", "/"): fingerprint(path) for path in (
        *SOURCES, directory / "selection.md", directory / "protocol.md",
    )}


def freeze(directory):
    """Lock code and training outputs while the held bank remains unopened."""
    sources = freeze_inputs(directory)
    manifest = directory / "freeze.json"
    policy_path = directory / "policies.npz"
    if manifest.is_file():
        previous = verify_freeze(directory)
    else:
        previous = None
    models = [train(seed) for seed in TRAINING_SEEDS]
    temporary = directory / "policies.rebuild.npz"
    np.savez_compressed(temporary, **{key: np.stack([model[key] for model in models]) for key in models[0]})
    digest = fingerprint(temporary)
    if previous is not None and digest != previous["policies_sha256"]:
        raise ValueError("Rebuilt Q tables disagree with the training freeze")
    temporary.replace(policy_path)
    ready = {"inputs_sha256": sources, "policies_sha256": digest, "training_seeds": TRAINING_SEEDS}
    write_json(manifest, ready)
    return models


def verify_freeze(directory):
    previous = json.loads((directory / "freeze.json").read_text(encoding="utf-8"))
    if previous["inputs_sha256"] != freeze_inputs(directory):
        raise ValueError("Locked source or protocol changed")
    if previous["policies_sha256"] != fingerprint(directory / "policies.npz"):
        raise ValueError("Frozen Q tables changed")
    if tuple(previous["training_seeds"]) != TRAINING_SEEDS:
        raise ValueError("Training seeds changed")
    return previous


def read_models(directory):
    verify_freeze(directory)
    with np.load(directory / "policies.npz") as tables:
        return [{key: tables[key][i] for key in tables.files} for i in range(len(TRAINING_SEEDS))]


def bayes_actions(policy, first, allow_stop, fixed_yaw=None):
    yaw = policy.choose(first, allow_stop=allow_stop, fixed_yaw=fixed_yaw)
    action = np.full(len(first), -1, dtype=np.int8)
    for probe, degrees in enumerate(ACTION_YAW_DEG):
        action[yaw == degrees] = probe
    return action


def execute(bank, action, immediate, report, *, mask=False, fake=False):
    active = np.flatnonzero(action >= 0)
    probes = action[active]
    decisions = np.array(immediate, copy=True, dtype=np.int8)
    if mask:
        first = bank.masked_first[active]
        second = bank.masked_second[active]
    else:
        first = bank.first[active]
        second = bank.probes[active, 2 if fake else probes]
    decisions[active] = report(first, second, probes)
    return decisions, action


def predictions(bank, half, policy, models):
    def report_bayes(first, second, probes):
        return (policy.decode(first, second, ACTION_YAW_DEG[probes]) > 0).astype(np.int8)

    stop = np.full(len(bank.first), -1, dtype=np.int8)
    left = np.zeros(len(stop), dtype=np.int8)
    right = np.ones(len(stop), dtype=np.int8)
    forced = bayes_actions(policy, bank.first, False)
    optional = bayes_actions(policy, bank.first, True)
    methods = {
        "immediate_guess": [(left, stop)],
        "passive_half_wave": [(half.first.imag > 0, stop)],
        "bayes_adaptive_forced": [execute(bank, forced, right, report_bayes)],
        "bayes_adaptive_optional": [execute(bank, optional, right, report_bayes)],
        "bayes_fake_yaw": [execute(bank, forced, right, report_bayes, fake=True)],
    }
    for i, yaw in enumerate(ACTION_YAW_DEG):
        fixed = np.full(len(stop), i, dtype=np.int8)
        fixed_optional = bayes_actions(policy, bank.first, True, yaw)
        methods[FIXED_FORCED[i]] = [execute(bank, fixed, right, report_bayes)]
        methods[FIXED_OPTIONAL[i]] = [execute(bank, fixed_optional, right, report_bayes)]
        methods[SECOND_ONLY[i]] = [(policy.decode_second(bank.probes[:, i], yaw) > 0, fixed)]
    for model in models:
        def report_learned(first, second, probes):
            return choose_report(model, first, second, probes)

        first_action = choose_first(model, bank.first).astype(np.int8)
        active = np.where(first_action >= 2, first_action - 2, -1)
        immediate_masked = (choose_first(model, bank.masked_first) == 1).astype(np.int8)
        evaluated = {
            "learned": execute(bank, active, first_action, report_learned),
            "learned_rf_masked": execute(bank, active, immediate_masked, report_learned, mask=True),
            "learned_fake_yaw": execute(bank, active, first_action, report_learned, fake=True),
            "learned_yaw_bayes_report": execute(bank, active, first_action, report_bayes),
            "bayes_yaw_learned_report": execute(bank, optional, right, report_learned),
        }
        for name, result in evaluated.items():
            methods.setdefault(name, []).append(result)
    return methods


def bootstrap_weights(rng, size):
    sampled = rng.integers(size, size=(BOOTSTRAP_DRAWS, size))
    return (sampled[:, :, None] == np.arange(size)).mean(axis=1)


def interval(sampled, mean):
    return [float(mean), *np.quantile(sampled, [.025, .975]).tolist()]


def summarize_panel(label, family, decision, action, reward, seed_weights, batch_weights):
    values = {
        "accuracy": (label == decision).mean(axis=-1),
        "net_return": reward.mean(axis=-1),
        "probe_rate": (action >= 0).mean(axis=-1),
    }
    means = {metric: array.mean(axis=(1, 2)) for metric, array in values.items()}
    samples = {metric: np.einsum("is,msb,ib->mi", seed_weights, array, batch_weights, optimize=True)
               for metric, array in values.items()}
    summary = {}
    for i, name in enumerate(METHODS):
        summary[name] = {metric: interval(samples[metric][i], means[metric][i]) for metric in values}
        summary[name]["mean_per_seed"] = {metric: array[i].mean(axis=1).tolist() for metric, array in values.items()}
        summary[name]["action_by_family"] = [
            {str(degrees): float((action[i][..., family == j] == k).mean())
             for k, degrees in enumerate(ACTION_YAW_DEG)} | {"stop": float((action[i][..., family == j] == -1).mean())}
            for j in (0, 1)
        ]
    groups = {"best_fixed_forced": FIXED_FORCED, "best_fixed_optional": FIXED_OPTIONAL, "best_second_only": SECOND_ONLY}
    for group, methods in groups.items():
        ids = [METHODS.index(name) for name in methods]
        metric = "accuracy" if group != "best_fixed_optional" else "net_return"
        point_id = ids[np.argmax(means[metric][ids])]
        draw_ids = np.array(ids)[samples[metric][ids].argmax(axis=0)]
        summary[group] = {
            key: interval(samples[key][draw_ids, np.arange(BOOTSTRAP_DRAWS)], means[key][point_id]) for key in values
        } | {"method": METHODS[point_id], "criterion": metric}
    comparisons = {
        "bayes_forced_minus_best_fixed_accuracy": ("bayes_adaptive_forced", FIXED_FORCED, "accuracy"),
        "learned_minus_best_fixed_net": ("learned", FIXED_OPTIONAL, "net_return"),
        "bayes_optional_minus_best_fixed_net": ("bayes_adaptive_optional", FIXED_OPTIONAL, "net_return"),
        "learned_minus_immediate_net": ("learned", ["immediate_guess"], "net_return"),
        "learned_minus_fake_accuracy": ("learned", ["learned_fake_yaw"], "accuracy"),
        "learned_minus_mask_accuracy": ("learned", ["learned_rf_masked"], "accuracy"),
        "bayes_forced_minus_second_only_accuracy": ("bayes_adaptive_forced", SECOND_ONLY, "accuracy"),
    }
    for name, (reference, baselines, metric) in comparisons.items():
        first = METHODS.index(reference)
        others = [METHODS.index(method) for method in baselines]
        diff = samples[metric][first] - samples[metric][others].max(axis=0)
        summary[name] = interval(diff, means[metric][first] - means[metric][others].max())
    return summary


def score(directory, models):
    verify_freeze(directory)
    policy = build_policy()
    dimensions = (len(TEST_PANELS), len(METHODS), len(models), len(BATCH_SEEDS), 2 * PAIRS)
    label = np.empty((dimensions[0], *dimensions[-2:]), dtype=np.int8)
    family = np.empty_like(label)
    base_u = np.empty(label.shape)
    decision = np.empty(dimensions, dtype=np.int8)
    action = np.empty_like(decision)
    reward = np.empty(dimensions, dtype=np.float32)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    seed_weights = bootstrap_weights(rng, len(models))
    batch_weights = bootstrap_weights(rng, len(BATCH_SEEDS))
    panels = {}
    for p, panel in enumerate(TEST_PANELS):
        for b, batch_seed in enumerate(BATCH_SEEDS):
            bank = draw_bank(batch_seed, PAIRS, panel=panel)
            half = draw_bank(batch_seed, PAIRS, panel=panel, spacing=.5)
            if not np.array_equal(bank.first[::2], bank.first[1::2]):
                raise ValueError("The paired first look must have exactly the same complex reading")
            if not np.array_equal(bank.labels, half.labels) or not np.array_equal(bank.base_u, half.base_u):
                raise ValueError("The half-wavelength baseline must use the same scenes")
            label[p, b], family[p, b], base_u[p, b] = bank.labels, bank.family, bank.base_u
            methods = predictions(bank, half, policy, models)
            for m, name in enumerate(METHODS):
                for j, (hypothesis, probe) in enumerate(methods[name] * (len(models) if len(methods[name]) == 1 else 1)):
                    decision[p, m, j, b], action[p, m, j, b] = hypothesis, probe
                    cost = np.where(probe >= 0, PROBE_COST[probe], 0.)
                    reward[p, m, j, b] = np.where(bank.labels == hypothesis, 1., -1.) - cost
        panels[panel] = summarize_panel(label[p], family[p], decision[p], action[p], reward[p], seed_weights, batch_weights)
    np.savez_compressed(directory / "trials.npz", panels=TEST_PANELS, methods=METHODS, training_seeds=TRAINING_SEEDS,
                        batch_seeds=BATCH_SEEDS, label=label, family=family, base_u=base_u,
                        decision=decision, action=action, reward=reward)
    primary = panels["primary"]
    geometry = primary["bayes_forced_minus_best_fixed_accuracy"]
    learned_gain = primary["learned_minus_best_fixed_net"]
    passed = {
        "physical": geometry[0] >= .10 and geometry[1] > 0 and primary["fixed_forced_0"]["accuracy"][0] <= .52
        and primary["bayes_fake_yaw"]["accuracy"][0] <= .52,
        "learned": primary["learned"]["accuracy"][0] >= .80 and learned_gain[0] >= .05 and learned_gain[1] > 0
        and max(primary[control]["accuracy"][0] for control in ("learned_rf_masked", "learned_fake_yaw")) <= .52,
    }
    write_json(directory / "summary.json", {"pairs_per_batch": PAIRS, "panels": panels, "main_criteria_passed": passed})
    known = build_policy(intervals=HELD_INTERVALS, continuous_fixed_yaws_deg=np.linspace(-20, 20, 401))
    write_json(directory / "geometry.json", {"training_prior": policy.values, "known_held_population": known.values})
    print(json.dumps({"main_criteria_passed": passed, "physical_gain": geometry, "learned_gain": learned_gain}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("freeze", "score", "all"), default="all")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.stage in ("freeze", "all"):
        models = freeze(args.output)
    else:
        models = read_models(args.output)
    if args.stage in ("score", "all"):
        score(args.output, models)


if __name__ == "__main__":
    main()
