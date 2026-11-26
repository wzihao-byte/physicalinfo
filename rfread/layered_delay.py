"""Freeze and evaluate a two-look RF intervention classification task."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .layered_delay_bayes import build_policy
from .layered_delay_env import BASELINES_M, PROBE_COST, draw_bank
from .layered_delay_learning import choose_first, choose_report, train


OUTPUT = Path("results/physical_cycles/49")
SOURCES = tuple(Path(f"rfread/layered_delay{suffix}.py") for suffix in (
    "", "_env", "_geometry", "_learning", "_bayes",
)) + (Path("rfread/spatial_yaw_learning.py"), Path("rfread/spatial_yaw_env.py"))
TRAIN_SEEDS = (4901, 4902, 4903, 4904)
BATCH_SEEDS = tuple(range(49000, 49024))
PAIRS = 384
BOOTSTRAP_SEED = 490090
BOOTSTRAP_DRAWS = 4096
PANELS = {"phase": ("primary", "noise", "spacing", "uniform_phase", "clutter"),
          "timing": ("primary", "noise", "spacing")}
FIXED_FORCED = [f"fixed_forced_{i}" for i in range(len(BASELINES_M))]
FIXED_OPTIONAL = [f"fixed_optional_{i}" for i in range(len(BASELINES_M))]
ANALYTIC = ("guess", "analytic_forced", "analytic_optional", "analytic_masked", "analytic_sham",
            *FIXED_FORCED, *FIXED_OPTIONAL)
LEARNED = ("learned", "learned_masked", "learned_sham", "learned_offset_analytic_report",
           "analytic_offset_learned_report")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_write(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def frozen_sources(out):
    return {path.as_posix(): digest(path) for path in (
        *SOURCES, out / "protocol.md", out / "selection.md", out / "reference_readout.md",
    )}


def verify_freeze(out):
    frozen = json.loads((out / "freeze.json").read_text(encoding="utf-8"))
    if frozen["inputs_sha256"] != frozen_sources(out):
        raise ValueError("Frozen inputs changed")
    for name, expected in frozen["compiled_sha256"].items():
        if digest(out / name) != expected:
            raise ValueError(f"Frozen training artifact changed: {name}")
    return frozen


def prepare(out, policies):
    previous = verify_freeze(out) if (out / "freeze.json").exists() else None
    theory = {mode: policy.values for mode, policy in policies.items()}
    eligible = {mode: theory[mode]["fixed"][-1]["forced"]["accuracy"] >= .68 for mode in policies}
    benchmark = {
        "training_prior_only": True, "largest_fixed_training_accuracy": {
            mode: theory[mode]["fixed"][-1]["forced"]["accuracy"] for mode in policies
        }, "learning_eligible": eligible, "integrated_values": theory,
    }
    models = {mode: [train(seed, mode=mode) for seed in TRAIN_SEEDS] if eligible[mode] else [] for mode in policies}
    arrays = {f"{mode}_{i}__{key}": value for mode, fitted in models.items() for i, tables in enumerate(fitted)
              for key, value in tables.items()}
    with TemporaryDirectory(dir=out) as staging:
        staged = Path(staging)
        json_write(staged / "benchmark.json", benchmark)
        np.savez_compressed(staged / "policies.npz", **arrays)
        compiled = {name: digest(staged / name) for name in ("benchmark.json", "policies.npz")}
        frozen = {"inputs_sha256": frozen_sources(out), "compiled_sha256": compiled,
                  "learning_eligible": eligible, "training_seeds": list(TRAIN_SEEDS)}
        if previous is not None and previous != frozen:
            raise ValueError("Training or analytic integration changed during replay")
        for name in compiled:
            (staged / name).replace(out / name)
        json_write(out / "freeze.json", frozen)
    return models


def load_models(out):
    frozen = verify_freeze(out)
    with np.load(out / "policies.npz", allow_pickle=False) as archive:
        models = {}
        for mode, yes in frozen["learning_eligible"].items():
            models[mode] = []
            for i in range(len(TRAIN_SEEDS) if yes else 0):
                prefix = f"{mode}_{i}__"
                models[mode].append({name.removeprefix(prefix): archive[name] for name in archive.files
                                     if name.startswith(prefix)})
    return models


def execute(bank, action, immediate, decode, *, mask=False, sham=False):
    indexes = np.flatnonzero(action >= 0)
    probes = action[indexes]
    predictions = np.array(immediate, dtype=np.int8, copy=True)
    first = bank.masked_first[indexes] if mask else bank.first[indexes]
    followup = bank.masked_second[indexes] if mask else bank.probes[indexes, 0 if sham else probes]
    predictions[indexes] = decode(first, followup, probes)
    return predictions, action


def predict(bank, analytic, models):
    stopped = np.full(len(bank.first), -1, dtype=np.int8)
    immediate = np.zeros(len(stopped), dtype=np.int8)
    forced = analytic.choose(bank.first, allow_stop=False)
    optional = analytic.choose(bank.first, allow_stop=True)
    methods = {
        "guess": [(immediate, stopped)],
        "analytic_forced": [execute(bank, forced, immediate, analytic.decode)],
        "analytic_optional": [execute(bank, optional, immediate, analytic.decode)],
        "analytic_masked": [execute(bank, forced, immediate, analytic.decode, mask=True)],
        "analytic_sham": [execute(bank, forced, immediate, analytic.decode, sham=True)],
    }
    for probe in range(len(BASELINES_M)):
        methods[FIXED_FORCED[probe]] = [
            execute(bank, np.full(len(stopped), probe, dtype=np.int8), immediate, analytic.decode)
        ]
        methods[FIXED_OPTIONAL[probe]] = [
            execute(bank, analytic.choose(bank.first, fixed=probe, allow_stop=True), immediate, analytic.decode)
        ]
    for model in models:
        def report(first, second, probes):
            return choose_report(model, first, second, probes)

        command = choose_first(model, bank.first).astype(np.int8)
        action = np.where(command >= 2, command - 2, -1)
        masked_guess = (choose_first(model, bank.masked_first) == 1).astype(np.int8)
        learned = {
            "learned": execute(bank, action, command, report),
            "learned_masked": execute(bank, action, masked_guess, report, mask=True),
            "learned_sham": execute(bank, action, command, report, sham=True),
            "learned_offset_analytic_report": execute(bank, action, command, analytic.decode),
            "analytic_offset_learned_report": execute(bank, optional, immediate, report),
        }
        for name, response in learned.items():
            methods.setdefault(name, []).append(response)
    return methods


def weight(rng, count):
    draw = rng.integers(count, size=(BOOTSTRAP_DRAWS, count))
    return (draw[:, :, None] == np.arange(count)).mean(axis=1)


def interval(point, replicates):
    return [float(point), *np.quantile(replicates, (.025, .975)).tolist()]


def summarize(names, truth, band, decision, action, reward):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sw, bw = weight(rng, decision.shape[1]), weight(rng, decision.shape[2])
    correct = decision == truth
    metrics = {"accuracy": correct.mean(axis=-1), "net_return": reward.mean(axis=-1),
               "probe_rate": (action >= 0).mean(axis=-1)}
    means = {key: values.mean(axis=(1, 2)) for key, values in metrics.items()}
    draws = {key: np.einsum("ts,msb,tb->mt", sw, values, bw, optimize=True) for key, values in metrics.items()}
    methods = {}
    for i, name in enumerate(names):
        results = {key: interval(means[key][i], values[i]) for key, values in draws.items()}
        results["by_band"] = [
            {"accuracy": float(correct[i][..., band == j].mean()), "net_return": float(reward[i][..., band == j].mean()),
             "fraction_action": [float((action[i][..., band == j] == probe).mean())
                                 for probe in (-1, *range(len(BASELINES_M)))]}
            for j in range(3)
        ]
        results["mean_per_seed"] = {key: values[i].mean(axis=1).tolist() for key, values in metrics.items()}
        methods[name] = results

    comparisons = {
        "analytic_minus_best_fixed_accuracy": ("analytic_forced", FIXED_FORCED, "accuracy"),
        "analytic_minus_best_fixed_net": ("analytic_optional", FIXED_FORCED + FIXED_OPTIONAL, "net_return"),
        "largest_fixed_minus_normal_accuracy": (FIXED_FORCED[-1], [FIXED_FORCED[0]], "accuracy"),
    }
    if "learned" in names:
        comparisons["learned_minus_best_fixed_net"] = ("learned", FIXED_FORCED + FIXED_OPTIONAL, "net_return")
        comparisons["learned_minus_guess_net"] = ("learned", ["guess"], "net_return")
    paired = {}
    for name, (focal, baselines, metric) in comparisons.items():
        i, other = names.index(focal), [names.index(method) for method in baselines]
        paired[name] = interval(means[metric][i] - means[metric][other].max(),
                                draws[metric][i] - draws[metric][other].max(axis=0))
    return {"methods": methods, "paired": paired}


def evaluate_panel(mode, panel, names, analytic, models, repeats):
    scenes = (len(BATCH_SEEDS), 2 * PAIRS)
    truth, band = np.empty(scenes, dtype=np.int8), np.empty(scenes, dtype=np.int8)
    latent = np.empty((*scenes, 4), dtype=np.float64)
    decision = np.empty((len(names), repeats, *scenes), dtype=np.int8)
    action, reward = np.empty_like(decision), np.empty(decision.shape, dtype=np.float32)
    for j, seed in enumerate(BATCH_SEEDS):
        bank = draw_bank(seed, PAIRS, mode=mode, panel=panel)
        if (not np.array_equal(bank.first[::2], bank.first[1::2])
                or not np.array_equal(bank.probes[::2, 0], bank.probes[1::2, 0])
                or not np.all(bank.labels[::2] + bank.labels[1::2] == 1)):
            raise ValueError("The paired first and repeated-normal RF must have exact label symmetry")
        truth[j], band[j] = bank.labels, bank.band
        latent[j] = np.stack([bank.air_m, bank.slab_m, bank.index, bank.delta_m], axis=-1)
        predictions = predict(bank, analytic, models)
        for i, name in enumerate(names):
            methods = predictions[name]
            for k in range(repeats):
                hypothesis, probe = methods[k if len(methods) > 1 else 0]
                decision[i, k, j], action[i, k, j] = hypothesis, probe
                cost = np.where(probe >= 0, PROBE_COST[probe], 0.)
                reward[i, k, j] = np.where(hypothesis == bank.labels, 1., -1.) - cost
    return summarize(names, truth, band, decision, action, reward), {
        "label": truth, "band": band, "latent": latent, "decision": decision, "action": action, "reward": reward,
    }


def evaluate(out, policies, learned):
    verify_freeze(out)
    reports = {}
    for mode, panels in PANELS.items():
        models = learned[mode]
        names = (*ANALYTIC, *LEARNED) if models else ANALYTIC
        repeats = max(1, len(models))
        archived, reports[mode] = {}, {}
        for panel in panels:
            report, trial = evaluate_panel(mode, panel, names, policies[mode], models, repeats)
            reports[mode][panel] = report
            for key, value in trial.items():
                archived.setdefault(key, []).append(value)
        np.savez_compressed(out / f"{mode}_trials.npz", panels=panels, methods=names, batch_seeds=BATCH_SEEDS,
                            train_seeds=TRAIN_SEEDS if models else (-1,),
                            **{key: np.stack(values) for key, values in archived.items()})
    phase, timing = (reports[mode]["primary"] for mode in ("phase", "timing"))
    timing_gain = timing["paired"]["largest_fixed_minus_normal_accuracy"]
    phase_gain = phase["paired"]["analytic_minus_best_fixed_accuracy"]
    learned_gain = phase["paired"].get("learned_minus_best_fixed_net", [-1., -1.])
    checks = {
        "timing": timing["methods"][FIXED_FORCED[-1]]["accuracy"][0] >= .75 and timing_gain[1] > .10,
        "phase_adaptive": phase_gain[0] >= .03 and phase_gain[1] > 0.,
        "phase_learned": "learned" in phase["methods"] and phase["methods"]["learned"]["accuracy"][0] >= .72
        and learned_gain[0] >= .03 and learned_gain[1] > 0.,
        "rf_controls": all(
            value["accuracy"][0] <= .52 for report in (phase, timing)
            for name, value in report["methods"].items()
            if name in (FIXED_FORCED[0], "analytic_masked", "analytic_sham", "learned_masked", "learned_sham")
        ),
    }
    json_write(out / "results.json", {"baselines_m": BASELINES_M.tolist(), "pairs_per_batch": PAIRS,
                                    "criteria_passed": checks, "modes": reports})
    print(json.dumps({"criteria_passed": checks, "timing_gain": timing_gain,
                      "phase_gain": phase_gain, "phase_learned_gain": learned_gain}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("freeze", "score", "all"), default="all")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    policies = {mode: build_policy(mode) for mode in PANELS}
    models = prepare(args.out, policies) if args.stage != "score" else load_models(args.out)
    if args.stage != "freeze":
        evaluate(args.out, policies, models)


if __name__ == "__main__":
    main()
