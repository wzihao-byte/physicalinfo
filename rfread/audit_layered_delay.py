"""Audit the layered-delay geometry and frozen score archive independently."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "physical_cycles" / "49"
BASELINES = np.array([0., .15, .30, .60])
COST = .04 + .04 * BASELINES / .60
C_PS = 2e12 / 299_792_458.
CARRIER_PER_PS = .077
PANELS = {"phase": ("primary", "noise", "spacing", "uniform_phase", "clutter"),
          "timing": ("primary", "noise", "spacing")}
TRAIN_SEEDS = np.arange(4901, 4905)
BATCH_SEEDS = np.arange(49000, 49024)
FIXED_FORCED = [f"fixed_forced_{i}" for i in range(len(BASELINES))]
FIXED_OPTIONAL = [f"fixed_optional_{i}" for i in range(len(BASELINES))]
ANALYTIC = {"guess", "analytic_forced", "analytic_optional", "analytic_masked", "analytic_sham",
            *FIXED_FORCED, *FIXED_OPTIONAL}
LEARNED = {"learned", "learned_masked", "learned_sham", "learned_offset_analytic_report",
           "analytic_offset_learned_report"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def ray_length(air_m, slab_m, index, baseline_m):
    """Solve the stationary air/slab offset allocation on the reflecting half-ray."""
    half = baseline_m / 2.
    if half == 0:
        return air_m + index * slab_m

    def path_derivative(air_offset):
        slab_offset = half - air_offset
        return air_offset / np.hypot(air_m, air_offset) - index * slab_offset / np.hypot(slab_m, slab_offset)

    air_offset = brentq(path_derivative, 0., half, xtol=1e-15)
    return np.hypot(air_m, air_offset) + index * np.hypot(slab_m, half - air_offset)


def delay_truth(latent, baseline_m):
    air, slab, index, delta = latent
    baseline = ray_length(air, slab, index, baseline_m)
    motion = ray_length(air + delta, slab, index, baseline_m)
    medium = ray_length(air, slab, index + delta / slab, baseline_m)
    return C_PS * np.array([motion - baseline, medium - baseline])


def phase_of(delay):
    return np.exp(-2j * np.pi * CARRIER_PER_PS * delay)


def verify_geometry():
    from .layered_delay_geometry import optical_half_path, twin_delay_changes_ps

    fixtures = ((.125, .075, 1.03, .00063), (.2, .075, 1.03, .00227),
                (.116, .067, 1.037, -.00230), (.175, .084, 1.061, .00150),
                (.128, .079, 1.040, -.00180), (.155, .071, 1.055, .00082))
    error = 0.
    for geometry in fixtures:
        for baseline in BASELINES:
            independent = delay_truth(geometry, baseline)
            source = np.array(twin_delay_changes_ps(*geometry, baseline))
            error = max(error, float(np.max(abs(independent - source))))
            if baseline == 0:
                require(source[0] == source[1], "The source creates different normal observations.")
            else:
                require(np.sign(independent[1] - independent[0]) == np.sign(geometry[3]),
                        "Layered branch ordering disagrees with the sign of the perturbation.")
    require(error < 2e-8, "The two independent ray calculations disagree.")
    uniform = ray_length(.125, .075, 1., .60)
    require(abs(uniform - np.hypot(.2, .3)) < 1e-14
            and abs(uniform - optical_half_path(.125, .075, 1., .60)) < 1e-14,
            "Uniform material should reduce to a straight ray.")

    def cycle_gap(delta):
        return np.diff(delay_truth((.125, .075, 1.03, delta), .60))[0] * CARRIER_PER_PS - 1.

    crossing = brentq(cycle_gap, .0015, .0018, xtol=1e-15)
    at_crossing = delay_truth((.125, .075, 1.03, crossing), .60)
    chord = abs(np.diff(phase_of(at_crossing))[0])
    require(chord <= 2e-9 and abs(crossing * 1e3 - 1.674) < .001,
            "The stated one-cycle crossing does not follow from the ray geometry.")
    return {
        "independent_ray_method": "Brent root of the optical path derivative over the air offset",
        "maximum_space_delay_disagreement_ps": error,
        "one_cycle_crossing_normal_equivalent_mm": crossing * 1e3,
        "one_cycle_crossing_delay_separation_ps": float(np.diff(at_crossing)[0]),
        "one_cycle_crossing_phasor_distance": float(chord),
    }


def verify_freeze(directory):
    freeze = json.loads((directory / "freeze.json").read_bytes())
    require(np.array_equal(freeze["training_seeds"], TRAIN_SEEDS), "Training seed plan changed.")
    for group, base in (("inputs_sha256", ROOT), ("compiled_sha256", directory)):
        for name, expected in freeze[group].items():
            require(digest(base / name) == expected, f"Frozen input changed at {name}.")
    bench = json.loads((directory / "benchmark.json").read_bytes())
    require(bench["training_prior_only"], "Eligibility no longer uses training priors alone.")
    for mode in PANELS:
        eligible = bench["largest_fixed_training_accuracy"][mode] >= .68
        require(freeze["learning_eligible"][mode] == bench["learning_eligible"][mode] == eligible,
                f"Frozen learning eligibility justifications differ for {mode}.")
    return freeze


def check_archive(archive, mode, eligible):
    panels = list(map(str, archive["panels"]))
    methods = list(map(str, archive["methods"]))
    require(tuple(panels) == PANELS[mode], f"Panel specification changed in {mode}.")
    expected_methods = ANALYTIC | LEARNED if eligible else ANALYTIC
    require(set(methods) == expected_methods and len(methods) == len(expected_methods),
            f"Method coverage changed in {mode}.")
    require(np.array_equal(archive["batch_seeds"], BATCH_SEEDS)
            and np.array_equal(archive["train_seeds"], TRAIN_SEEDS if eligible else [-1]),
            f"Draw counts or seeds changed in {mode}.")
    truth, band, latent = (archive[key] for key in ("label", "band", "latent"))
    scene_shape = (len(panels), len(BATCH_SEEDS), 768)
    require(truth.shape == band.shape == scene_shape and latent.shape == (*scene_shape, 4),
            f"Scene axes changed in {mode}.")
    outcome_shape = (len(panels), len(methods), len(archive["train_seeds"]), *scene_shape[1:])
    for field in ("decision", "action", "reward"):
        require(archive[field].shape == outcome_shape, f"Invalid {mode}/{field} axes.")
    for field in (truth, band, latent):
        require(np.array_equal(field, np.broadcast_to(field[0], field.shape)),
                f"Stress changed held geometry in {mode}.")
    require(np.isin(truth, [0, 1]).all() and (truth[..., ::2] + truth[..., 1::2] == 1).all(),
            "The counterfactual trial labels are unbalanced.")
    require(np.array_equal(band[..., ::2], band[..., 1::2])
            and np.array_equal(latent[..., ::2, :], latent[..., 1::2, :]), "Twins have different geometry.")

    geometry = latent[0, :, ::2]
    for column, holdout in enumerate((((.116, .128), (.155, .175)), ((.067, .071), (.079, .084)),
                                       ((1.037, 1.040), (1.055, 1.061)))):
        values = geometry[..., column]
        supported = np.zeros(values.shape, dtype=bool)
        for lo, hi in holdout:
            supported |= (values >= lo) & (values <= hi)
        require(supported.all(), f"A held coordinate in {mode} overlaps the training interior.")
    require(np.isin(band, [0, 1, 2]).all(), "Invalid held magnitude class.")
    for i, (lo, hi) in enumerate(((.60, .82), (1.50, 1.80), (2.05, 2.30))):
        in_band = band[0, :, ::2] == i
        delta_mm = geometry[..., 3] * 1000
        require(np.all(in_band.sum(axis=-1) == 128)
                and np.all((in_band & (delta_mm > 0)).sum(axis=-1) == 64),
                f"Unequal magnitude or sign prevalence in held band {i}.")
        require(np.all((abs(delta_mm[in_band]) >= lo) & (abs(delta_mm[in_band]) <= hi)),
                f"Held delta falls outside band {i}.")
    return panels, methods


def check_controls(archive, methods):
    action, decision = archive["action"], archive["decision"]
    kept = {
        "analytic_masked": "analytic_forced", "analytic_sham": "analytic_forced",
        "learned_masked": "learned", "learned_sham": "learned",
        "learned_offset_analytic_report": "learned", "analytic_offset_learned_report": "analytic_optional",
    }
    alias_only = set(kept) - {"learned_offset_analytic_report", "analytic_offset_learned_report"}
    controls = []
    for i, name in enumerate(methods):
        a, d = action[:, i], decision[:, i]
        require(np.array_equal(a[..., ::2], a[..., 1::2]), f"First-look action depends on the side in {name}.")
        alias = a[..., ::2] <= 0  # Immediately stop or request normal incidence.
        reports_match = d[..., ::2] == d[..., 1::2]
        require(np.all(reports_match | ~alias), f"Alias-preserving reads distinguish exact twins in {name}.")
        if name in kept:
            require(np.array_equal(a, action[:, methods.index(kept[name])]),
                    f"Requested actions changed in the {name} control.")
        if name in alias_only:
            require(reports_match.all(), f"Sham/noise control reports different twin labels in {name}.")
            controls.append(name)
        if name == "guess":
            require(np.all(a == -1) and np.all(d == 0), "Immediate guess changed.")
        if name in FIXED_FORCED or name in FIXED_OPTIONAL:
            baseline = int(name.rsplit("_", 1)[1])
            allowed = [baseline] if name in FIXED_FORCED else [-1, baseline]
            require(np.isin(a, allowed).all(), f"Fixed baseline changed in {name}.")
    return controls


def verify_observation_replay(mode, panels, archive):
    """Test replayed signals on frozen batches without replaying agent decisions."""
    from .layered_delay_env import draw_bank

    report = {}
    for j in (0, len(BATCH_SEEDS) - 1):
        trial = {}
        banks = {name: draw_bank(int(BATCH_SEEDS[j]), 384, mode=mode, panel=name) for name in panels}
        first = banks["primary"].first
        for p, name in enumerate(panels):
            bank = banks[name]
            require(np.array_equal(bank.first, first), f"Stress changed the common first observation in {mode}/{name}.")
            require(np.array_equal(bank.labels, archive["label"][p, j])
                    and np.array_equal(bank.band, archive["band"][p, j]), "Replay labels or bands differ.")
            latent = np.column_stack((bank.air_m, bank.slab_m, bank.index, bank.delta_m))
            require(np.array_equal(latent, archive["latent"][p, j]), "Replay latent geometry differs.")
            for vector in (bank.first, bank.probes[:, 0], bank.masked_first, bank.masked_second):
                require(np.array_equal(vector[::2], vector[1::2]), f"Aliased twin signal differs in {mode}/{name}.")

        rows = np.arange(0, len(first), 32)
        subset = np.ravel(np.column_stack((rows, rows + 1)))
        labels = archive["label"][0, j, subset]
        latent = archive["latent"][0, j, subset]

        def ideal(scale):
            delays = np.array([[delay_truth(scene, baseline * scale)[label] for baseline in BASELINES]
                               for scene, label in zip(latent, labels)])
            return phase_of(delays) if mode == "phase" else delays

        signal = ideal(1.)
        baseline_noise = banks["primary"].probes[subset] - signal
        followup_noise_err = float(np.max(abs(baseline_noise - baseline_noise[:, :1])))
        require(followup_noise_err < 2e-8, "Action-dependent nuisance changed the probe noise.")
        noise_residual = float(np.max(abs(banks["noise"].probes[subset] - signal - 2. * baseline_noise)))
        require(noise_residual < 2e-8 and np.array_equal(banks["noise"].masked_second, 2. * banks["primary"].masked_second),
                "Follow-up noise does not scale as frozen.")
        spacing = banks["spacing"].probes[subset] - baseline_noise
        error = np.min(np.stack([abs(spacing - ideal(factor)).reshape(len(rows), -1).max(axis=1)
                                 for factor in (.95, 1.05)]), axis=0)
        require(np.max(error) < 2e-8, "The spacing perturbation is not shared within each pair.")
        trial.update(replayed_pairs=384, independently_solved_pairs=len(rows),
                     max_probe_noise_action_residual=followup_noise_err,
                     max_double_noise_residual=noise_residual,
                     max_spacing_model_residual=float(np.max(error)))
        if mode == "phase":
            offset = (banks["uniform_phase"].probes[subset] - baseline_noise) / signal
            per_twin = np.repeat(offset[::2, :1], 2, axis=0)
            phase_residual = float(np.max(abs(offset - per_twin)))
            require(phase_residual < 2e-8 and np.max(abs(abs(per_twin) - 1.)) < 2e-8,
                    "The coherent phase offset is not shared across actions and twins.")
            clutter = .8 * per_twin
            expected = (signal + clutter) * np.conjugate(1. + clutter)
            expected = expected / abs(expected) + baseline_noise
            clutter_residual = float(np.max(abs(banks["clutter"].probes[subset] - expected)))
            require(clutter_residual < 2e-8, "Clutter is not coherent in front of phase normalization.")
            trial.update(max_uniform_phase_residual=phase_residual, max_clutter_model_residual=clutter_residual)
        require(np.any(banks["primary"].masked_first != first - C_PS * archive["latent"][0, j, :, 3]),
                "First-look masking reuses the original noise slot.")
        report[str(BATCH_SEEDS[j])] = trial
    return report


def weights(rng, count):
    selections = rng.integers(0, count, size=(4096, count))
    histograms = np.zeros((4096, count), dtype=np.int16)
    np.add.at(histograms, (np.arange(4096)[:, None], selections), 1)
    return histograms / count


def interval(point, samples):
    return [float(point), *np.percentile(samples, [2.5, 97.5]).tolist()]


def recompute_panel(archive, panel_index, methods):
    seed_count, batch_count = len(archive["train_seeds"]), len(archive["batch_seeds"])
    rng = np.random.default_rng(490090)
    seed_weights = weights(rng, seed_count)
    batch_weights = weights(rng, batch_count)
    label, band = (archive[name][panel_index] for name in ("label", "band"))
    metrics = {key: {} for key in ("accuracy", "net_return", "probe_rate")}
    results = {}
    largest_reward_residual = 0.
    for m, method in enumerate(methods):
        a, d, r = (archive[key][panel_index, m] for key in ("action", "decision", "reward"))
        require(np.isin(a, [-1, 0, 1, 2, 3]).all() and np.isin(d, [0, 1]).all(),
                f"Invalid action or report for {method}.")
        correct = d == label
        probe = a >= 0
        costs = np.zeros(a.shape)
        costs[probe] = COST[a[probe]]
        earned = 2. * correct - 1. - costs
        require(np.array_equal(earned.astype(r.dtype), r), f"Stored reward does not equal net outcome for {method}.")
        largest_reward_residual = max(largest_reward_residual, float(np.max(abs(earned - r))))
        cells = {
            "accuracy": correct.mean(axis=-1),
            "net_return": r.mean(axis=-1),
            "probe_rate": probe.mean(axis=-1),
        }
        method_result = {}
        for key, values in cells.items():
            point = values.mean()
            samples = np.einsum("ds,sb,db->d", seed_weights, values, batch_weights, optimize=True)
            metrics[key][method] = (point, samples)
            method_result[key] = interval(point, samples)
        method_result["mean_per_seed"] = {key: value.mean(axis=1).tolist() for key, value in cells.items()}
        method_result["by_band"] = []
        for k in range(3):
            in_band = band == k
            actions = a[..., in_band]
            method_result["by_band"].append({
                "accuracy": float(np.mean(correct[..., in_band])),
                "net_return": float(np.mean(r[..., in_band])),
                "fraction_action": [float(np.mean(actions == q)) for q in (-1, 0, 1, 2, 3)],
            })
        results[method] = method_result

    comparisons = {
        "analytic_minus_best_fixed_accuracy": ("analytic_forced", FIXED_FORCED, "accuracy"),
        "analytic_minus_best_fixed_net": ("analytic_optional", FIXED_FORCED + FIXED_OPTIONAL, "net_return"),
        "largest_fixed_minus_normal_accuracy": ("fixed_forced_3", ["fixed_forced_0"], "accuracy"),
    }
    if "learned" in methods:
        comparisons.update({
            "learned_minus_best_fixed_net": ("learned", FIXED_FORCED + FIXED_OPTIONAL, "net_return"),
            "learned_minus_guess_net": ("learned", ["guess"], "net_return"),
        })
    paired = {}
    for name, (selected, alternatives, key) in comparisons.items():
        values = metrics[key]
        point, draws = values[selected]
        best_point = max(values[method][0] for method in alternatives)
        best_draws = np.max(np.array([values[method][1] for method in alternatives]), axis=0)
        paired[name] = interval(point - best_point, draws - best_draws)
    return {"methods": results, "paired": paired}, largest_reward_residual


def check_report(independent, archived, label):
    if isinstance(independent, dict):
        require(independent.keys() == archived.keys(), f"Score fields changed in {label}.")
        for key, value in independent.items():
            check_report(value, archived[key], f"{label}/{key}")
    elif isinstance(independent, list):
        require(len(archived) == len(independent), f"Score count changed in {label}.")
        for i, (expected, actual) in enumerate(zip(independent, archived)):
            check_report(expected, actual, f"{label}/{i}")
    elif isinstance(independent, float):
        require(abs(independent - archived) <= 8e-8,
                f"Recomputed statistic differs in {label}: {independent} vs {archived}.")
    else:
        require(independent == archived, f"Recomputed result differs in {label}.")


def primary_gates(recomputed):
    timing = recomputed["timing"]["primary"]
    phase = recomputed["phase"]["primary"]
    gain = phase["paired"]["analytic_minus_best_fixed_accuracy"]
    learned_gain = phase["paired"].get("learned_minus_best_fixed_net", [-1., -1.])
    controls = ("fixed_forced_0", "analytic_masked", "analytic_sham", "learned_masked", "learned_sham")
    return {
        "timing": (timing["methods"]["fixed_forced_3"]["accuracy"][0] >= .75
                   and timing["paired"]["largest_fixed_minus_normal_accuracy"][1] > .10),
        "phase_adaptive": gain[0] >= .03 and gain[1] > 0.,
        "phase_learned": ("learned" in phase["methods"] and phase["methods"]["learned"]["accuracy"][0] >= .72
                          and learned_gain[0] >= .03 and learned_gain[1] > 0.),
        "rf_controls": all(panel["methods"][key]["accuracy"][0] <= .52
                           for panel in (phase, timing) for key in controls if key in panel["methods"]),
    }


def audit(directory):
    freeze = verify_freeze(directory)
    geometry = verify_geometry()
    results_path = directory / "results.json"
    results = json.loads(results_path.read_bytes())
    require(np.array_equal(results["baselines_m"], BASELINES) and results["pairs_per_batch"] == 384,
            "Scored budget differs from protocol.")
    files = {"freeze.json": digest(directory / "freeze.json"), "results.json": digest(results_path)}
    details, recomputed = {}, {}
    shared = None
    for mode in PANELS:
        archive_path = directory / f"{mode}_trials.npz"
        files[archive_path.name] = digest(archive_path)
        with np.load(archive_path, allow_pickle=False) as stored:
            archive = {key: stored[key] for key in stored.files}
        panels, methods = check_archive(archive, mode, freeze["learning_eligible"][mode])
        canonical = tuple(archive[key][0].copy() for key in ("label", "band", "latent"))
        if shared is None:
            shared = canonical
        else:
            require(all(np.array_equal(x, y) for x, y in zip(shared, canonical)),
                    "Measurement mode changed physical held-out geometry.")
        controls = check_controls(archive, methods)
        observation = verify_observation_replay(mode, panels, archive)
        recomputed[mode] = {}
        reward_residuals = {}
        for p, panel in enumerate(panels):
            report, error = recompute_panel(archive, p, methods)
            check_report(report, results["modes"][mode][panel], f"{mode}/{panel}")
            recomputed[mode][panel] = report
            reward_residuals[panel] = error
        details[mode] = {"matched_control_actions_and_reports": controls, "observation_replay": observation,
                         "maximum_float_archive_reward_residual": reward_residuals,
                         "paired_contrasts_recomputed": {name: chart["paired"] for name, chart in recomputed[mode].items()}}
        del archive
    gates = primary_gates(recomputed)
    require(gates == results["criteria_passed"], "Archive criteria differ from the frozen rules.")
    return {
        "sources_sha256": files,
        "all_saved_statistics_reproduced": True,
        "criteria_recomputed": gates,
        "ray_geometry": geometry,
        "modes": details,
        "scope": "Recomputed geometry, selected seeded RF observations and all archived method statistics. "
                 "The audit did not retrain policies.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--geometry-only", action="store_true")
    args = parser.parse_args()
    if args.geometry_only:
        print(json.dumps(verify_geometry(), indent=2, allow_nan=False))
        return
    report = audit(args.directory)
    (args.directory / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["criteria_recomputed"]))


if __name__ == "__main__":
    main()
