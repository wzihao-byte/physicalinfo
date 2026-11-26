"""Independently verify the two-mode reference experiment using conditional covariances."""

from collections import Counter
import hashlib
import json
from math import atan2, cos, radians, sin, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import truncnorm


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "physical_cycles" / "56"
COMPOSITION = np.array([140., 110.])
PRIOR_LOWER, PRIOR_UPPER = .10, .70
PRIOR_MIDPOINT = .40
CLOCK_SD_MHZ, LOAD_SD_MHZ, CENTER_SD_MHZ = 18., 25., 2.
EMPTY_COST, STANDARD_COST = .008, .025
ANGLES = (0, 5, 15, 35, 60, 90)
REPEATABILITY = (0., .25, .50, .75, 1.)
EPISODES, BLOCK_SIZE, BOOTSTRAPS, SHUFFLE_SHIFT = 4096, 128, 2048, 1373
ABS_TOL = 1e-10
FREEZE_SHA256 = "6d89230d7c83127f35020fcd1634aefabcccb883f4bf56a975831cec2af38bfb"
READOUTS = ("spectral", "center")
METHODS = ("passive", "empty", "standard", "trust_repeatable", "mispaired", "independent", "masked")
OBSERVATIONS = ("target", "empty", "standard")
COST = dict(zip(METHODS, (0., EMPTY_COST, STANDARD_COST, STANDARD_COST, STANDARD_COST, STANDARD_COST, 0.)))
EXPERIMENT_PARAMETERS = [(angle, repeatability, LOAD_SD_MHZ) for angle in ANGLES for repeatability in REPEATABILITY]
EXPERIMENT_PARAMETERS.append((35, 1., 0.))
PAIR_CONTRASTS = (("empty", "standard"), ("passive", "empty"), ("mispaired", "standard"), ("empty", "trust_repeatable"))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_json(path):
    return json.loads(path.read_bytes())


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_close(actual, expected, detail, *, atol=ABS_TOL):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0., equal_nan=False, err_msg=detail)


def loading_vector(angle):
    # The physical azimuth of a is atan2(a₂,a₁), independent of the scorer's representation.
    azimuth = atan2(COMPOSITION[1], COMPOSITION[0]) + radians(angle)
    return np.array([cos(azimuth), sin(azimuth)])


def conditional_model(angle, load_sd, repeatability, action):
    """Return the reference filter and conditional target covariance by Schur complement."""
    clock = CLOCK_SD_MHZ**2 * np.ones((2, 2))
    measurement = CENTER_SD_MHZ**2 * np.eye(2)
    loading = load_sd * loading_vector(angle)
    mounted = np.outer(loading, loading)
    observed = measurement + clock + mounted
    if action in ("none", "unrelated"):
        return None, observed
    if action == "empty":
        reference, cross = measurement + clock, clock
    else:
        require(action == "standard", f"Unsupported action {action}")
        reference, cross = observed, clock + repeatability * mounted
    filter_ = np.linalg.solve(reference, cross.T).T
    return filter_, observed - filter_ @ cross.T


def posterior_median(samples, covariance):
    """Whiten the two-mode conditional likelihood and use its bounded inverse CDF."""
    whiten = np.linalg.cholesky(covariance)
    slope = np.linalg.solve(whiten, COMPOSITION)
    transformed = np.linalg.solve(whiten, samples.T).T
    sd = 1. / sqrt(slope @ slope)
    mean = PRIOR_MIDPOINT + (transformed @ slope) * sd**2
    lower = (PRIOR_LOWER - mean) / sd
    upper = (PRIOR_UPPER - mean) / sd
    return truncnorm.ppf(.5, lower, upper, loc=mean, scale=sd)


def predict(target, reference, angle, load_sd, repeatability, action):
    """Use sample-only and prior fallbacks on invalid reference and target episodes."""
    target = np.asarray(target)
    valid = np.isfinite(target).all(axis=-1)
    result = np.full(len(target), PRIOR_MIDPOINT)
    if not np.any(valid):
        return result
    _, single_cov = conditional_model(angle, load_sd, repeatability, "none")
    result[valid] = posterior_median(target[valid], single_cov)
    if reference is None or action in ("none", "unrelated"):
        return result
    usable = valid & np.isfinite(reference).all(axis=-1)
    if np.any(usable):
        filter_, covariance = conditional_model(angle, load_sd, repeatability, action)
        residual = target[usable] - reference[usable] @ filter_.T
        result[usable] = posterior_median(residual, covariance)
    return result


def metric_values(target, estimate):
    diff = np.asarray(estimate) - target
    return {
        "mae": float(np.mean(abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "within_005": float(np.mean(abs(diff) <= .05)),
    }


def paired_interval(target, before, after, indices):
    before_error = np.abs(np.asarray(before) - target)
    after_error = np.abs(np.asarray(after) - target)
    group_means = (before_error - after_error).reshape(-1, BLOCK_SIZE).mean(axis=1)
    means = group_means[indices].mean(axis=1)
    return tuple(np.quantile(means, (.025, .975)))


def ideal_centers(fraction, clock, loading, independent_load, sample_noise, reference_noise,
                  angle, load_sd, repeatability):
    """Reconstruct all alternatives with the same reference noise realization."""
    direction = loading_vector(angle)
    current = loading if load_sd > 0. else np.zeros_like(loading)
    remount = independent_load if load_sd > 0. else np.zeros_like(independent_load)
    empty = clock[:, None] + reference_noise
    standard_load = repeatability * current + sqrt(1. - repeatability**2) * remount
    standard = empty + standard_load[:, None] * direction
    sample = ((fraction - PRIOR_MIDPOINT)[:, None] * COMPOSITION + clock[:, None]
              + current[:, None] * direction + sample_noise)
    return sample, empty, standard


def estimate_spectral_centers(centers, amplitude_noise):
    """Independently refit a sparse set of saved noisy spectra on the frozen template grid."""
    frequencies = np.linspace(-200., 200., 101)
    offsets = np.linspace(-164., 164., 165)
    results = np.full(centers.shape, np.nan)
    for mode, (width, depth) in enumerate(((18., 12.), (24., 8.))):
        curve = -depth / (1. + ((frequencies - centers[:, mode, None]) / width)**2)
        curve = curve + amplitude_noise[:, mode, :]
        curve -= curve.mean(axis=1, keepdims=True)
        template = -depth / (1. + ((frequencies - offsets[:, None]) / width)**2)
        template -= template.mean(axis=1, keepdims=True)
        template /= np.linalg.norm(template, axis=1, keepdims=True)
        score = curve @ template.T
        largest = np.argmax(score, axis=1)
        valid = (0 < largest) & (largest < len(offsets) - 1)
        rows = np.flatnonzero(valid)
        maxima = largest[valid]
        left, peak, right = (score[rows, maxima + i] for i in (-1, 0, 1))
        denominator = 2. * peak - left - right
        correction_mhz = np.divide(right - left, denominator, where=denominator > 0., out=np.zeros_like(denominator))
        results[valid, mode] = offsets[maxima] + correction_mhz
    return results


def audit_geometry():
    preview = read_json(OUTPUT / "reference_preview.json")
    require(preview["passed"], "Frozen noiseless geometry did not pass")
    require(preview["protocol_sha256"] == sha_file(OUTPUT / "reference_protocol.md"),
            "Noiseless geometry protocol changed")
    assert_close(preview["composition_mhz_per_fraction"], COMPOSITION, "Composition sensitivity changed")
    require([row["angle_deg"] for row in preview["conditioning"]] == list(ANGLES), "Noiseless angle cells changed")
    for row in preview["conditioning"]:
        inner = abs(cos(radians(row["angle_deg"])))
        minor = sqrt(1. - inner)
        assert_close(row["smallest_singular_value"], minor, "Noiseless singular value differs")
        expected = sqrt(1. + inner) / minor if minor else None
        if expected is None:
            require(row["condition_number"] is None, "Singular case reports a finite condition number")
        else:
            assert_close(row["condition_number"], expected, "Noiseless condition number differs")
    contrast = preview["max_between_world_difference_mhz"]
    assert_close([contrast["unknown"], contrast["empty"], contrast["standard"]], [0., 0., 42.],
                 "Two distinct fractions do not have the required identical passive and empty readouts")
    for row in preview["collinear_worlds"]:
        assert_close(row["loaded_estimate"], row["fraction"], "Matched loaded reference did not recover composition")
    for row in preview["separable_worlds"]:
        assert_close([row["estimated_fraction"], row["estimated_loading_mhz"]],
                     [row["fraction"], row["loading_drift_mhz"]], "Rotated loading was not recovered")
    return {"angles_checked": len(ANGLES), "alias_max_unknown_mhz": contrast["unknown"],
            "alias_max_empty_mhz": contrast["empty"], "reference_difference_mhz": contrast["standard"]}


def verify_freeze():
    path = OUTPUT / "freeze.json"
    require(sha_file(path) == FREEZE_SHA256, "Round 56 freeze hash changed")
    manifest = read_json(path)
    for name, expected in manifest.items():
        require(sha_file(ROOT / name) == expected, f"Frozen content changed: {name}")
    return len(manifest)


def regenerate_draws():
    generator = np.random.default_rng(56057)
    concentration = generator.uniform(PRIOR_LOWER, PRIOR_UPPER, EPISODES)
    clock = generator.normal(0., CLOCK_SD_MHZ, EPISODES)
    loading = LOAD_SD_MHZ * generator.standard_normal(EPISODES)
    independent_loading = LOAD_SD_MHZ * generator.standard_normal(EPISODES)
    center_noise = [generator.normal(0., CENTER_SD_MHZ, (EPISODES, 2)) for _ in range(2)]
    spectral_noise = [generator.normal(0., .65, (EPISODES, 2, 101)) for _ in range(2)]
    return (concentration, clock, loading, independent_loading, *center_noise), spectral_noise


def verification_predictions(observations, angle, repeatability, loading_sd):
    target, empty, standard = observations
    shuffled = standard[(np.arange(len(standard)) - SHUFFLE_SHIFT) % len(standard)]
    return {
        "passive": predict(target, None, angle, loading_sd, 0., "none"),
        "empty": predict(target, empty, angle, loading_sd, 0., "empty"),
        "standard": predict(target, standard, angle, loading_sd, repeatability, "standard"),
        "trust_repeatable": predict(target, standard, angle, loading_sd, 1., "standard"),
        "mispaired": predict(target, shuffled, angle, loading_sd, repeatability, "standard"),
        "independent": predict(target, shuffled, angle, loading_sd, repeatability, "unrelated"),
        "masked": np.full(len(target), PRIOR_MIDPOINT),
    }


def verify_prediction_cells(fraction, estimates, case, indices):
    panels = {}
    for name, values in estimates.items():
        stats = metric_values(fraction, values)
        panels[name] = {**stats, "cost": COST[name], "net_loss": stats["mae"] + COST[name]}
        for key, expected in panels[name].items():
            assert_close(case["methods"][name][key], expected, f"{name} {key} differs from independent fit")
    differences = {}
    for before, after in PAIR_CONTRASTS:
        name = f"{before}_minus_{after}"
        difference = panels[before]["mae"] - panels[after]["mae"]
        interval = paired_interval(fraction, estimates[before], estimates[after], indices)
        assert_close(case["differences"][name]["estimate"], difference, f"{name} disagrees")
        assert_close(case["differences"][name]["interval95"], interval, f"{name} paired-bootstrap interval differs")
        differences[name] = {"estimate": difference, "interval95": interval}
    best = min(("passive", "empty", "standard"), key=lambda name: panels[name]["net_loss"])
    require(case["best_fixed"] == best, "Optimal fixed action disagrees")
    assert_close(case["independent_minus_passive_max"], 0., "Independent/shuffled control did not equal passive")
    require(np.array_equal(estimates["independent"], estimates["passive"]), "Independent reference changed the estimate")
    return {"methods": panels, "differences": differences, "best_fixed": best}


def verify_spectral_readout(direct, estimated, noise, case):
    checked = 0
    largest_error = 0.
    good_counts = {}
    for index, name in enumerate(OBSERVATIONS):
        good = np.isfinite(estimated[index]).all(axis=1)
        good_counts[name] = int(good.sum())
        quality = case["spectral_center_fit"][name]
        require(quality["successful_sweeps"] == good_counts[name] and quality["total_sweeps"] == EPISODES,
                f"Unverified spectral coverage for {name}")
        rmse = float(np.sqrt(np.mean((estimated[index, good] - direct[index, good])**2)))
        assert_close(quality["center_rmse_mhz"], rmse, f"Spectral center RMSE differs for {name}")
        subset = np.unique(np.r_[np.linspace(0, EPISODES - 1, 25, dtype=int), np.flatnonzero(~good)])
        rebuild = estimate_spectral_centers(direct[index, subset], noise[int(index != 0)][subset])
        values = estimated[index, subset]
        np.testing.assert_allclose(values, rebuild, atol=1.e-8, rtol=0., equal_nan=True, err_msg=f"Spectrum fit differs for {name}")
        finite = np.isfinite(values) & np.isfinite(rebuild)
        largest_error = max(largest_error, float(np.abs(values[finite] - rebuild[finite]).max(initial=0.)))
        checked += rebuild.size
    return checked, largest_error, good_counts


def independent_gates(panels, reports, spectral_counts):
    aligned = panels[0.0, 1.0, LOAD_SD_MHZ]
    remount = panels[0.0, 0.0, LOAD_SD_MHZ]
    rotated = panels[60.0, 1.0, LOAD_SD_MHZ]
    improvement = aligned["differences"]["empty_minus_standard"]
    methods = rotated["methods"]
    dry = reports[35.0, 1.0, 0.0]
    return {
        "collinear_standard": (improvement["estimate"] >= .035 and improvement["interval95"][0] > 0.
                               and aligned["best_fixed"] == "standard"),
        "mispaired_control": aligned["differences"]["mispaired_minus_standard"]["estimate"] >= .025,
        "independent_remount_has_no_meaningful_gain": remount["differences"]["empty_minus_standard"]["estimate"] <= .005,
        "separated_empty": (methods["empty"]["mae"] <= .04 and rotated["differences"]["passive_minus_empty"]["estimate"] >= .03
                            and methods["empty"]["net_loss"] <= methods["standard"]["net_loss"]),
        "no_loading_references_identical": bool(np.array_equal(dry["empty"], dry["standard"])),
        "independent_reference_equivalent_to_passive": all(np.array_equal(r["independent"], r["passive"]) for r in reports.values()),
        "spectral_target_coverage": spectral_counts is None or min(spectral_counts) / EPISODES >= .99,
    }


def audit():
    frozen_sources = verify_freeze()
    geometry = audit_geometry()
    result_path = OUTPUT / "results.json"
    trials_path = OUTPUT / "trials.npz"
    summary = read_json(result_path)
    require(summary["episodes_per_cell"] == EPISODES and summary["model_cells"] == len(EXPERIMENT_PARAMETERS),
            "Round 56 cell or draw count changed")
    require(summary["freeze_sha256"] == FREEZE_SHA256, "Archived results use a different freeze")
    require(len(summary["cases"]) == len(EXPERIMENT_PARAMETERS), "Archived case summaries omit cells")
    regenerated, noise = regenerate_draws()
    fraction = regenerated[0]
    blocks = EPISODES // BLOCK_SIZE
    bootstrap = np.random.default_rng(56058).integers(blocks, size=(BOOTSTRAPS, blocks))
    panels = {name: {} for name in READOUTS}
    fitted = {name: {} for name in READOUTS}
    target_success = []
    checked_centers = spectral_checks = prediction_checks = 0
    max_center_difference = max_spectral_difference = max_prediction_difference = 0.
    with np.load(trials_path, allow_pickle=False) as trials:
        for key, expected in (("readouts", READOUTS), ("methods", METHODS), ("observations", OBSERVATIONS)):
            require(tuple(trials[key].tolist()) == expected, f"Trials {key} axis mismatch")
        np.testing.assert_array_equal(trials["parameters"], EXPERIMENT_PARAMETERS)
        np.testing.assert_array_equal(trials["fraction"], fraction)
        direct = trials["direct_observations_mhz"]
        estimated = trials["spectral_observations_mhz"]
        archive_predictions = trials["predictions"]
        centers_shape = (len(EXPERIMENT_PARAMETERS), len(OBSERVATIONS), EPISODES, 2)
        require(direct.shape == estimated.shape == centers_shape, "Trials observation dimensions differ")
        require(archive_predictions.shape == (len(EXPERIMENT_PARAMETERS), len(READOUTS), len(METHODS), EPISODES),
                "Trials prediction dimensions differ")
        
    for i, (angle, repeatability, loading_sd) in enumerate(EXPERIMENT_PARAMETERS):
        case = summary["cases"][i]
        params = (angle, repeatability, loading_sd)
        require((case["angle_deg"], case["repeatability"], case["loading_sigma_mhz"]) == params,
                "Case appears on an unexpected angle/rho axis")
        expected_direct = np.stack(ideal_centers(*regenerated, angle, loading_sd, repeatability))
        assert_close(direct[i], expected_direct, "Frozen shared draw and direct centers differ")
        checked_centers += expected_direct.size
        max_center_difference = max(max_center_difference, float(abs(direct[i] - expected_direct).max()))

        require(np.array_equal(direct[i, 1], direct[0, 1]), "Empty branch changed shared center noise across cells")
        require(np.array_equal(estimated[i, 1], estimated[0, 1], equal_nan=True),
                "Empty branch changed shared spectral noise across cells")
        angle_first = i - i % len(REPEATABILITY)
        if loading_sd:
            require(np.array_equal(direct[i, 0], direct[angle_first, 0]), "Target center changed when only rho changed")
            require(np.array_equal(estimated[i, 0], estimated[angle_first, 0], equal_nan=True),
                    "Target spectrum changed when only rho changed")
        else:
            require(np.array_equal(direct[i, 1], direct[i, 2]) and
                    np.array_equal(estimated[i, 1], estimated[i, 2], equal_nan=True),
                    "Zero-loading panel did not preserve identical reference draws")

        checked, spectral_error, good = verify_spectral_readout(direct[i], estimated[i], noise, case)
        spectral_checks += checked
        max_spectral_difference = max(max_spectral_difference, spectral_error)
        target_success.append(good["target"])
        for j, values in enumerate((estimated[i], direct[i])):
            reader = READOUTS[j]
            predictions = verification_predictions(values, angle, repeatability, loading_sd)
            rebuilt = np.stack(list(predictions.values()))
            actual = archive_predictions[i, j]
            assert_close(actual, rebuilt, f"{reader} predictions disagree at {params}")
            invalid = ~np.isfinite(values[0]).all(axis=1)
            require(np.all(actual[:, invalid] == PRIOR_MIDPOINT), "Invalid target did not fall back to the prior")
            mispaired_bad = np.roll(~np.isfinite(values[2]).all(axis=1), SHUFFLE_SHIFT)
            for method_id, reference_bad in ((1, ~np.isfinite(values[1]).all(axis=1)),
                                              (2, ~np.isfinite(values[2]).all(axis=1)),
                                              (3, ~np.isfinite(values[2]).all(axis=1)), (4, mispaired_bad)):
                require(np.array_equal(actual[method_id, reference_bad], actual[0, reference_bad]),
                        "Invalid reference did not fall back to sample-only")
            max_prediction_difference = max(max_prediction_difference, float(abs(actual - rebuilt).max()))
            prediction_checks += rebuilt.size
            panels[reader][params] = verify_prediction_cells(fraction, predictions, case[reader], bootstrap)
            fitted[reader][params] = predictions

    gates = {name: independent_gates(panels[name], fitted[name], target_success if name == "spectral" else None)
             for name in READOUTS}
    winners = dict(Counter(panels["spectral"][params]["best_fixed"] for params in EXPERIMENT_PARAMETERS if params[2]))
    require(summary["checks"] == gates, "Frozen gates disagree with independent reconstruction")
    require(summary["spectral_passed"] == all(gates["spectral"].values()), "Top-level gate disagrees")
    require(summary["fixed_winners_spectral_with_loading"] == winners, "Fixed-winner distribution disagrees")
    return {"verified": True, "result_sha256": sha_file(result_path), "trials_sha256": sha_file(trials_path),
            "freeze_sha256": FREEZE_SHA256, "frozen_sources_checked": frozen_sources, "noiseless_geometry": geometry,
            "shared_paired_draws": EPISODES, "cells_checked": len(EXPERIMENT_PARAMETERS),
            "direct_center_values_verified": checked_centers, "max_direct_center_difference_mhz": max_center_difference,
            "spectral_center_values_refit": spectral_checks, "max_spectral_center_difference_mhz": max_spectral_difference,
            "predictions_verified": prediction_checks, "max_prediction_difference_fraction": max_prediction_difference,
            "paired_summary_intervals_verified": len(EXPERIMENT_PARAMETERS) * len(READOUTS) * len(PAIR_CONTRASTS),
            "shuffle_shift": SHUFFLE_SHIFT, "checks": gates, "spectral_gate_passed": all(gates["spectral"].values()),
            "fixed_winners_spectral_with_loading": winners}


def main():
    result = audit()
    path = OUTPUT / "audit.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"verified": result["verified"], "cells_checked": result["cells_checked"],
                      "predictions_verified": result["predictions_verified"], "audit_sha256": sha_file(path)}))


if __name__ == "__main__":
    main()
