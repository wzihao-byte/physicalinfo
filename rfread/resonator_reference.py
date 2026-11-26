"""Score equal-budget references in a controlled two-mode RF resonator."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr, ndtri_exp

from .resonator_reference_geometry import COMPOSITION, COMMON_DRIFT, OUT, REFERENCE_FRACTION, loading_direction


ANGLES = (0., 5., 15., 35., 60., 90.)
REPEATABILITY = (0., .25, .50, .75, 1.)
READOUTS = ("spectral", "center")
METHODS = ("passive", "empty", "standard", "trust_repeatable", "mispaired", "independent", "masked")
OBSERVATIONS = ("target", "empty", "standard")
COST = dict(zip(METHODS, (0., .008, .025, .025, .025, .025, 0.)))
LOWER, UPPER = .10, .70
CLOCK_SIGMA = 18.
CENTER_SIGMA = 2.
N = 4096
SOURCES = (Path("rfread/resonator_reference.py"), Path("rfread/resonator_reference_geometry.py"))
FREQUENCY = np.arange(-200., 201., 4.)
TEMPLATES = np.arange(-164., 165., 2.)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock(out, create=False):
    preview = out / "reference_preview.json"
    geometry = read(preview)
    if not geometry["passed"] or geometry["protocol_sha256"] != digest(out / "reference_protocol.md"):
        raise ValueError("Round 56 geometry evidence failed or changed")
    sources = (*SOURCES, preview, *(out / name for name in ("selection.md", "reference_protocol.md", "protocol.md")))
    expected = {path.as_posix(): digest(path) for path in sources}
    lock_path = out / "freeze.json"
    if lock_path.exists():
        if read(lock_path) != expected:
            raise ValueError("Round 56 frozen experiment inputs changed")
    elif create:
        write(lock_path, expected)
    else:
        raise ValueError("Freeze the Round 56 experiment before generating evaluation data")


def draws():
    rng = np.random.default_rng(56057)
    return {"fraction": rng.uniform(LOWER, UPPER, N), "clock": rng.normal(0., CLOCK_SIGMA, N),
            "load": rng.normal(size=N), "other": rng.normal(size=N),
            "target_jitter": rng.normal(0., CENTER_SIGMA, (N, 2)),
            "reference_jitter": rng.normal(0., CENTER_SIGMA, (N, 2)),
            "target_spectrum_noise": rng.normal(0., .65, (N, 2, len(FREQUENCY))),
            "reference_spectrum_noise": rng.normal(0., .65, (N, 2, len(FREQUENCY)))}


def observations(random, angle, repeatability, loading_sigma):
    direction = loading_direction(angle)
    clock = random["clock"][:, None] * COMMON_DRIFT
    composition = (random["fraction"][:, None] - REFERENCE_FRACTION) * COMPOSITION
    unknown_mount = loading_sigma * random["load"][:, None] * direction
    ref_mount = loading_sigma * (repeatability * random["load"] + np.sqrt(1. - repeatability**2) * random["other"])
    return (composition + clock + unknown_mount + random["target_jitter"], clock + random["reference_jitter"],
            clock + ref_mount[:, None] * direction + random["reference_jitter"])


def fit_centers(centers, noise):
    estimated = np.empty_like(centers)
    for mode, (width, depth) in enumerate(((18., 12.), (24., 8.))):
        line = -depth / (1. + ((FREQUENCY - centers[:, mode, None]) / width)**2) + noise[:, mode, :]
        basis = -1. / (1. + ((FREQUENCY[:, None] - TEMPLATES) / width)**2)
        basis -= basis.mean(axis=0, keepdims=True)
        basis /= np.linalg.norm(basis, axis=0)
        matches = line @ basis
        at = matches.argmax(axis=1)
        interior = (at > 0) & (at < len(TEMPLATES) - 1)
        row = np.flatnonzero(interior)
        center = at[interior]
        previous, current, following = (matches[row, center + i] for i in (-1, 0, 1))
        curvature = previous - 2. * current + following
        shift = np.divide(.5 * (previous - following), curvature, out=np.zeros_like(current), where=curvature < 0.)
        estimated[:, mode] = np.nan
        estimated[interior, mode] = TEMPLATES[center] + 2. * np.clip(shift, -.5, .5)
    return estimated


def truncated_median(location, sigma):
    # Reflect about the prior center so one CDF term remains safely in the lower tail.
    right = location >= REFERENCE_FRACTION
    reflected = REFERENCE_FRACTION + abs(location - REFERENCE_FRACTION)
    lower = (LOWER - reflected) / sigma
    upper = (UPPER - reflected) / sigma
    half_mass = np.logaddexp(log_ndtr(lower), log_ndtr(upper)) - np.log(2.)
    midpoint = reflected + sigma * ndtri_exp(half_mass)
    return np.where(right, midpoint, 2. * REFERENCE_FRACTION - midpoint)


def estimate(target, reference, angle, loading_sigma, *, loaded=False, repeatability=0., independent=False):
    direction = loading_direction(angle)
    common_cov = CLOCK_SIGMA**2 * np.outer(COMMON_DRIFT, COMMON_DRIFT)
    load_cov = loading_sigma**2 * np.outer(direction, direction)
    sweep_cov = CENTER_SIGMA**2 * np.eye(2)
    sample_cov = common_cov + load_cov + sweep_cov
    if reference is None:
        measurements, matrix, signature = target, sample_cov, COMPOSITION
    else:
        ref_cov = common_cov + (load_cov if loaded else 0.) + sweep_cov
        shared = common_cov + (repeatability * load_cov if loaded else 0.)
        if independent:
            shared = np.zeros_like(shared)
        matrix = np.block([[sample_cov, shared], [shared, ref_cov]])
        measurements = np.concatenate((target, reference), axis=1)
        signature = np.r_[COMPOSITION, 0., 0.]
    scaled = np.linalg.solve(matrix, signature)
    information = signature @ scaled
    return truncated_median(REFERENCE_FRACTION + measurements @ (scaled / information), information**-.5)


def predict(inputs, angle, repeatability, sigma):
    target, empty, standard = inputs
    shuffled = np.roll(standard, 1373, axis=0)
    useful = np.isfinite(target).all(axis=1)
    passive = np.full(len(target), REFERENCE_FRACTION)
    passive[useful] = estimate(target[useful], None, angle, sigma)

    def refer(observation, **conditions):
        valid = useful & np.isfinite(observation).all(axis=1)
        pred = passive.copy()
        pred[valid] = estimate(target[valid], observation[valid], angle, sigma, **conditions)
        return pred

    return np.stack((passive, refer(empty), refer(standard, loaded=True, repeatability=repeatability),
                     refer(standard, loaded=True, repeatability=1.), refer(shuffled, loaded=True, repeatability=repeatability),
                     refer(shuffled, loaded=True, repeatability=repeatability, independent=True),
                     np.full(len(target), REFERENCE_FRACTION)))


def paired_interval(left, right, bootstrap):
    delta = left - right
    group_average = delta.reshape(32, 128).mean(axis=1)
    bootstrap_mean = group_average[bootstrap].mean(axis=1)
    return {"estimate": float(delta.mean()), "interval95": np.quantile(bootstrap_mean, (.025, .975)).tolist()}


def summarize(predictions, truth, bootstrap):
    error = predictions - truth
    absolute = abs(error)
    panels = {name: {"mae": float(absolute[i].mean()), "rmse": float(np.sqrt(np.mean(error[i]**2))),
                     "within_005": float(np.mean(absolute[i] <= .05)), "cost": COST[name],
                     "net_loss": float(absolute[i].mean() + COST[name])}
              for i, name in enumerate(METHODS)}
    differences = {f"{left}_minus_{right}": paired_interval(absolute[METHODS.index(left)], absolute[METHODS.index(right)], bootstrap)
                   for left, right in (("empty", "standard"), ("passive", "empty"), ("mispaired", "standard"), ("empty", "trust_repeatable"))}
    best = min(("passive", "empty", "standard"), key=lambda name: panels[name]["net_loss"])
    return {"methods": panels, "differences": differences, "best_fixed": best,
            "independent_minus_passive_max": float(np.max(abs(predictions[0] - predictions[5])))}


def fit_quality(oracle, estimated):
    quality = {}
    for action, actual, fit in zip(OBSERVATIONS, oracle, estimated):
        good = np.isfinite(fit).all(axis=1)
        quality[action] = {"successful_sweeps": int(good.sum()), "total_sweeps": len(good),
                           "center_rmse_mhz": float(np.sqrt(np.mean((fit[good] - actual[good])**2))) if good.any() else None}
    return quality


def assess(cases, predictions, parameters, reader):
    def case(angle, rho, loading=25.):
        return cases[parameters.index((angle, rho, loading))][reader]

    collinear = case(0., 1.)
    aligned = collinear["differences"]["empty_minus_standard"]
    remount = case(0., 0.)["differences"]["empty_minus_standard"]
    separable = case(60., 1.)
    zero_id = parameters.index((35., 1., 0.))
    methods = separable["methods"]
    read_i = READOUTS.index(reader)
    return {"collinear_standard": aligned["estimate"] >= .035 and aligned["interval95"][0] > 0. and collinear["best_fixed"] == "standard",
            "mispaired_control": collinear["differences"]["mispaired_minus_standard"]["estimate"] >= .025,
            "independent_remount_has_no_meaningful_gain": remount["estimate"] <= .005,
            "separated_empty": methods["empty"]["mae"] <= .040 and separable["differences"]["passive_minus_empty"]["estimate"] >= .030
                               and methods["empty"]["net_loss"] <= methods["standard"]["net_loss"],
            "no_loading_references_identical": bool(np.array_equal(predictions[zero_id, read_i, 1], predictions[zero_id, read_i, 2])),
            "independent_reference_equivalent_to_passive": all(row[reader]["independent_minus_passive_max"] <= 1.e-10 for row in cases),
            "spectral_target_coverage": reader == "center" or all(
                row["spectral_center_fit"]["target"]["successful_sweeps"] / N >= .99 for row in cases)}


def score(out):
    lock(out)
    random = draws()
    lookup = np.random.default_rng(56058).integers(32, size=(2048, 32))
    parameters = [(angle, rho, 25.) for angle in ANGLES for rho in REPEATABILITY] + [(35., 1., 0.)]
    cases, predicts, direct_data, spectral_data = [], [], [], []
    empty_origin = random["clock"][:, None] * COMMON_DRIFT + random["reference_jitter"]
    empty_fit = fit_centers(empty_origin, random["reference_spectrum_noise"])
    for angle, repeatability, sigma in parameters:
        centers = observations(random, angle, repeatability, sigma)
        fit = (fit_centers(centers[0], random["target_spectrum_noise"]), empty_fit,
               fit_centers(centers[2], random["reference_spectrum_noise"]))
        direct_data.append(centers)
        spectral_data.append(fit)
        case_predictions = np.stack([predict(inputs, angle, repeatability, sigma) for inputs in (fit, centers)])
        predicts.append(case_predictions)
        cases.append({"angle_deg": angle, "repeatability": repeatability, "loading_sigma_mhz": sigma,
                      "spectral_center_fit": fit_quality(centers, fit), **{
                          reader: summarize(prediction, random["fraction"], lookup) for reader, prediction in zip(READOUTS, case_predictions)}})
    predictions = np.stack(predicts)
    checks = {reader: assess(cases, predictions, parameters, reader) for reader in READOUTS}
    results = {"episodes_per_cell": N, "model_cells": len(cases), "freeze_sha256": digest(out / "freeze.json"),
               "checks": checks, "spectral_passed": all(checks["spectral"].values()),
               "fixed_winners_spectral_with_loading": dict(Counter(row["spectral"]["best_fixed"] for row in cases if row["loading_sigma_mhz"])),
               "cases": cases}
    np.savez_compressed(out / "trials.npz", fraction=random["fraction"], parameters=parameters, readouts=READOUTS,
                        methods=METHODS, observations=OBSERVATIONS, direct_observations_mhz=direct_data,
                        spectral_observations_mhz=spectral_data, predictions=predictions)
    write(out / "results.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("freeze", "score"), required=True)
    args = parser.parse_args()
    if args.stage == "freeze":
        lock(OUT, create=True)
        print(json.dumps({"freeze_sha256": digest(OUT / "freeze.json")}))
    else:
        result = score(OUT)
        print(json.dumps({key: result[key] for key in ("spectral_passed", "checks", "fixed_winners_spectral_with_loading")}))


if __name__ == "__main__":
    main()
