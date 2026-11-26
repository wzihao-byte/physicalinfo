"""Verify what empty and loaded references identify in a two-mode resonator."""

import hashlib
import json
from pathlib import Path

import numpy as np


OUT = Path("results/physical_cycles/56")
COMPOSITION = np.array([140., 110.])
COMMON_DRIFT = np.ones(2)
REFERENCE_FRACTION = .40
TOLERANCE = 1.e-10


def loading_direction(angle_deg):
    magnitude = np.linalg.norm(COMPOSITION)
    parallel = COMPOSITION / magnitude
    perpendicular = np.array([-parallel[1], parallel[0]])
    angle = np.deg2rad(angle_deg)
    return np.cos(angle) * parallel + np.sin(angle) * perpendicular


def spectra_centers(fraction, clock_mhz, load_mhz, angle_deg):
    empty = clock_mhz * COMMON_DRIFT
    standard = empty + load_mhz * loading_direction(angle_deg)
    observed = standard + COMPOSITION * (fraction - REFERENCE_FRACTION)
    return observed, empty, standard


def same_loading_estimate(observed, standard):
    return REFERENCE_FRACTION + (observed - standard) @ COMPOSITION / (COMPOSITION @ COMPOSITION)


def solve_empty(observed, empty, angle_deg):
    design = np.column_stack((COMPOSITION, loading_direction(angle_deg)))
    fraction_delta, loading = np.linalg.solve(design, observed - empty)
    return REFERENCE_FRACTION + fraction_delta, loading


def geometry_audit():
    offset = .15 * np.linalg.norm(COMPOSITION)
    common_states = ((.25, 11., offset), (.55, 11., -offset))
    common_obs = [spectra_centers(*world, 0.) for world in common_states]
    contrast = np.abs(np.array(common_obs[0]) - np.array(common_obs[1])).max(axis=1)
    estimate = [same_loading_estimate(observed, known) for observed, _, known in common_obs]
    separable_states = ((.28, 8., 16.), (.63, -13., -24.))
    independent_obs = [spectra_centers(*world, 35.) for world in separable_states]
    separable = [solve_empty(observed, empty, 35.) for observed, empty, _ in independent_obs]
    areas = []
    unit = COMPOSITION / np.linalg.norm(COMPOSITION)
    for angle in (0., 5., 15., 35., 60., 90.):
        singular = np.linalg.svd(np.column_stack((unit, loading_direction(angle))), compute_uv=False)
        areas.append({"angle_deg": angle, "smallest_singular_value": float(singular[-1]),
                      "condition_number": float(singular[0] / singular[-1]) if singular[-1] > TOLERANCE else None})
    checks = {"unknown_and_empty_alias": bool((contrast[:2] <= TOLERANCE).all()),
              "loaded_standard_recovers_both": bool(np.allclose(estimate, [.25, .55], atol=TOLERANCE, rtol=0.)),
              "separable_empty_recovers_fraction_and_load": bool(np.allclose(separable, [(.28, 16.), (.63, -24.)],
                                                                            atol=TOLERANCE, rtol=0.))}
    return {"checks": checks, "passed": all(checks.values()), "composition_mhz_per_fraction": COMPOSITION.tolist(),
            "protocol_sha256": hashlib.sha256((OUT / "reference_protocol.md").read_bytes()).hexdigest(),
            "collinear_worlds": [{"fraction": world[0], "common_drift_mhz": world[1], "loading_drift_mhz": world[2],
                                  "unknown_mhz": values[0].tolist(), "empty_mhz": values[1].tolist(),
                                  "standard_mhz": values[2].tolist(), "loaded_estimate": prediction}
                                 for world, values, prediction in zip(common_states, common_obs, estimate)],
            "max_between_world_difference_mhz": dict(zip(("unknown", "empty", "standard"), contrast.tolist())),
            "separable_worlds": [{"fraction": world[0], "common_drift_mhz": world[1], "loading_drift_mhz": world[2],
                                  "estimated_fraction": prediction[0], "estimated_loading_mhz": prediction[1]}
                                 for world, prediction in zip(separable_states, separable)],
            "conditioning": areas}


if __name__ == "__main__":
    result = geometry_audit()
    (OUT / "reference_preview.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["checks"]))
    if not result["passed"]:
        raise SystemExit(1)
