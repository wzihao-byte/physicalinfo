"""Build window-local MM-Fi visual-reference targets for physical readout.

The 20 observed frames are sampled at 10 Hz, so 19 position differences
span 1.9 s. Positions are wrist minus pelvis in the published skeleton axes.
Both wrists are retained to avoid class-dependent selection. The displacement
is the last three-frame position mean minus the first three-frame mean.
SG5 and SG9 operate within each window, including at its endpoints.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from .common import CACHE, ENVS, NF, W, window_table


FPS = 10.0
PELVIS = 0
WRISTS = (13, 16)
WRIST_NAMES = ("left", "right")
ENDPOINT_FRAMES = 3
SMOOTHING = {"raw": None, "sg5": 5, "sg9": 9}
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "results" / "physical_cycles"


def load_relative_positions(cache, table):
    """Read skeletons in the sequence order used by the RF features."""
    positions = []
    first_window = np.r_[True, table["seq"][1:] != table["seq"][:-1]]
    for env in ENVS:
        with (cache / env / "meta.csv").open(newline="", encoding="utf-8-sig") as source:
            rows = list(csv.DictReader(source))
        env_id = int(env[1:])
        selected = (table["env"] == env_id) & first_window
        expected = list(zip(table["subject"][selected], table["label"][selected]))
        actual = [(int(row["subject"][1:]), int(row["label"])) for row in rows]
        if actual != expected or any(row["env"] != env for row in rows):
            raise ValueError(f"{env}: cache sequence order does not match RF windows")
        gt = np.load(cache / env / "gt.npy", mmap_mode="r")
        if gt.shape != (len(rows), NF, 17, 3):
            raise ValueError(f"{env}: unexpected visual-reference shape {gt.shape}")
        wrist = gt[:, :, WRISTS, :].astype(np.float64)
        positions.append(wrist - gt[:, :, PELVIS:PELVIS + 1, :])
    relative = np.concatenate(positions)
    if not np.isfinite(relative).all():
        raise ValueError("Non-finite visual reference positions")
    return relative


def physical_quantities(window_positions, smoothing):
    p = window_positions
    if smoothing is not None:
        p = savgol_filter(p, smoothing, polyorder=2, axis=1, mode="interp")
    first = p[:, :ENDPOINT_FRAMES].mean(axis=1)
    last = p[:, -ENDPOINT_FRAMES:].mean(axis=1)
    displacement = last - first
    speed = np.linalg.norm(np.diff(p, axis=1), axis=-1).mean(axis=1) * FPS
    return displacement, speed


def within_class(values, labels):
    means = np.stack([values[labels == label].mean(axis=0) for label in np.unique(labels)])
    return values - means[np.searchsorted(np.unique(labels), labels)]


def correlation(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def describe(displacement, speed):
    magnitude = np.linalg.norm(displacement, axis=-1)
    return {
        name: {
            "displacement_magnitude_mean_m": float(magnitude[:, wrist].mean()),
            "displacement_magnitude_p50_p95_m": np.quantile(magnitude[:, wrist], [0.5, 0.95]).tolist(),
            "speed_mean_mps": float(speed[:, wrist].mean()),
            "speed_p50_p95_mps": np.quantile(speed[:, wrist], [0.5, 0.95]).tolist(),
        }
        for wrist, name in enumerate(WRIST_NAMES)
    }


def build(cache, out):
    table = window_table()
    relative = load_relative_positions(cache, table)
    frames = table["start"][:, None] + np.arange(W)
    windows = relative[table["seq"][:, None], frames]
    arrays = dict(table)
    quantities = {}
    audit = {
        "cache": str(cache),
        "reference": "published MM-Fi visual 3D skeleton coordinates in meters",
        "axis_convention": "published skeleton coordinates, no radar extrinsic applied",
        "wrist_joint_indices": dict(zip(WRIST_NAMES, WRISTS)),
        "origin_joint_index": PELVIS,
        "subject_count": int(np.unique(table["subject"]).size),
        "recording_count": len(relative),
        "window_count": len(windows),
        "frames_per_window": W,
        "sampling_hz": FPS,
        "edge_count": W - 1,
        "elapsed_s": (W - 1) / FPS,
        "endpoint_frames_each": ENDPOINT_FRAMES,
        "endpoint_center_separation_s": (W - ENDPOINT_FRAMES) / FPS,
        "per_fold_window_counts": np.bincount((table["subject"] - 1) % 5).tolist(),
        "methods": {},
    }
    for method, smoothing in SMOOTHING.items():
        displacement, speed = physical_quantities(windows, smoothing)
        rev_disp, rev_speed = physical_quantities(windows[:, ::-1], smoothing)
        if not np.allclose(rev_disp, -displacement, rtol=0.0, atol=1e-10):
            raise ValueError(f"{method}: displacement failed the time-reversal check")
        if not np.allclose(rev_speed, speed, rtol=0.0, atol=1e-10):
            raise ValueError(f"{method}: speed failed the time-reversal check")
        arrays[f"displacement_{method}"] = displacement.astype(np.float32)
        arrays[f"speed_{method}"] = speed.astype(np.float32)
        quantities[method] = (displacement, speed)
        audit["methods"][method] = {
            "sg_frames": smoothing,
            "description_by_wrist": describe(displacement, speed),
            "reversal_max_displacement_error_m": float(np.max(np.abs(rev_disp + displacement))),
            "reversal_max_speed_error_mps": float(np.max(np.abs(rev_speed - speed))),
        }

    labels = table["label"]
    base_d, base_s = (within_class(value, labels) for value in quantities["sg5"])
    for method in ("raw", "sg9"):
        displacement, speed = quantities[method]
        d_resid, s_resid = (within_class(value, labels) for value in (displacement, speed))
        audit["methods"][method]["class_residual_correlation_with_sg5"] = {
            name: {
                "displacement_vector": correlation(d_resid[:, wrist], base_d[:, wrist]),
                "speed": correlation(s_resid[:, wrist], base_s[:, wrist]),
            }
            for wrist, name in enumerate(WRIST_NAMES)
        }

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "visual_reference.npz", **arrays)
    (out / "visual_reference_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    audit = build(args.cache, args.out)
    print(f"Built {audit['window_count']:,} visual-reference windows from {audit['recording_count']:,} recordings.")


if __name__ == "__main__":
    main()
