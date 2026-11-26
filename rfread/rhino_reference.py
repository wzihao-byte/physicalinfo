"""Check the Rhino physical reference and screen windows before opening any RF samples."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.constants import speed_of_light


OUTPUT = Path("results/physical_cycles/47")
SYMBOLS = 100
COORDINATES = ("PosX", "PosY", "PosZ")
SNAPSHOTS = "PoseData/MetaData/Snapshot"


def scaled(dataset):
    values = dataset[...].astype(np.float64)
    scaler = float(np.asarray(dataset.attrs.get("UnitScaler", 1.)).item())
    if not np.isfinite(scaler) or scaler <= 0:
        raise ValueError(f"Invalid unit multiplier for {dataset.name}")
    return values * scaler


def locations(path, kind):
    with h5py.File(path, "r") as hf:
        positions = np.column_stack([scaled(hf[f"PoseData/{name}"]) for name in COORDINATES])
        metadata = hf["PoseData/MetaData"]
        if kind == "sphere":
            index = hf[f"{SNAPSHOTS}/Index"][...].ravel()
            timestamps = scaled(hf[f"{SNAPSHOTS}/TimeStamp"]).ravel()
            return positions, index, timestamps
        angles = scaled(metadata["Angle/BistaticAngle"]).ravel()
        return positions, angles


def check_clock(index, time, reference_index, reference_time, symbol_spacing):
    if index.shape != time.shape or not np.array_equal(index, reference_index):
        raise ValueError("RF and physical coordinates must have identical published snapshot indices")
    if not np.all(np.diff(index.astype(np.int64)) == 1):
        raise ValueError("Nonconsecutive snapshot indices")
    if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("Nonmonotonic or nonfinite physical reference timestamps")
    offset = time - reference_time
    clock_residual = float(np.abs(offset - np.median(offset)).max())
    if clock_residual > symbol_spacing:
        raise ValueError("Physical and RF relative timestamps differ by more than one symbol")
    return {"median_reference_minus_rf_seconds": float(np.median(offset)),
            "max_offset_residual_seconds": clock_residual,
            "median_reference_spacing_seconds": float(np.median(np.diff(time)))}


def slope(series, centered_time):
    weights = centered_time - centered_time.mean(axis=-1, keepdims=True)
    return np.sum(series * weights[:, None, None, :], axis=-1) / np.sum(weights ** 2, axis=-1)[:, None, None]


def screen(tx, rx, spheres, time, frequencies):
    if not np.isfinite(tx).all() or not np.isfinite(rx).all() or not np.isfinite(spheres).all():
        raise ValueError("Nonfinite position metadata")
    starts = np.arange(0, len(time) - SYMBOLS + 1, SYMBOLS)
    rows = starts[:, None] + np.arange(SYMBOLS)
    window_time = time[rows] - time[rows[:, SYMBOLS // 2, None]]
    at = spheres[:, rows, :].transpose(1, 0, 2, 3)[:, None]
    path = np.linalg.norm(at - tx[None, :, None, None, :], axis=-1)
    path = path + np.linalg.norm(at - rx[None, :, None, None, :], axis=-1)
    center_frequency = float(frequencies[len(frequencies) // 2])
    wavelength = speed_of_light / center_frequency
    delay = path[..., SYMBOLS // 2] / speed_of_light
    doppler = -slope(path, window_time) / wavelength
    # Fit local slopes over a quarter-window at each end to screen acceleration.
    left, right = slice(0, SYMBOLS // 4), slice(-SYMBOLS // 4, None)
    drift = np.abs(slope(path[..., right], window_time[:, right]) - slope(path[..., left], window_time[:, left])) / wavelength
    delay_bin = 1. / (len(frequencies) * np.median(np.diff(frequencies)))
    doppler_bin = 1. / (SYMBOLS * np.median(np.diff(time)))
    delay_gap = np.abs(np.diff(delay, axis=-1)[..., 0]) / delay_bin
    doppler_gap = np.abs(np.diff(doppler, axis=-1)[..., 0]) / doppler_bin
    stable = (drift <= .25 * doppler_bin).all(axis=-1)
    separated = stable & (doppler_gap >= 2.) & (np.abs(doppler) >= .6 * doppler_bin).all(axis=-1)
    separated &= doppler.prod(axis=-1) < 0
    selection = {
        "overlap_delay_split_doppler": (delay_gap <= .8) & separated,
        "overlap_both": (delay_gap <= .8) & stable & (doppler_gap <= .7),
        "separated_both": (delay_gap >= 1.3) & separated,
    }
    return starts, delay, doppler, drift, selection, delay_bin, doppler_bin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tx", required=True, type=Path)
    parser.add_argument("--rx", required=True, type=Path)
    parser.add_argument("--spheres", required=True, nargs=2, type=Path)
    parser.add_argument("--axes", required=True, type=Path)
    parser.add_argument("--output", default=OUTPUT, type=Path)
    args = parser.parse_args()
    with np.load(args.axes, allow_pickle=False) as axes:
        time = axes["time_s"].ravel()
        index = axes["snapshot_index"].ravel()
        frequencies = axes["frequency_hz"].ravel()
        angles = axes["angle_deg"].ravel()
    time_delta = np.diff(time)
    if (len(time) != 15600 or len(frequencies) != 1024 or len(angles) != 36
            or not np.allclose(time_delta, 64e-6, atol=1e-8, rtol=0)
            or not np.allclose(np.diff(frequencies), 156250., atol=.1, rtol=0)):
        raise ValueError("Unexpected raw RF axis shape or sample spacing")
    tx, _ = locations(args.tx, "tx")
    rx, rx_angles = locations(args.rx, "rx")
    if not np.array_equal(rx_angles, angles) or tx.shape != (1, 3) or rx.shape != (len(angles), 3):
        raise ValueError("Physical receiver settings must align with the raw RF angle axis")
    sphere_data = [locations(path, "sphere") for path in args.spheres]
    clocks = [check_clock(s_index, s_time, index, time, float(np.median(time_delta)))
              for _, s_index, s_time in sphere_data]
    spheres = np.stack([positions for positions, _, _ in sphere_data])
    if spheres.shape != (2, len(time), 3):
        raise ValueError("Unexpected sphere track shape")
    starts, delay, doppler, drift, selection, delay_bin, doppler_bin = screen(tx, rx, spheres, time, frequencies)
    angle_distance = np.minimum(np.abs((angles + 180.) % 360. - 180.), np.abs(angles % 360. - 180.))
    halves = starts < len(time) / 2
    counts = []
    for i, angle in enumerate(angles):
        panels = {panel: [int(mask[halves, i].sum()), int(mask[~halves, i].sum())] for panel, mask in selection.items()}
        counts.append({"angle_deg": float(angle), "near_endfire": bool(angle_distance[i] <= 10.), "windows_by_half": panels})
    paths = [args.tx, args.rx, *args.spheres, args.axes]
    summary = {
        "files_sha256": {path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        "snapshot_clock": clocks,
        "sampling": {"symbol_spacing_seconds": float(np.median(time_delta)),
                     "max_rf_symbol_spacing_error_seconds": float(abs(time_delta - 64e-6).max()),
                     "delay_bin_seconds": float(delay_bin), "doppler_bin_hz": float(doppler_bin),
                     "windows_per_angle": len(starts)},
        "sphere_separation_m_min_max": np.quantile(np.linalg.norm(spheres[0] - spheres[1], axis=-1), [0., 1.]).tolist(),
        "delay_seconds_min_max": np.quantile(delay, [0., 1.]).tolist(),
        "doppler_hz_min_max": np.quantile(doppler, [0., 1.]).tolist(),
        "angle_counts": counts,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "reference_preview.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(args.output / "reference_windows.npz", angles=angles, starts=starts, delay_s=delay,
                        doppler_hz=doppler, drift_hz=drift, **selection)


if __name__ == "__main__":
    main()
