"""Score frozen LiDAR surface patches against two native radar point streams."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


DEVICES = ("single", "cascade")
SURFACES = ("floor", "wall")
NORMAL_HALF_WIDTH_M = 0.18
TANGENT_RADIUS_M = 0.33
MIN_FRAMES = 40
MIN_BLOCKS = 8
MIN_GAIN = 0.10
BOOTSTRAP_SEED = 41017
BOOTSTRAP_DRAWS = 10_000
RANGE_EDGES_M = (1.5, 3.0, 5.0, 8.0)
INCIDENCE_EDGES_DEG = (0.0, 15.0, 30.0, 60.0, 90.0)


def _require_shape(name, values, shape, kinds):
    if values.shape != shape or values.dtype.kind not in kinds:
        raise ValueError(f"Invalid shape or dtype for {name}: expected {shape}")


def _load_geometry(path):
    fields = (
        "frame_time_ns", "frame_indices", "scan_time_ns", "block", "surface",
        "patch_id", "range_m", "incidence_deg", "centers", "normals",
    )
    with np.load(path, allow_pickle=False) as archive:
        geometry = {name: archive[name] for name in fields}
    frame_times = geometry["frame_time_ns"]
    n = frame_times.size
    for name in ("frame_time_ns", "block"):
        _require_shape(name, geometry[name], (n,), "iu")
    for name in ("frame_indices", "scan_time_ns"):
        _require_shape(name, geometry[name], (n, 2), "iu")
    _require_shape("patch_id", geometry["patch_id"], (n,), "iuUS")
    _require_shape("surface", geometry["surface"], (n,), "US")
    geometry["surface"] = geometry["surface"].astype(str)
    geometry["patch_id"] = geometry["patch_id"].astype(str)
    if not np.isin(geometry["surface"], SURFACES).all():
        raise ValueError("Surface labels must be floor or wall")
    patch_keys = zip(geometry["surface"], frame_times, geometry["patch_id"])
    if len(set(patch_keys)) != n:
        raise ValueError("A patch ID appears twice in the same surface and frame")

    for name, shape in {
        "range_m": (n,), "incidence_deg": (n,), "centers": (n, 2, 2, 3),
        "normals": (n, 2, 3),
    }.items():
        _require_shape(name, geometry[name], shape, "fiu")
        if not np.isfinite(geometry[name]).all():
            raise ValueError(f"Nonfinite geometry in {name}")
    if np.any(geometry["range_m"] < 0) or not np.all(
        (geometry["incidence_deg"] >= 0) & (geometry["incidence_deg"] <= 90)
    ):
        raise ValueError("Expected nonnegative ranges and grazing angles in [0, 90]")
    normal_lengths = np.linalg.norm(geometry["normals"], axis=2, keepdims=True)
    if not np.allclose(normal_lengths, 1.0, rtol=0, atol=1e-5):
        raise ValueError("Expected unit surface normals")
    geometry["normals"] = geometry["normals"] / normal_lengths

    _, first_row, frame_inverse = np.unique(frame_times, return_index=True, return_inverse=True)
    for name in ("block", "frame_indices", "scan_time_ns"):
        values = geometry[name]
        if not np.array_equal(values, values[first_row][frame_inverse]):
            raise ValueError(f"Inconsistent frozen {name} within a reference frame")
    return geometry


def _finite_scan(points, offsets, index):
    scan = points[offsets[index]:offsets[index + 1]]
    return scan[np.isfinite(scan).all(axis=1)].astype(np.float64, copy=False)


def _inside_cylinder(points, center, normal):
    relative = points - center
    depth = relative @ normal
    tangent = relative - depth[:, None] * normal
    return (np.abs(depth) <= NORMAL_HALF_WIDTH_M) & (
        np.einsum("ij,ij->i", tangent, tangent) <= TANGENT_RADIUS_M ** 2
    )


def _count_hits(geometry, radar_path):
    num_patches = geometry["frame_time_ns"].size
    hits = np.zeros((num_patches, 2, 2), dtype=bool)
    scan_sizes = np.zeros((num_patches, 2), dtype=np.int64)
    finite_sizes = np.zeros_like(scan_sizes)
    with np.load(radar_path, allow_pickle=False) as archive:
        for device_index, device in enumerate(DEVICES):
            points = archive[f"{device}_xyz"]
            times = archive[f"{device}_time_ns"]
            offsets = archive[f"{device}_offsets"]
            _require_shape(f"{device}_xyz", points, (len(points), 3), "fiu")
            _require_shape(f"{device}_time_ns", times, (times.size,), "iu")
            _require_shape(f"{device}_offsets", offsets, (len(times) + 1,), "iu")
            if np.any(times[1:] <= times[:-1]):
                raise ValueError(f"Scan timestamps are not strictly increasing for {device}")
            if offsets[0] != 0 or offsets[-1] != len(points) or np.any(offsets[1:] < offsets[:-1]):
                raise ValueError(f"Malformed scan offsets for {device}")
            indices = geometry["frame_indices"][:, device_index]
            if np.any(indices < 0) or np.any(indices >= len(times)):
                raise ValueError(f"Frozen frame index out of range for {device}")
            if not np.array_equal(times[indices], geometry["scan_time_ns"][:, device_index]):
                raise ValueError(f"Frozen scan timestamps do not match the {device} cache")

            order = np.argsort(indices, kind="stable")
            unique_scans, cuts = np.unique(indices[order], return_index=True)
            end = np.r_[cuts[1:], len(order)]
            for scan_index, start, stop in zip(unique_scans, cuts, end):
                rows = order[start:stop]
                scan = _finite_scan(points, offsets, scan_index)
                scan_sizes[rows, device_index] = offsets[scan_index + 1] - offsets[scan_index]
                finite_sizes[rows, device_index] = len(scan)
                for row in rows:
                    normal = geometry["normals"][row, device_index]
                    for gate, center in enumerate(geometry["centers"][row, device_index]):
                        hits[row, device_index, gate] = np.any(_inside_cylinder(scan, center, normal))
    return hits, scan_sizes, finite_sizes


def _group_means(values, keys):
    unique, inverse, sizes = np.unique(keys, return_inverse=True, return_counts=True)
    sums = np.zeros((len(unique), values.shape[1]))
    np.add.at(sums, inverse, values)
    return sums / sizes[:, None], unique


def _block_rates(hits, frame_times, blocks):
    frame_rates, ordered_frames = _group_means(hits.reshape(len(hits), 4), frame_times)
    _, representative_rows = np.unique(frame_times, return_index=True)
    block_rates, ordered_blocks = _group_means(frame_rates, blocks[representative_rows])
    return block_rates, len(ordered_frames), len(ordered_blocks)


def _estimands(gate_rates):
    single_true, single_control, cascade_true, cascade_control = gate_rates.T
    single_gain = single_true - single_control
    cascade_gain = cascade_true - cascade_control
    return np.column_stack((gate_rates, single_gain, cascade_gain, cascade_gain - single_gain))


def _intervals(block_rates):
    if not len(block_rates):
        return [{"estimate": None, "ci95": None} for _ in range(7)]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(len(block_rates), size=(BOOTSTRAP_DRAWS, len(block_rates)))
    estimates = _estimands(block_rates.mean(axis=0, keepdims=True))[0]
    draws = _estimands(block_rates[indices].mean(axis=1))
    cis = np.quantile(draws, [0.025, 0.975], axis=0).T
    return [{"estimate": float(estimate), "ci95": ci.tolist()} for estimate, ci in zip(estimates, cis)]


def _has_gain(estimate):
    return estimate["ci95"] is not None and estimate["ci95"][0] > 0 and estimate["estimate"] >= MIN_GAIN


def _has_contrast(estimate):
    interval = estimate["ci95"]
    return interval is not None and (interval[0] > 0 or interval[1] < 0) and abs(
        estimate["estimate"]
    ) >= MIN_GAIN


def _patch_count(hits):
    true, control = hits.T
    both = true & control
    return {
        "true_hits": int(true.sum()),
        "control_hits": int(control.sum()),
        "true_only": int((true & ~control).sum()),
        "control_only": int((control & ~true).sum()),
        "both": int(both.sum()),
        "neither": int((~true & ~control).sum()),
        "true_occupancy": float(true.mean()) if len(hits) else None,
        "control_occupancy": float(control.mean()) if len(hits) else None,
    }


def _frame_count(frame_times, rows):
    return int(len(np.unique(frame_times[rows])))


def _summarize(geometry, hits, scan_sizes, finite_sizes, rows):
    frame_times = geometry["frame_time_ns"][rows]
    block_rates, frames, blocks = _block_rates(hits[rows], frame_times, geometry["block"][rows])
    patch_count = int(rows.sum())
    coverage = frames >= MIN_FRAMES and blocks >= MIN_BLOCKS
    rates = _intervals(block_rates)
    summary = {
        "patches": patch_count,
        "frames": frames,
        "blocks": blocks,
        "coverage_passed": coverage,
        "devices": {},
        "cascade_minus_single_gain": rates[6],
        "contrast_passed": coverage and _has_contrast(rates[6]),
    }
    for index, device in enumerate(DEVICES):
        device_hits = hits[rows, index]
        native_empty = scan_sizes[rows, index] == 0
        no_finite = finite_sizes[rows, index] == 0
        summary["devices"][device] = {
            "true_occupancy": rates[2 * index],
            "control_occupancy": rates[2 * index + 1],
            "gain": rates[4 + index],
            "gain_passed": coverage and _has_gain(rates[4 + index]),
            "raw_patch_counts": _patch_count(device_hits),
            "native_empty_frames": _frame_count(frame_times, native_empty),
            "no_finite_point_frames": _frame_count(frame_times, no_finite),
            "any_true_hit_frames": _frame_count(frame_times, device_hits[:, 0]),
            "any_control_hit_frames": _frame_count(frame_times, device_hits[:, 1]),
        }
    return summary


def _strata(values, edges):
    yield "underflow", (None, edges[0]), values < edges[0]
    for low, high in zip(edges[:-1], edges[1:]):
        last = high == edges[-1]
        upper = values <= high if last else values < high
        label = f"[{low:g}, {high:g}{']' if last else ')'}"
        yield label, (low, high), (values >= low) & upper
    yield "overflow", (edges[-1], None), values > edges[-1]


def _summarize_all(geometry, hits, scan_sizes, finite_sizes, axes):
    results = {}
    for surface in SURFACES:
        rows = geometry["surface"] == surface
        surface_summary = _summarize(geometry, hits, scan_sizes, finite_sizes, rows)
        diagnostics = {}
        for name, edges in (("range_m", RANGE_EDGES_M), ("incidence_deg", INCIDENCE_EDGES_DEG)):
            diagnostics[name] = {}
            for label, bounds, stratum in _strata(geometry[name], edges):
                group = _summarize(geometry, hits, scan_sizes, finite_sizes, rows & stratum)
                diagnostics[name][label] = {"bounds": list(bounds), **group}
        results[surface] = {**surface_summary, "diagnostic_strata": diagnostics}
    floor, wall = results["floor"], results["wall"]
    for surface in SURFACES:
        summary = results[surface]
        summary["contrast_passed"] &= all(axes.values())
        for device in DEVICES:
            panel = summary["devices"][device]
            panel["declared_axis_compatible"] = axes[device]
            panel["gain_passed"] &= axes[device]
    for device in DEVICES:
        floor_device = floor["devices"][device]
        wall_device = wall["devices"][device]
        interval = floor_device["gain"]["ci95"]
        floor_device["meaningful_gain_ruled_out"] = (
            floor["coverage_passed"] and wall_device["gain_passed"]
            and interval is not None and interval[1] < MIN_GAIN
        )
    return results


def _write_patch_scores(path, geometry, hits, scan_sizes, finite_sizes):
    fields = ("surface", "frame_time_ns", "block", "patch_id", "range_m", "incidence_deg")
    device_fields = ("frame_index", "scan_time_ns", "scan_points", "finite_scan_points", "true_hit", "control_hit")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([*fields, *(f"{device}_{field}" for device in DEVICES for field in device_fields)])
        for row in range(len(hits)):
            values = [geometry[field][row].item() for field in fields]
            for index in range(len(DEVICES)):
                values.extend([
                    int(geometry["frame_indices"][row, index]),
                    int(geometry["scan_time_ns"][row, index]),
                    int(scan_sizes[row, index]),
                    int(finite_sizes[row, index]),
                    *hits[row, index].astype(int).tolist(),
                ])
            writer.writerow(values)


def score(geometry_path, radar_path, output_dir, compatible_axes):
    """Score the two unchanged radar streams at the frozen patch opportunities."""
    geometry = _load_geometry(geometry_path)
    if set(compatible_axes) != set(DEVICES):
        raise ValueError("Both declared sensor axes must be checked before scoring.")
    hits, scan_sizes, finite_sizes = _count_hits(geometry, radar_path)
    result = {
        "settings": {
            "normal_half_width_m": NORMAL_HALF_WIDTH_M,
            "tangent_radius_m": TANGENT_RADIUS_M,
            "minimum_reference_frames": MIN_FRAMES,
            "minimum_reference_blocks": MIN_BLOCKS,
            "minimum_meaningful_gain": MIN_GAIN,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "aggregation": "equal patches within each frame, equal frames within each block, equal blocks",
            "incidence_definition": "grazing angle measured from the plane",
        },
        "surfaces": _summarize_all(geometry, hits, scan_sizes, finite_sizes, compatible_axes),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".surface-score-", dir=output_dir) as directory:
        staging = Path(directory)
        patches = staging / "patch_scores.csv"
        _write_patch_scores(patches, geometry, hits, scan_sizes, finite_sizes)
        result["patch_scores_sha256"] = hashlib.sha256(patches.read_bytes()).hexdigest()
        summary = staging / "results.json"
        summary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        patches.replace(output_dir / patches.name)
        summary.replace(output_dir / summary.name)
    return result
