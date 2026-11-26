"""Read changes in bistatic excess path length from residential UWB CIR."""

import csv
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .operanet_observations import sha256_file
from .widar_fixed_term import RESULTS

OUT = RESULTS / "29"
SLICES = {"early": (1020, 1200), "late": (3510, 3630)}
NODES = np.array([[5.55, 1.40], [5.30, 2.34], [11.05, 2.65], [10.84, 3.91],
                  [2.26, 1.50], [7.20, 2.97], [2.91, .58]])
LINKS = tuple(itertools.combinations(range(len(NODES)), 2))
CYCLE = np.roll(np.arange(len(LINKS)), -1)
TX, RX = np.array(LINKS).T
C_M_PER_NS = .299792458
TAP_NS = 1e9 / (2 * 499.2e6)
DELAY_NS = np.arange(0, 50, .25)
DELAY_NS = DELAY_NS[(DELAY_NS * C_M_PER_NS >= .90) & (DELAY_NS * C_M_PER_NS <= 9)]
DISTANCE_M = DELAY_NS * C_M_PER_NS
RAW_GAP_NS = np.arange(50) * TAP_NS - 2


def milliseconds(clock):
    h, m, s = clock.split(":")
    seconds, ms = s.split(".")
    return (int(h) * 3600 + int(m) * 60 + int(seconds)) * 1000 + int(ms.ljust(3, "0"))


def read_segment(entry, limits):
    path = Path(entry["path"])
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"Input SHA-256 mismatch: {path}")
    start, end = (v * 1000 for v in limits)
    packet_counts = Counter()
    motion_labels = defaultdict(set)
    tags = defaultdict(list)
    spectra = defaultdict(list)
    baseline_residual = defaultdict(float)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        names = next(reader)
        keys = ("Timestamp", "Activity", "Tx_ID", "Rx_ID", "Tx_Pos_X", "Tx_Pos_Y", "Rx_Pos_X", "Rx_Pos_Y",
                "True_dist_between_Tx_Rx_metres", "GT_X_coord", "GT_Y_coord", "FP_index", "rxPreamCount")
        idx = {name: names.index(name) for name in keys}
        cir = [names.index(f"CIR{k}") for k in range(1, 51)]
        for row in reader:
            tick = milliseconds(row[idx["Timestamp"]])
            if not start <= tick < end:
                continue
            activity = row[idx["Activity"]].strip().lower()
            window = start + 2000 * ((tick - start) // 2000)
            motion_labels[window].add(activity)
            packet_counts[activity] += 1
            if activity != "walk":
                continue
            tx, rx = (int(row[idx[name]]) for name in ("Tx_ID", "Rx_ID"))
            if tx == rx or min(tx, rx) < 0 or max(tx, rx) >= len(NODES):
                raise ValueError(f"Unexpected node IDs in {path}, source row {reader.line_num}")
            pair = tx, rx
            coordinates = tuple(float(row[idx[name]]) for name in ("Tx_Pos_X", "Tx_Pos_Y", "Rx_Pos_X", "Rx_Pos_Y"))
            if tuple(NODES[list(pair)].ravel()) != coordinates:
                raise ValueError(f"Node coordinates changed in {path}, source row {reader.line_num}")
            baseline = float(row[idx["True_dist_between_Tx_Rx_metres"]])
            residual = abs(baseline - float(np.linalg.norm(NODES[tx] - NODES[rx])))
            baseline_residual[pair] = max(baseline_residual[pair], residual)
            if residual > .001:
                raise ValueError(f"Published baseline does not match the planar geometry: {path}")
            point = [float(row[idx[name]] or "nan") for name in ("GT_X_coord", "GT_Y_coord")]
            if np.isfinite(point).all():
                tags[tick // 100].append(point)
            else:
                packet_counts["invalid_tag"] += 1
            if int(row[idx["rxPreamCount"]]) < 64:
                packet_counts["low_pac"] += 1
                continue
            first = abs(float(row[idx["FP_index"]] or "nan"))
            taps = np.asarray([complex(row[i].replace("i", "j")) for i in cir])
            if not np.isfinite(first) or not np.isfinite(taps).all():
                packet_counts["invalid_cir"] += 1
                continue
            tau = RAW_GAP_NS - (first % 1) * TAP_NS
            amplitude = np.interp(DELAY_NS, tau, np.log1p(np.abs(taps)))
            spectra[(tick // 1000, tx, rx)].append(amplitude)
    summaries = {"packets_by_activity_or_exclusion": dict(packet_counts), "directed_node_pairs": len(baseline_residual),
                 "baseline_max_residual_m": max(baseline_residual.values(), default=None)}
    return motion_labels, tags, spectra, summaries


def local_profile(packets):
    if len(packets) < 4:
        return None
    values = np.asarray(packets)
    strength = np.median(abs(values - np.median(values, axis=0)), axis=0)
    total = strength.sum()
    return strength / total if total > 0 else None


def tag_reference(tags, second):
    ticks = [i for i in range(second * 10, second * 10 + 10) if i in tags]
    if len(ticks) < 5 or ticks[-1] - ticks[0] < 6:
        return None
    return np.median([np.median(tags[i], axis=0) for i in ticks], axis=0)


def process_segment(entry, limits):
    labels, tags, spectra, qa = read_segment(entry, limits)
    starts, points, windows, direction_counts = [], [], [], []
    qa["pure_walk_windows"] = sum(activity == {"walk"} for activity in labels.values())
    for tick, activities in sorted(labels.items()):
        if activities != {"walk"}:
            continue
        second = tick // 1000
        first, last = tag_reference(tags, second), tag_reference(tags, second + 1)
        if first is None or last is None:
            continue
        profile = np.full((len(LINKS), 2, len(DISTANCE_M)), np.nan)
        directions = np.zeros(len(LINKS), dtype=np.int8)
        for link, (a, b) in enumerate(LINKS):
            matches = []
            for tx, rx in ((a, b), (b, a)):
                fore = local_profile(spectra.get((second, tx, rx), ()))
                aft = local_profile(spectra.get((second + 1, tx, rx), ()))
                if fore is not None and aft is not None:
                    matches.append((fore, aft))
            if matches:
                profile[link] = np.mean(matches, axis=0)
                directions[link] = len(matches)
        starts.append(second)
        points.append((first, last))
        windows.append(profile)
        direction_counts.append(directions)
    if not starts:
        raise ValueError(f"No walking windows with a qualified tag reference: {entry['path']}")
    stamps, xy, profile = np.array(starts), np.array(points), np.array(windows)
    baseline = np.linalg.norm(NODES[TX] - NODES[RX], axis=-1)
    first_leg = np.linalg.norm(xy[:, None] - NODES[TX, None], axis=-1)
    second_leg = np.linalg.norm(xy[:, None] - NODES[RX, None], axis=-1)
    reference = first_leg + second_leg - baseline[:, None]
    return dict(starts_s=stamps, tag_xy=xy, profiles=profile, directed_coverage=np.array(direction_counts),
                reference_m=reference), qa


def decode(profile):
    reshaped = np.nan_to_num(profile)
    valid = np.isfinite(profile).all(axis=(2, 3))
    strongest = reshaped.argmax(axis=-1)
    onset = (reshaped >= .60 * reshaped.max(axis=-1, keepdims=True)).argmax(axis=-1)
    predictions = {}
    for method, index in (("peak", strongest), ("onset", onset)):
        absolute = DISTANCE_M[index]
        absolute[~valid] = np.nan
        predictions[method] = absolute
    return predictions, valid


def average_per_window(values, mask):
    count = mask.sum(axis=1)
    total = np.where(mask, values, 0).sum(axis=1)
    return np.divide(total, count, out=np.full(len(count), np.nan), where=count > 0)


def cluster_interval(values, masks, batch):
    """Equal-window means within each 10 s block and equal blocks."""
    series = {name: average_per_window(v, masks[name]) for name, v in values.items()}
    names = np.unique(batch)
    means = {}
    for metric, series_values in series.items():
        means[metric] = [float(np.mean(t)) if len(t) else None
                         for block in names for t in [series_values[(batch == block) & np.isfinite(series_values)]]]
    result = {}
    for metric, rows in means.items():
        finite = np.array([v for v in rows if v is not None])
        if len(finite):
            draws = np.random.default_rng(29001).integers(len(finite), size=(10000, len(finite)))
            result[metric] = [float(finite.mean()), *np.quantile(finite[draws].mean(axis=1), [.025, .975]).tolist()]
    return result, means


def direction_scores(estimate, actual):
    return np.where(estimate == 0, .5, np.sign(estimate) == np.sign(actual))


def evaluate(dataset):
    stamps, reference, profile = (dataset[key] for key in ("starts_s", "reference_m", "profiles"))
    decoded, rf_ok = decode(profile)
    delta = reference[:, :, 1] - reference[:, :, 0]
    within = ((reference >= .90) & (reference <= 9)).all(axis=-1)
    eligible = rf_ok & within & (abs(delta) >= .60)
    shifted = np.roll(np.arange(len(stamps)), len(stamps) // 2)
    shifted_ok = abs(stamps - stamps[shifted]) >= 8
    shared = eligible & rf_ok[:, CYCLE] & rf_ok[shifted] & shifted_ok[:, None]
    shared &= (shared.sum(axis=1) >= 3)[:, None]
    discordant = shared & eligible[:, CYCLE] & (np.sign(delta) != np.sign(delta[:, CYCLE]))
    block = stamps // 10
    mass_masks = shared & within[:, CYCLE] & within[shifted]
    def mass(expected):
        near = abs(DISTANCE_M - expected[..., None]) <= .45
        return np.sum(profile * near, axis=-1).mean(axis=-1)
    correct, wrong, other_time = mass(reference), mass(reference[:, CYCLE]), mass(reference[shifted])
    mass_values = {"correct": correct, "wrong": wrong, "time": other_time,
                   "gain_wrong": correct - wrong, "gain_time": correct - other_time}
    mass_summary, mass_blocks = cluster_interval(mass_values, dict.fromkeys(mass_values, mass_masks), block)
    both_directions = np.unique(block[shared.any(axis=1)]).tolist()
    panels = {}
    for method, lengths in decoded.items():
        estimate = lengths[:, :, 1] - lengths[:, :, 0]
        common = average_per_window(estimate, rf_ok)
        compare = {"linked": estimate, "wrong": estimate[:, CYCLE], "time": estimate[shifted],
                   "common": np.broadcast_to(common[:, None], estimate.shape), "zero": np.zeros_like(estimate)}
        values = {}
        abs_err = {name: abs(prediction - delta) for name, prediction in compare.items()}
        for name, prediction in compare.items():
            values[f"mae_{name}"] = abs_err[name]
            values[f"sign_{name}"] = direction_scores(prediction, delta)
        for control in ("wrong", "zero", "common", "time"):
            values[f"mae_gain_{control}"] = abs_err[control] - abs_err["linked"]
        values["discordant_sign_linked"] = values["sign_linked"]
        values["discordant_sign_wrong"] = values["sign_wrong"]
        masks = {key: discordant if key.startswith("discordant") else shared for key in values}
        result, by_block = cluster_interval(values, masks, block)
        recalls, eligible_balanced = [], []
        for b in both_directions:
            group = shared & (block == b)[:, None]
            by_direction = [group & (np.sign(delta) == sign) for sign in (-1, 1)]
            if all(g.any() for g in by_direction):
                rates = [np.nanmean(average_per_window(values["sign_linked"], d)) for d in by_direction]
                recalls.append(float(np.mean(rates)))
                eligible_balanced.append(int(b))
        if recalls:
            item = np.array(recalls)
            draws = np.random.default_rng(29001).integers(len(item), size=(10000, len(item)))
            result["balanced_sign_linked"] = [float(item.mean()),
                                             *np.quantile(item[draws].mean(axis=1), [.025, .975]).tolist()]
        panels[method] = dict(metrics=result, per_block=by_block, balanced_block_ids=eligible_balanced)
        dataset[f"{method}_absolute_m"] = lengths
        for key, prediction in compare.items():
            dataset[f"{method}_{key}_delta_m"] = prediction
    dataset.update(eligible=eligible, scored=shared, discordant=discordant, mass_scored=mass_masks,
                   mass_correct=correct, mass_wrong=wrong, mass_time=other_time, shift_window_index=shifted)
    gate = panels["peak"]["metrics"]
    gate_passed = (len(both_directions) >= 4 and gate["sign_linked"][1] > .5 and
                   min(gate[f"mae_gain_{control}"][1] for control in ("zero", "common", "wrong")) > 0)
    mass_passed = (len(mass_summary) > 0 and
                   min(mass_summary[f"gain_{key}"][1] for key in ("wrong", "time")) > 0)
    return {
        "walk_windows_with_tags": len(stamps),
        "windows_with_scores": int(shared.any(axis=1).sum()),
        "potential_link_windows": int(eligible.sum()),
        "scored_link_windows": int(shared.sum()),
        "discordant_link_windows": int(discordant.sum()),
        "mass_scored_link_windows": int(mass_masks.sum()),
        "positive_negative": [int((shared & (delta > 0)).sum()), int((shared & (delta < 0)).sum())],
        "candidate_block_ids": np.unique(block).tolist(), "scored_block_ids": both_directions,
        "estimators": panels, "mass": {"metrics": mass_summary, "per_block": mass_blocks},
        "primary_gate_passed": bool(gate_passed), "energy_enrichment_passed": bool(mass_passed)
    }


def main():
    protocol_hash = sha256_file(OUT / "protocol.md")
    if protocol_hash != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol digest mismatch")
    manifest = OUT / "acquisition.json"
    source = json.loads(manifest.read_text(encoding="utf-8"))["slices"]
    result, arrays = {}, {}
    for panel, limits in SLICES.items():
        data, audit = process_segment(source[panel], limits)
        result[panel] = {"quality": audit, **evaluate(data)}
        arrays.update({f"{panel}_{name}": value for name, value in data.items()})
        print(panel, result[panel]["scored_link_windows"], result[panel]["primary_gate_passed"],
              result[panel]["energy_enrichment_passed"], flush=True)
    path = OUT / "trials.npz"
    np.savez_compressed(path, distance_grid_m=DISTANCE_M, links=np.array(LINKS), **arrays)
    output = {"protocol_sha256": protocol_hash, "acquisition_sha256": sha256_file(manifest),
              "trials_sha256": sha256_file(path), "panels": result}
    (OUT / "results.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
