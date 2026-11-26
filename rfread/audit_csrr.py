"""Independently audit the Barcelona CSRR source identities and experiment."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from itertools import combinations
from math import hypot, isclose, isfinite, log10
from numbers import Real
from pathlib import Path, PurePosixPath
import re
from statistics import fmean
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "physical_cycles" / "55"
ARCHIVE_SHA256 = "c6ee66eb8268bbbec5d9e47d900f6c9b7f953df81752fb83a7e0cf59e5ae68e1"
FREEZE_SHA256 = "3caead556e6c430f1fcb8533c891b9a442e52d99ccac1900968f0f2cc4f9c4c7"
LEVELS = (10, 20, 30, 40, 50, 60, 70)
TEST_LEVELS = LEVELS[1:-1]
NATIVE_HZ = tuple(range(1_600_000_000, 3_000_000_001, 7_000_000))
DAYS = ("20241217", "20241218", "20241219")
ABS_TOL = 1e-10


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def load_json(path):
    return json.loads(path.read_bytes())


def hash_bytes(payload):
    return sha256(payload).hexdigest()


def hash_file(path):
    return hash_bytes(path.read_bytes())


def verify_local(file):
    path = ROOT / file["path"]
    require(path.stat().st_size == file["bytes"] and hash_file(path) == file["sha256"], f"Source pin differs for {path}")
    return path


def audit_catalog(archive, index):
    entries = {item.filename: item for item in archive.infolist() if not item.is_dir()}
    require(len(entries) == 460 and set(entries) == set(index), "Released file inventory differs")
    records, roles, excluded, baseline, order = [], Counter(), [], {}, {}
    for member, item in entries.items():
        path = PurePosixPath(member)
        session = path.parts[2]
        require(re.fullmatch(r"\d{8}_\d{4}", session) and path.parts[1] == "ethanolWater_Publish",
                f"Unexpected released member identity {path}")
        if len(path.parts) == 5:
            role = "sample"
        elif path.suffix == ".csv":
            role = "baseline"
            require(session not in baseline and path.name.casefold().startswith("baseline"),
                    f"Unexpected baseline candidate {member}")
            baseline[session] = member
        else:
            role = "order"
            require(session not in order and path.suffix == ".txt", f"Unexpected order candidate {member}")
            order[session] = member
        roles[role] += 1
        expected = {"bytes": item.file_size, "compressed_bytes": item.compress_size, "crc32": f"{item.CRC:08x}",
                    "local_header_offset": item.header_offset, "role": role, "session": session}
        if role != "sample":
            require(expected == index[member], f"Independent archive metadata differs for {member}")
            continue
        level_dir = int(path.parent.name.removeprefix("x"))
        head, vial_text, day_file, *instance = path.stem.split("_")
        require(len(instance) <= 1 and re.fullmatch(r"\d{8}", day_file), f"Unsupported vial naming in {member}")
        level, vial = int(head.removeprefix("x")), int(vial_text.removeprefix("v"))
        expected.update({"filename_date": day_file, "filename_repetition": instance[0] if instance else None,
                         "folder_ethanol_percent": level_dir, "prefix_ethanol_percent": level, "vial": vial})
        require(expected == index[member], f"Independent archive metadata differs for {member}")
        if level_dir in LEVELS and level == level_dir:
            records.append({"member": member, "session": session, "day": session[:8], "filename_day": day_file,
                            "level": level, "vial": vial})
        else:
            excluded.append((member, level_dir, level))
    require(roles == {"sample": 450, "baseline": 5, "order": 5}, "Released file roles differ")
    return records, roles, excluded, baseline, order


def audit_order(archive, records, members, receipts):
    by_session = Counter((row["session"], row["vial"]) for row in records)
    matched, summaries, ordered = {}, {}, {}
    for session, member in members.items():
        receipt = receipts[session]
        path = verify_local(receipt)
        contents = archive.read(member)
        require(receipt["member"] == member and contents == path.read_bytes()
                and f"{archive.getinfo(member).CRC:08x}" == receipt["crc32"], f"Original order bytes differ for {session}")
        source = contents.decode("utf-8-sig").splitlines()
        ids, invalid = [], []
        for rank, row in enumerate(source, 1):
            label = row.strip()
            if not label:
                continue
            if label.startswith("x") and label[1:].isdigit():
                ids.append(int(label[1:]))
            else:
                ids.append(None)
                invalid.append({"position": rank, "label": label})
        require(ids == receipt["vial_ids"] and invalid == receipt["invalid_labels"] and len(ids) == 90,
                f"Independent order parse differs for {session}")
        frequency = Counter(ids)
        refs = {vial: (rank - .5) / len(ids) for rank, vial in enumerate(ids, 1)
                if vial is not None and frequency[vial] == 1 and by_session[(session, vial)] == 1}
        matched[session], ordered[session] = refs, ids
        summaries[session] = {"order_entries": len(ids), "invalid_order_entries": frequency[None],
                              "ambiguous_order_ids": sorted(vial for vial in frequency if vial is not None and frequency[vial] > 1),
                              "primary_matches": len(refs)}
    return matched, summaries, ordered


def check_axis(archive, member):
    """Project the first field directly from the stream of spectrum bytes."""
    coordinates = []
    with archive.open(member) as stream:
        for raw in stream:
            field = raw.partition(b",")[0].strip().decode("utf-8-sig")
            if not field:
                continue
            try:
                coordinates.append(float(field))
            except ValueError:
                require(not coordinates and re.fullmatch(r"freq(?:uency)?\s+\(hz\)", field, re.IGNORECASE),
                        f"Invalid coordinate header in {member}")
    require(tuple(coordinates) == NATIVE_HZ, f"Independent coordinate read differs for {member}")


def compare_session_orders(first, last, sequences):
    before, after = sequences[first], sequences[last]
    positions = [{vial: index for index, vial in enumerate(order, 1) if vial is not None} for order in (before, after)]
    common = positions[0].keys() & positions[1].keys()
    common_orders = [[vial for vial in order if vial in common] for order in (before, after)]
    moves = []
    if common_orders[0] != common_orders[1]:
        for vial in sorted(common):
            without = [[item for item in order if item != vial] for order in common_orders]
            if without[0] == without[1]:
                moves.append({"vial": vial, "first_position": positions[0][vial], "last_position": positions[1][vial]})
    same_position = [index for index, (a, b) in enumerate(zip(before, after), 1) if a == b and a is not None]
    shifts = Counter(positions[1][vial] - positions[0][vial] for vial in common)
    return {"first": first, "last": last, "same_position_ids": len(same_position), "same_positions": same_position,
            "shared_valid_ids": len(common), "shift_counts": {str(delta): shifts[delta] for delta in sorted(shifts)},
            "single_move_restores_order_of_shared_ids": moves,
            "valid_ids_only_in_first": sorted(positions[0].keys() - common),
            "valid_ids_only_in_last": sorted(positions[1].keys() - common)}


def independent_reference(out=OUTPUT):
    acquired_file, preview_file = out / "acquisition.json", out / "reference_preview.json"
    acquisition, canonical = load_json(acquired_file), load_json(preview_file)
    require(acquisition["doi"] == "10.17632/25569r4vdn.1" and acquisition["version"] == 1
            and acquisition["archive"]["sha256"] == ARCHIVE_SHA256, "Wrong fixed Mendeley release")
    require(canonical["acquisition_sha256"] == hash_file(acquired_file) and
            canonical["reference_protocol_sha256"] == hash_file(out / "reference_protocol.md"),
            "Reference protocol or acquisition receipt hash differs")
    index = load_json(verify_local(acquisition["member_index"]))["members"]
    source = verify_local(acquisition["archive"])
    verify_local(acquisition["snapshot"])
    start, end = acquisition["archive"]["central_directory_and_end_range"]
    require(hash_bytes(source.read_bytes()[start:end]) == acquisition["archive"]["central_directory_and_end_sha256"],
            "ZIP central directory and end-checksum differs")
    with ZipFile(source) as archive:
        records, roles, excluded, baselines, orders = audit_catalog(archive, index)
        for member in [row["member"] for row in records] + list(baselines.values()):
            check_axis(archive, member)
        matches, order_metrics, order_sequences = audit_order(archive, records, orders, acquisition["order_lists"])
        archive_dates = defaultdict(Counter)
        for info in archive.infolist():
            if info.is_dir():
                continue
            date = "%04d-%02d-%02d" % info.date_time[:3]
            archive_dates[index[info.filename]["session"]][date] += 1
    sessions = sorted(orders)
    labels, crc_days, cells, frequency_days = defaultdict(set), defaultdict(set), defaultdict(list), defaultdict(Counter)
    for row in records:
        day, level, vial = row["day"], row["level"], row["vial"]
        labels[vial].add(level)
        meta = index[row["member"]]
        crc_days[(meta["bytes"], meta["crc32"])].add(day)
        row["order_fraction"] = matches[row["session"]].get(vial)
        cells[(day, level)].append(row)
        frequency_days[day][row["filename_day"]] += 1
    require(all(len(membership) == 1 for membership in labels.values()) and len(labels) == 70,
            "A physical vial label is ambiguous within the locked levels")
    repeated_crc = sum(len(days) > 1 for days in crc_days.values())
    require(repeated_crc == 0, "Cross-day byte repetition would invalidate a released day grouping")
    coverage = [{"day": day, "level": level, "files": len(panel), "vials": len({row["vial"] for row in panel}),
                 "ordered_vials": len({row["vial"] for row in panel if row["order_fraction"] is not None})}
                for (day, level), panel in sorted(cells.items())]
    conflicts = {day: sorted(stamp for stamp in stamps if stamp != day) for day, stamps in frequency_days.items()}
    require(canonical["passed"] and all(row["vials"] >= 8 for row in coverage) and
            canonical["order_control_ready"] == all(row["ordered_vials"] >= 8 for row in coverage)
            and sessions == canonical["sessions"] == acquisition["sessions"] and sorted(frequency_days) == canonical["days"] == list(DAYS)
            and canonical["label_cells"] == coverage and canonical["source_files"] == roles
            and canonical["kept_files"] == len(records) and canonical["frequency_axis_hz"] == list(NATIVE_HZ)
            and canonical["tested_levels"] == list(TEST_LEVELS) and canonical["baseline_coverage_complete"]
            and canonical["baseline_members"] == baselines and canonical["order_coverage"] == order_metrics
            and canonical["folder_filename_date_conflicts"] == {day: stamps for day, stamps in conflicts.items() if stamps},
            "Reference summaries differ")
    require({row["member"]: row for row in records} == {row["member"]: row for row in canonical["sample_members"]},
            "Individual released sample labels, references, or order positions differ")
    require({(item["member"], item["folder_level"], item["file_level"]) for item in canonical["excluded"]} == set(excluded),
            "Excluded sample labels differ")
    return {"source_archive_sha256": ARCHIVE_SHA256,
            "reference_preview_sha256": hash_file(preview_file), "all_source_roles": dict(roles),
            "spectrum_coordinates_checked": len(records) + len(baselines), "frequency_bins": len(NATIVE_HZ),
            "frequency_range_hz": [NATIVE_HZ[0], NATIVE_HZ[-1]], "frequency_step_hz": NATIVE_HZ[1] - NATIVE_HZ[0],
            "file_name_dates_by_folder_date": {day: dict(stamps) for day, stamps in frequency_days.items()},
            "zip_member_dates_by_session": {session: dict(archive_dates[session]) for session in sessions},
            "cross_day_crc_length_collisions": repeated_crc, "main_files": len(records), "main_physical_vials": len(labels),
            "order_matched_files": sum(item["primary_matches"] for item in order_metrics.values()),
            "author_order_comparisons": [compare_session_orders(a, b, order_sequences) for a, b in combinations(sessions, 2)]}


def verify_freeze(out):
    path = out / "freeze.json"
    require(hash_file(path) == FREEZE_SHA256, "Unexpected frozen production design")
    pinned = load_json(path)
    for file, expected in pinned.items():
        require(hash_file(ROOT / file) == expected, f"Frozen file changed: {file}")
    return len(pinned)


def independent_db(archive, member):
    db, axis = [], []
    with archive.open(member) as stream:
        first = next(stream).decode("utf-8-sig").strip().split(",")
        require(first == ["Freq (Hz)", "Real Part", "Imaginary Part"], f"Unrecognized original fields in {member}")
        for line in stream:
            if not line.strip():
                continue
            frequency, real, imag = (float(field) for field in line.split(b","))
            axis.append(frequency)
            require(isfinite(real) and isfinite(imag) and (real != 0 or imag != 0), f"Invalid complex value in {member}")
            db.append(20 * log10(hypot(real, imag)))
    require(tuple(axis) == NATIVE_HZ, f"Spectrum coordinates changed in {member}")
    return np.asarray(db)


def audit_magnitudes(out):
    preview = load_json(out / "reference_preview.json")
    acquisition = load_json(out / "acquisition.json")
    archive_path = verify_local(acquisition["archive"])
    sample_ids = [row["member"] for row in preview["sample_members"]]
    baseline_ids = list(preview["baseline_members"])
    with ZipFile(archive_path) as archive:
        raw = {member: independent_db(archive, member) for member in sample_ids}
        baseline = {session: independent_db(archive, preview["baseline_members"][session]) for session in baseline_ids}
    with np.load(out / "magnitudes.npz", allow_pickle=False) as saved:
        require(set(saved.files) == {"axis_hz", "members", "raw_db", "baseline_sessions", "baseline_db"}
                and saved["members"].tolist() == sample_ids and saved["baseline_sessions"].tolist() == baseline_ids
                and tuple(saved["axis_hz"]) == NATIVE_HZ, "Decoded NPZ does not correspond to the frozen source members")
        difference = 0.
        for array, values in (("raw_db", raw), ("baseline_db", baseline)):
            result = np.stack(tuple(values.values()))
            archived = saved[array]
            require(result.shape == archived.shape, f"Decoded shape differs for {array}")
            difference = max(difference, float(np.max(abs(result - archived))))
        require(difference <= ABS_TOL, f"Independent RF magnitude reconstruction differs by {difference:g} dB")
    return preview["sample_members"], raw, baseline, {"sample_sweeps": len(raw), "baseline_sweeps": len(baseline),
                                                     "native_complex_points": (len(raw) + len(baseline)) * len(NATIVE_HZ),
                                                     "max_absolute_npz_discrepancy_db": difference}


def vial_features(metadata, raw, baselines):
    groups = defaultdict(list)
    for row in metadata:
        groups[(row["day"], row["level"], row["vial"])].append(row)
    keys = sorted(groups)
    packed = tuple(groups[key] for key in keys)
    raw_db = np.stack([np.add.reduce([raw[row["member"]] for row in group]) / len(group) for group in packed])
    aligned = np.stack([np.add.reduce([raw[row["member"]] - baselines[row["session"]] for row in group]) / len(group)
                        for group in packed])
    order_feature = []
    for group in packed:
        ranks = [row["order_fraction"] for row in group if row["order_fraction"] is not None]
        order_feature.append(fmean(ranks) if ranks else np.nan)
    band = [index for index, hz in enumerate(NATIVE_HZ) if 1_900_000_000 <= hz <= 2_300_000_000]
    trough = [NATIVE_HZ[min(band, key=lambda index: signal[index])] / 1.e9 for signal in raw_db]
    point = min(range(len(NATIVE_HZ)), key=lambda index: abs(NATIVE_HZ[index] - 2_100_000_000))
    here = raw_db[:, point]
    return keys, {"raw_full": raw_db, "baseline_subtracted": aligned, "notch_frequency": np.array(trough)[:, None],
                  "point_amplitude": here[:, None], "notch_and_point": np.column_stack((trough, here)),
                  "order_only": np.array(order_feature)[:, None]}


def equal_cell_weights(keys):
    by_day = defaultdict(Counter)
    for day, level, _ in keys:
        by_day[day][level] += 1
    return np.array([1 / len(by_day) / len(by_day[day]) / by_day[day][level] for day, level, _ in keys])


def dual_ridge(features, target, keys, training):
    """Use the training-sample kernel to solve the weighted ridge objective."""
    finite = np.isfinite(features).all(axis=1)
    train = finite & training
    x, y = features[train], target[train]
    w = equal_cell_weights([key for key, use in zip(keys, train) if use])
    origin = w @ x
    centered = x - origin
    deviation = np.sqrt(w @ centered**2)
    width = np.maximum(.01, deviation) if features.shape[1] > 2 else np.where(deviation > 0, deviation, 1.)
    intercept = w @ y
    weight_root = np.sqrt(w)
    inputs = centered * (weight_root[:, None] / width)
    representer = np.linalg.solve(inputs @ inputs.T + np.eye(len(x)), (y - intercept) * weight_root)
    predictions = np.full(len(features), np.nan)
    predictions[finite] = intercept + ((features[finite] - origin) / width) @ (inputs.T @ representer)
    return predictions


def alternate_baseline(raw, baselines, keys, training_days):
    earliest = {day: baselines[min(name for name in baselines if name.startswith(day))] for day in training_days}
    alternate = [earliest[min(day for day in training_days if day != sample[0])] for sample in keys]
    return raw - np.stack(alternate)


def evaluate_vials(keys, features, baselines, dates, *, strict):
    row_days = np.array([key[0] for key in keys])
    row_levels = np.array([key[1] for key in keys])
    target = row_levels / 100.
    out_rows, out_folds = [], []
    for day in dates:
        other_days = tuple(item for item in dates if item != day)
        prediction_features = {name: features[name] for name in ("raw_full", "baseline_subtracted")} if strict else dict(features)
        if not strict:
            prediction_features["wrong_baseline"] = alternate_baseline(features["raw_full"], baselines, keys, other_days)
        train_dates = np.isin(row_days, other_days)
        held = row_days == day
        for level in TEST_LEVELS:
            train = train_dates & (row_levels != level)
            test = held & (row_levels == level)
            require(not np.any(train & (held | (row_levels == level))) and not np.any(test & train), "Holdout overlaps training")
            prediction = {name: dual_ridge(array, target, keys, train) for name, array in prediction_features.items()}
            weight = equal_cell_weights([key for key, use in zip(keys, train) if use])
            prediction["no_rf"] = np.repeat(weight @ target[train], len(keys))
            fold_error = {}
            for method, points in prediction.items():
                errors = [float(abs(value - level / 100.)) for value in points[test] if isfinite(value)]
                fold_error[method] = {"n": len(errors), "mae": fmean(errors) if errors else None}
            matched_model = prediction["baseline_subtracted"]
            alternatives = [matched_model[held & (row_levels == wrong)] for wrong in TEST_LEVELS if wrong != level]
            fold_error["within_day_mispaired"] = {"n": sum(len(z) for z in alternatives),
                                                "mae": fmean(fmean(abs(z - level / 100.)) for z in alternatives)}
            out_folds.append({"day": day, "level": level, "training": int(train.sum()), "test": int(test.sum()),
                              "by_method": fold_error})
            for index in np.flatnonzero(test):
                values = {name: (float(points[index]) if isfinite(points[index]) else None)
                          for name, points in prediction.items()}
                out_rows.append({"day": day, "level": level, "vial": keys[index][2], "predictions": values})
    return out_rows, out_folds


def summarize_panels(folds, days):
    methods = folds[0]["by_method"]

    def average(keep):
        rows = [fold["by_method"] for fold in folds if keep(fold)]
        used = {method: [row[method]["mae"] for row in rows if row[method]["mae"] is not None] for method in methods}
        return {method: fmean(values) if values else None for method, values in used.items()}

    return {"joint_macro_mae": average(lambda fold: True),
            "by_day": {day: average(lambda fold: fold["day"] == day) for day in days},
            "by_level": {str(level): average(lambda fold: fold["level"] == level) for level in TEST_LEVELS},
            "leave_one_day_out": {day: average(lambda fold: fold["day"] != day) for day in days}}


def decide(panel, primary):
    scores = panel["joint_macro_mae"]
    by_day = panel["by_day"].values()
    error = scores[primary]
    checked = {"absolute_error": error <= .10, "above_no_rf": scores["no_rf"] - error >= .03,
               "above_mispaired": scores["within_day_mispaired"] - error >= .03,
               "at_least_two_days": sum(day[primary] < day["no_rf"] for day in by_day) >= 2}
    best = min(("notch_frequency", "point_amplitude"), key=lambda name: scores[name])
    scalar_advantage = scores[best] - error >= .02 and sum(day[primary] < day[best] for day in by_day) >= 2
    rivals = ("raw_full", "wrong_baseline")
    baseline_advantage = (min(scores[name] - error for name in rivals) >= .01
                          and sum(all(day[primary] < day[name] for name in rivals) for day in by_day) >= 2)
    return {"physical_checks": checked, "physical_passed": all(checked.values()), "stronger_than_scalar": scalar_advantage,
            "scalar_comparator": best, "baseline_gain_passed": baseline_advantage}


def compare_tree(independent, published, name):
    if isinstance(independent, dict):
        require(isinstance(published, dict) and set(independent) == set(published), f"Fields differ at {name}")
        for key, value in independent.items():
            compare_tree(value, published[key], f"{name}/{key}")
    elif isinstance(independent, list):
        require(isinstance(published, list) and len(independent) == len(published), f"Length differs at {name}")
        for index, (value, saved) in enumerate(zip(independent, published)):
            compare_tree(value, saved, f"{name}/{index}")
    elif isinstance(independent, Real) and not isinstance(independent, (bool, int)):
        require(isinstance(published, Real) and isclose(independent, published, abs_tol=ABS_TOL, rel_tol=0.),
                f"Numerical mismatch at {name}: {independent!r} and {published!r}")
    else:
        require(independent == published and type(independent) is type(published), f"Value differs at {name}")


def audit(out=OUTPUT):
    pinned = verify_freeze(out)
    references = independent_reference(out)
    metadata, raw, baselines, magnitude_qa = audit_magnitudes(out)
    keys, features = vial_features(metadata, raw, baselines)
    certain_days = tuple(day for day, counts in references["file_name_dates_by_folder_date"].items() if set(counts) == {day})
    rows, folds = evaluate_vials(keys, features, baselines, DAYS, strict=False)
    strict_rows, strict_folds = evaluate_vials(keys, features, baselines, certain_days, strict=True)
    trials = {"rows": rows, "folds": folds, "strict_date_rows": strict_rows, "strict_date_folds": strict_folds}
    compare_tree(trials, load_json(out / "trials.json"), "trials")
    primary = "baseline_subtracted"
    joint = summarize_panels(folds, DAYS)
    strict = summarize_panels(strict_folds, certain_days)
    results = {"primary_method": primary, "scored_sweeps": len(raw), "order_mapped_sweeps": references["order_matched_files"],
               "unique_day_vials": len(keys), "scored_trials": len(rows), "joint": joint, "strict_dates": strict,
               "strict_date_trials": len(strict_rows), **decide(joint, primary)}
    compare_tree(results, load_json(out / "results.json"), "results")
    return {"verified": True, "freeze_sha256": FREEZE_SHA256, "frozen_inputs_verified": pinned,
            "numeric_abs_tolerance": ABS_TOL,
            "verified_artifact_sha256": {name: hash_file(out / name) for name in ("magnitudes.npz", "trials.json", "results.json")},
            "reference": references, "native_s21_check": magnitude_qa, "strict_date_days": list(certain_days),
            "held_predictions_checked": sum(len(row["predictions"]) for row in rows + strict_rows),
            "folds_checked": len(folds) + len(strict_folds), "independent_results": results}


def main():
    result = audit()
    output = OUTPUT / "audit.json"
    output.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print(json.dumps({"verified": result["verified"], "audit_sha256": hash_file(output),
                      "predictions_checked": result["held_predictions_checked"], "folds_checked": result["folds_checked"]}))


if __name__ == "__main__":
    main()
