"""Independently audit the KU Leuven optical and OFDM experiment records."""

from ast import literal_eval
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import md5, sha256
from itertools import combinations
import json
from math import dist, log10
from pathlib import Path
from statistics import mean, median
from zlib import crc32

import numpy as np
from numpy.testing import assert_allclose


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "physical_cycles" / "51"
TX_MARKERS = ("C2", "C3")
RX_MARKERS = ("C6", "C1", "C5", "C4")
TX_IDS = ("tx:usrp_n321_1:0", "tx:usrp_n321_1:1")
RX_IDS = ("rx:usrp_n321_1:0", "rx:usrp_n321_1:1", "rx:usrp_n321_2:0", "rx:usrp_n321_2:1")
RESOLUTION_M = 299_792_458 / 198_000_000
POSITIONS = tuple(range(1, 17))
TOLERANCE = 1e-9
C = 299_792_458.
METHODS = ("subtracted", "aligned_only", "phase_scramble")
GRID = np.linspace(0., 5., 201)
REPEAT_PLACEMENTS = {2, 5, 8, 12, 15}
BLANK_ROLES = {2: "anchor", 5: "anchor", 8: "template", 11: "template", 14: "template", 17: "sham", 20: "sham"}
SOURCE_FILES = (
    "rfread/ku_ofdm.py", "rfread/ku_ofdm_geometry.py", "rfread/ku_ofdm_metadata.py",
    "rfread/ku_ofdm_reference.py", "rfread/ku_ofdm_plan.py", "rfread/ku_ofdm_raw_cache.py",
    "rfread/ku_ofdm_signal.py", "rfread/operanet_acquire.py",
)
PROTOCOL_FILES = ("acquisition.json", "reference_protocol.md", "reference_preview.json", "selection.md",
                  "protocol.md", "frame_plan.json", "frame_plan.sha256", "reference_readout.md")
SAMPLE_RATE = 245_760_000
SIGNED_BINS = np.r_[np.arange(-3300, 0), np.arange(1, 3301)]
TONES_HZ = SIGNED_BINS * 30_000.
OVERSAMPLED_SIZE = 32768
PATH_DT_M = C / (4 * SAMPLE_RATE)
HANN = np.hanning(len(SIGNED_BINS))
HANN /= HANN.sum()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def verify_asset(item):
    path = ROOT / item["path"]
    payload = path.read_bytes()
    require(len(payload) == item["bytes"] and sha256(payload).hexdigest() == item["sha256"],
            f"Asset extent or SHA-256 changed for {path.name}")
    if "md5" in item:
        require(md5(payload, usedforsecurity=False).hexdigest() == item["md5"],
                f"Published MD5 changed for {path.name}")
    if "crc32" in item:
        require(f"{crc32(payload):08x}" == item["crc32"], f"ZIP CRC changed for {path.name}")
    return path


def optical_points(path):
    placed, markers = [], {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.reader(source):
            if len(row) != 13:
                continue
            if row[6] in (*TX_MARKERS, *RX_MARKERS):
                require(row[6] not in markers, f"Repeated optical marker {row[6]}")
                markers[row[6]] = tuple(value / 1000 for value in literal_eval(row[7]))
            if row[-1].startswith("("):
                placed.append(tuple(value / 1000 for value in literal_eval(row[-1])))
    require(len(placed) == 16 and len(markers) == 6, "Optical target or sensor coordinates are missing")
    return tuple(markers[m] for m in TX_MARKERS), tuple(markers[m] for m in RX_MARKERS), placed


def survey_schedule(frames, placed, run_folder, index):
    members = {item["member"] for item in index.values()}
    seen_file, timestamps, role_counts, contexts = set(), [], Counter(), defaultdict(list)
    for frame_number, frame in enumerate(frames):
        full_name = f"{run_folder}/{frame['file']}"
        tx, = frame["active_tx_stream_ids"]
        tx_number = TX_IDS.index(tx)
        stage = frame["stage"]
        tick, = set(frame["rx_start_ticks"])
        require(len(frame["rx_start_ticks"]) == 4 and frame["frame_index"] == frame_number + 1
                and frame["acquisition_index"] == frame_number and full_name not in seen_file and full_name in members
                and tx_number == frame_number % 2
                and abs(tick / 245_760_000 - frame["rx_device_time_s"]) < 5e-6,
                f"Frame order, clock, stream or ZIP name changed at slot {frame_number}")
        seen_file.add(full_name)
        timestamps.append(tick)
        position = frame.get("position_index")
        require((frame_number < 640 and stage == "target" and position == 1 + frame_number // 40)
                or (frame_number >= 640 and stage == "background_reference" and position is None),
                "Target or blank stage does not match the optical schedule")
        role_counts[stage, position, tx] += 1
        if position is not None:
            contexts[position].append(frame["measurement_context"])
    require(len(frames) == 680 and len(members) == 682
            and all(a < b for a, b in zip(timestamps, timestamps[1:]))
            and len(role_counts) == 34 and set(role_counts.values()) == {20},
            "Recording schedule or ZIP member count changed")

    points, csv_maximum, motion = [], 0., []
    for position, csv_point in zip(POSITIONS, placed):
        items = contexts[position]
        settled = [row["mocap_sample_after_settling"]["projected_position_m"] for row in items]
        saved = [row["mocap_sample_at_frame_save"]["projected_position_m"] for row in items]
        center = tuple(median(column) for column in zip(*settled))
        csv_maximum = max(csv_maximum, max(abs(a - b) for p in settled for a, b in zip(p, csv_point)))
        motion.extend(dist(center, point) for point in saved)
        points.append(center)
    require(csv_maximum < 1e-7 and max(motion) < .002, "Optical reference movement or registration changed")
    return points, csv_maximum, max(motion)


def candidate_groups(excess, gap):
    rows, signs = [], defaultdict(set)
    for (tx, rx), values in excess.items():
        for a, b in combinations(POSITIONS, 2):
            before, after = values[a], values[b]
            delta = after - before
            if min(before, after) < RESOLUTION_M or abs(delta) < gap:
                continue
            signs[a, b].add((tx, 1 if delta > 0 else -1))
            rows.append({"tx": tx, "rx": rx, "first_position_index": a - 1, "last_position_index": b - 1,
                         "first_position": a, "last_position": b, "first_excess_m": before,
                         "last_excess_m": after, "delta_m": delta})
    opposite = sum(any((0, sign) in pair and (1, -sign) in pair for sign in (-1, 1)) for pair in signs.values())
    return rows, sorted(set(position for pairs in signs for position in pairs)), len(signs), opposite


def audit_reference(out):
    acq = out / "acquisition.json"
    receipt = read_json(acq)
    reference = read_json(out / "reference_preview.json")
    assets = {key: verify_asset(item) for key, item in receipt["files"].items()}
    index = read_json(verify_asset(receipt["index_cache"]))
    verify_asset(receipt["raw_ranges"])
    run = read_json(assets["run.json"])
    require(reference["sources_sha256"] == {"run.json": digest(assets["run.json"]), "acquisition.json": digest(acq)}
            and receipt["rx_iq_members_read"] == 0, "Geometry preview is not pinned to metadata-only sources")
    geometry = receipt["geometry"]
    require(tuple(geometry["tx_marker_order"]) == TX_MARKERS and tuple(geometry["rx_marker_order"]) == RX_MARKERS
            and tuple(geometry["tx_stream_ids"]) == TX_IDS and tuple(geometry["rx_stream_ids"]) == RX_IDS,
            "Published marker-to-stream order differs")
    tx, rx, placed = optical_points(assets["setups.csv"])
    extras, csv_max, maximum_motion = survey_schedule(run["frames"], placed, index["run_folder"], index["members"])
    assert_allclose(tx, geometry["tx_xy_m"], atol=TOLERANCE, rtol=0.)
    assert_allclose(rx, geometry["rx_xy_m"], atol=TOLERANCE, rtol=0.)
    assert_allclose(extras, [item["xy_m"] for item in geometry["positions"]], atol=TOLERANCE, rtol=0.)
    direct = [[dist(t, r) for r in rx] for t in tx]
    assert_allclose(direct, geometry["direct_path_m_by_tx_rx"], atol=TOLERANCE, rtol=0.)
    assert_allclose(csv_max, geometry["csv_to_run_maximum_coordinate_difference_m"], atol=TOLERANCE, rtol=0.)
    assert_allclose(reference["path_resolution_m"], RESOLUTION_M, atol=TOLERANCE, rtol=0.)
    excess = {(i, j): {p: dist(t, point) + dist(point, r) - direct[i][j] for p, point in zip(POSITIONS, extras)}
              for i, t in enumerate(tx) for j, r in enumerate(rx)}
    for i, j in excess:
        saved = [item["excess_path_m_by_tx_rx"][i][j] for item in geometry["positions"]]
        assert_allclose(list(excess[i, j].values()), saved, atol=TOLERANCE, rtol=0.)
    groups = {}
    discrete = ("tx", "rx", "first_position", "last_position", "first_position_index", "last_position_index")
    continuous = ("first_excess_m", "last_excess_m", "delta_m")
    for key, gap in (("one_bin", RESOLUTION_M), ("half_bin", RESOLUTION_M / 2)):
        rows, covered, n_pairs, opposite = candidate_groups(excess, gap)
        published = reference["candidate_groups"][key]
        require(len(rows) == len(published["candidates"]) and n_pairs == published["distinct_pose_pairs"]
                and covered == published["distinct_positions"] and opposite == published["opposite_direction_on_both_tx"],
                f"Coverage and direction counts changed for {key}")
        for independent, expected in zip(rows, published["candidates"]):
            require(all(independent[k] == expected[k] for k in discrete), f"Pair order or identity changed for {key}")
            assert_allclose([independent[k] for k in continuous], [expected[k] for k in continuous], atol=TOLERANCE, rtol=0.)
        groups[key] = {"comparisons": len(rows), "distinct_positions": covered, "distinct_pose_pairs": n_pairs,
                       "opposite_direction_on_both_tx": opposite}
    return {"planar_geometry_verified": True, "frames_in_source": len(run["frames"]), "optical_groups": groups,
            "csv_to_run_max_m": csv_max, "maximum_target_motion_m": maximum_motion}, excess, run, index


def verify_plan(out, run):
    plan_path = out / "frame_plan.json"
    frozen_plan = read_json(plan_path)
    plan_hash = digest(plan_path)
    require(plan_hash == (out / "frame_plan.sha256").read_text(encoding="utf-8").strip(),
            "Frame plan digest differs")
    original = read_json(out / "acquisition.json")
    require(all(frozen_plan[f"{key}_sha256"] == digest(out / name) for key, name in
                (("protocol", "protocol.md"), ("reference", "reference_preview.json"), ("acquisition", "acquisition.json")))
            and frozen_plan["run_sha256"] == original["files"]["run.json"]["sha256"],
            "Plan does not pin its source schedule, geometry and protocol")
    expected = []
    for absolute_index, frame in enumerate(run["frames"]):
        local = absolute_index % 40
        tx, repeat = local % 2, local // 2 + 1
        position = absolute_index // 40 + 1 if absolute_index < 640 else None
        if position is None:
            role = BLANK_ROLES.get(repeat)
        else:
            role = "primary" if repeat == 10 else "repeat" if repeat == 16 and position in REPEAT_PLACEMENTS else None
        if role:
            expected.append({"role": role, "tx": tx, "position": position, "run_file": frame["file"],
                             "acquisition_index": absolute_index, "frame_index": repeat})
    require(expected == frozen_plan["frames"] and len({row["run_file"] for row in expected}) == 56,
            "Plan does not reproduce the disjoint preregistered schedule")
    return frozen_plan, plan_hash


def verify_freeze(out):
    frozen = read_json(out / "freeze.json")
    expected = {name: digest(ROOT / name) for name in SOURCE_FILES}
    expected.update({(out / name).relative_to(ROOT).as_posix(): digest(out / name) for name in PROTOCOL_FILES})
    require(frozen == expected, "Frozen sources or input hashes changed")
    return digest(out / "freeze.json")


def verify_receipt(out, original, plan, plan_hash, index, subset):
    path = out / f"rf_{subset}_receipt.json"
    receipt = read_json(path)
    expected = [row for row in plan["frames"] if (row["position"] is None) == (subset == "empty")]
    rows = receipt["frames"]
    require(receipt["archive"] == original["archive"] and receipt["plan_sha256"] == plan_hash
            and receipt["acquisition_sha256"] == plan["acquisition_sha256"]
            and receipt["run_sha256"] == plan["run_sha256"]
            and receipt["zip_index_sha256"] == original["index_cache"]["sha256"]
            and receipt["subset"] == subset and receipt["frame_count"] == len(rows) == len(expected),
            f"{subset} receipt membership or hashes differ")
    for row, entry in zip(rows, expected):
        require(all(row[key] == value for key, value in entry.items()), "Receipt and original split disagree")
        saved = index["members"][entry["run_file"]]
        require(all(row[key] == value for key, value in saved.items()), "Receipt and ZIP central entry disagree")
        frame_path = ROOT / row["path"]
        require(frame_path.stat().st_size == row["bytes"] and digest(frame_path) == row["sha256"],
                f"Acquired frame differs from its recorded bytes at {entry['acquisition_index']}")
        header = ROOT / row["header_path"]
        start, payload = row["archive_header_range"]
        p_start, p_end = row["archive_payload_range"]
        require(header.stat().st_size == payload - start and digest(header) == row["header_sha256"]
                and start == saved["local_header_offset"] and p_start == payload
                and p_end - p_start == saved["compressed_bytes"] and p_end < original["archive"]["size"],
                f"Local ZIP header or compressed range differs at slot {entry['acquisition_index']}")
    return rows


def check_calibration(out, empty):
    calibration = read_json(out / "calibration.json")
    require(calibration["blank_model_sha256"] == digest(out / "blank_model.npz")
            and calibration["empty_receipt_sha256"] == digest(out / "rf_empty_receipt.json"),
            "Blank model or receipt hash changed")
    with np.load(out / "blank_model.npz", allow_pickle=False) as stored:
        model = {key: stored[key] for key in stored.files}
    expect_shapes = {"anchors": (2, 4), "template": (2, 4, 6600), "floor": (2, 4),
                     "shams": (2, 2, 4, 201), "valid_links": (2, 4)}
    require(set(model) == set(expect_shapes)
            and all(model[key].shape == shape for key, shape in expect_shapes.items()), "Blank model layout changed")
    expected = [[True] * 4 for _ in range(2)]
    for tx, report in enumerate(calibration["by_tx"]):
        original = [r for r in empty if r["tx"] == tx]
        require(report["tx"] == tx and len(original) == len(report["frames"]) == 7, "Blank frame summary changed")
        assert_allclose(report["anchors_m"], model["anchors"][tx], atol=TOLERANCE, rtol=0.)
        for summary, frame in zip(report["frames"], original):
            require(all(summary[k] == frame[k] for k in ("role", "frame_index", "acquisition_index")),
                    "Blank statistics refer to incorrect frames")
            for rx, (share, shift) in enumerate(zip(summary["valid_fraction"], summary["median_shift_m"])):
                require(0. <= share <= 1. and share * 64 == round(share * 64)
                        and (shift is not None) == bool(share), "Unexpected blank symbol statistics")
                if share < .90 or shift is None or abs(shift) > .45:
                    expected[tx][rx] = False
        require(expected[tx] == report["passing_receivers"], "Blank quality gate disagrees by receiver")
    same_side = sum(expected[tx][rx] for tx in (0, 1) for rx in range(4) if tx == rx % 2)
    require(calibration["same_side_links_passed"] == same_side and calibration["passed"] == (same_side >= 3)
            and np.array_equal(model["valid_links"], expected), "Blank stage gate disagrees")
    tones = np.r_[np.arange(-3300, 0), np.arange(1, 3301)] * 30_000.
    grid_in_search = GRID[36:185]
    phase = np.exp(2j * np.pi / C * grid_in_search[:, None] * tones) / len(tones)
    for tx, rx in np.ndindex(2, 4):
        if expected[tx][rx]:
            independently = max(1e-6 * float(np.max(abs(phase @ model["template"][tx, rx])**2)), 1e-12)
            assert_allclose(independently, model["floor"][tx, rx], atol=1e-14, rtol=5e-10)
            require(np.isfinite(model["shams"][tx, :, rx]).all()
                    and (model["shams"][tx, :, rx] >= 0.).all(), "Blank holdouts lack valid spectral power")
        else:
            require(np.isnan(model["floor"][tx, rx]) and np.isnan(model["shams"][tx, :, rx]).all(),
                    "Invalid blank link entered the sham")
    return calibration["passed"], same_side, model


def raw_spectrum(row, run_frame, pilot):
    with np.load(ROOT / row["path"], allow_pickle=False) as frame:
        iq = frame["iq"]
        offsets = 47104 + 18432 * np.arange(64)
        require(iq.shape == (4, 64, 8192) and iq.dtype == np.dtype("complex64") and np.isfinite(iq).all()
                and tuple(frame["rx_stream_ids"]) == RX_IDS and tuple(frame["active_tx_stream_ids"]) == (TX_IDS[row["tx"]],)
                and frame["sample_rate_hz"].item() == SAMPLE_RATE
                and frame["frame_index"].item() == run_frame["frame_index"]
                and np.array_equal(frame["rx_start_ticks"], run_frame["rx_start_ticks"])
                and np.array_equal(frame["pilot_sample_offsets"], offsets),
                f"Blank IQ fields differ at slot {row['acquisition_index']}")
    transform = np.fft.fft(iq, axis=-1)
    occupied = transform[..., SIGNED_BINS % 8192]
    all_power = np.square(abs(transform)).sum(axis=-1)
    occupied_fraction = np.square(abs(occupied)).sum(axis=-1) / all_power
    return occupied / pilot[row["tx"]], occupied_fraction


def delay_transform(response, bins):
    data = np.zeros(response.shape[:-1] + (OVERSAMPLED_SIZE,), dtype=complex)
    data[..., SIGNED_BINS % OVERSAMPLED_SIZE] = response * HANN
    recovered = np.fft.ifft(data, axis=-1) * OVERSAMPLED_SIZE
    return np.square(abs(recovered[..., bins % OVERSAMPLED_SIZE]))


def parabola_peak(power, bins):
    power = np.atleast_2d(power)
    rows = np.arange(len(power))
    centers = 1 + np.argmax(power[:, 1:-1], axis=1)
    first, second, third = (power[rows, centers + offset] for offset in (-1, 0, 1))
    concavity = 2 * second - first - third
    local = (second > 0.) & (second >= first) & (second >= third) & (concavity > 0.)
    fraction = np.divide((third - first) / 2., concavity, where=local, out=np.zeros_like(second))
    return PATH_DT_M * (bins[centers] + np.clip(fraction, -.5, .5)), local


def finite_median(values):
    return float(np.median(values)) if len(values) else None


def investigate_raw_blank(out, empty, run, original):
    pilot_path = ROOT / original["files"]["pilot.npz"]["path"]
    with np.load(pilot_path, allow_pickle=False) as data:
        tx_power = np.fft.fftshift(np.fft.fft(data["tx_time_domain_symbol"][:, 1024:], axis=-1), axes=-1)
        template = data["tx_frequency_reference"]
        active = SIGNED_BINS + 4096
        require(tuple(data["tx_stream_ids"]) == TX_IDS and data["subcarrier_mask"].sum() == len(active)
                and np.array_equal(np.where(data["subcarrier_mask"])[0], active), "Transmit tones changed")
    fft_error = float(np.linalg.norm(tx_power - template) / np.linalg.norm(template))
    require(fft_error < 5e-6, "Transmit FFT convention or cyclic prefix differs")
    pilot = template[:, active]
    original_report = read_json(out / "calibration.json")
    audit, all_gain, broad = [], [], []
    for tx in range(2):
        report = original_report["by_tx"][tx]
        selected = [row for row in empty if row["tx"] == tx]
        bins = np.arange(-int(64 / PATH_DT_M) - 1, int(64 / PATH_DT_M) + 2)
        full_bins = np.arange(-OVERSAMPLED_SIZE // 2, OVERSAMPLED_SIZE // 2)
        accumulated = np.zeros((4, len(full_bins)))
        for row in selected:
            if row["role"] == "anchor":
                h, _ = raw_spectrum(row, run["frames"][row["acquisition_index"]], pilot)
                for rx, response in enumerate(h):
                    accumulated[rx] += np.mean(delay_transform(response, full_bins), axis=0)
        anchors, local = parabola_peak(accumulated[:, bins + OVERSAMPLED_SIZE // 2], bins)
        broad_anchors, broad_local = parabola_peak(accumulated, full_bins)
        require(broad_local.all(), "Full delay range lacks an interior blank peak")
        require(local.all(), "Raw blank audit failed to locate an interior anchor")
        assert_allclose(anchors, report["anchors_m"], atol=2e-6, rtol=0.)
        for row, scored in zip(selected, report["frames"]):
            h, activity = raw_spectrum(row, run["frames"][row["acquisition_index"]], pilot)
            for rx, (response, anchor) in enumerate(zip(h, anchors)):
                local_bins = np.arange(int(np.ceil((anchor - 1.5) / PATH_DT_M)) - 1,
                                       int(np.floor((anchor + 1.5) / PATH_DT_M)) + 2)
                locations, peaks = parabola_peak(delay_transform(response, local_bins), local_bins)
                shifts = locations - anchor
                denominator = np.square(abs(response)) @ HANN
                aligned = response * np.exp(2j * np.pi / C * locations[:, None] * TONES_HZ)
                gains = np.square(abs(aligned @ HANN)) / denominator
                interior = peaks & (abs(shifts) <= 1.50) & (denominator > 0.)
                accepted = interior & (gains >= .10)
                compare(float(accepted.mean()), scored["valid_fraction"][rx], "independent blank validity")
                shift = finite_median(shifts[accepted])
                reported_shift = scored["median_shift_m"][rx]
                require((shift is None and reported_shift is None) or (
                    shift is not None and reported_shift is not None and abs(shift - reported_shift) <= 2e-6
                ), "Independent measured blank shift differs")
                evidence = gains[interior]
                all_gain.extend(evidence.tolist())
                # This inspection describes the empty recordings only. It does not
                # replace the frozen anchor range or certify a physical direct tap.
                broad_anchor = broad_anchors[rx]
                centered = int(round(broad_anchor / PATH_DT_M))
                broad_bins = np.arange(centered - 6, centered + 7)
                broad_peaks, broad_valid = parabola_peak(delay_transform(response, broad_bins), broad_bins)
                broad_taps = (response * np.exp(2j * np.pi / C * broad_peaks[:, None] * TONES_HZ)) @ HANN
                broad_prominence = np.square(abs(broad_taps)) / denominator
                broad.append({"tx": tx, "rx": rx, "frame_index": row["frame_index"],
                              "full_search_anchor_m": float(broad_anchor),
                              "locally_trackable_symbols": int(broad_valid.sum()),
                              "median_peak_m": finite_median(broad_peaks[broad_valid]),
                              "median_gain_fraction": finite_median(broad_prominence[broad_valid])})
                audit.append({"tx": tx, "rx": rx, "frame_index": row["frame_index"],
                              "local_peak_symbols": int(interior.sum()), "usable_symbols": int(accepted.sum()),
                              "median_local_peak_gain_fraction": finite_median(evidence),
                              "max_local_peak_gain_fraction": float(max(evidence)) if len(evidence) else None,
                              "median_active_bin_energy_fraction": finite_median(activity[rx])})
    return {"checked_frames": len(empty), "tx_known_pilot_fft_relative_rms": fft_error,
            "local_reference_symbols": len(all_gain), "median_gain_fraction": finite_median(all_gain),
            "highest_gain_fraction": max(all_gain) if all_gain else None, "blank_frame_link_checks": audit,
            "posthoc_full_signed_delay": broad}


def power_at(values, path):
    left = int(np.floor(path * 40.))
    frac = path * 40. - left
    return float(values[left] * (1. - frac) + values[left + 1] * frac)


def peak_distance(values):
    if not np.isfinite(values).all():
        return None
    return (36 + int(np.argmax(values[36:185]))) / 40.


def pair_metrics(row, spectra, floor, geometry, blank=False):
    tx, rx, a, b = (row[key] for key in ("tx", "rx", "first_position", "last_position"))
    p, q = spectra[tx, :, rx] if blank else spectra[[a - 1, b - 1], tx, rx]
    x, y = peak_distance(p), peak_distance(q)
    z0, z1 = geometry[tx, rx][a], geometry[tx, rx][b]
    change = None if x is None or y is None else y - x
    swap_db = geometry_db = None
    lower_bound = floor[tx, rx]
    if change is not None and np.isfinite(lower_bound):
        same = tuple(max(lower_bound, power_at(value, path)) for value, path in ((p, z0), (q, z1)))
        opposite = tuple(max(lower_bound, power_at(value, path)) for value, path in ((p, z1), (q, z0)))
        other = geometry[tx, (rx + 2) % 4]
        other_site = tuple(max(lower_bound, power_at(value, other[site])) for value, site in ((p, a), (q, b)))
        geometry_db = 5. * sum(log10(v / alt) for v, alt in zip(same, opposite))
        swap_db = 5. * sum(log10(v / alt) for v, alt in zip(same, other_site))
    reference_delta = z1 - z0
    return {"peak_before_m": x, "peak_after_m": y, "peak_delta_m": change,
            "correct_direction": change is not None and abs(change) > .10 + 1e-10 and change * reference_delta > 0.,
            "delta_absolute_error_m": abs(change - reference_delta) if change is not None else None,
            "both_endpoint_peaks_within_half_bin": change is not None
            and abs(x - z0) <= RESOLUTION_M / 2 and abs(y - z1) <= RESOLUTION_M / 2,
            "paired_geometry_db": geometry_db, "swapped_rx_db": swap_db}


def compare(actual, expected, site):
    if isinstance(actual, dict):
        require(actual.keys() == expected.keys(), f"Audit fields changed at {site}")
        for key in actual:
            compare(actual[key], expected[key], f"{site}.{key}")
    elif isinstance(actual, list):
        require(len(actual) == len(expected), f"Audit count changed at {site}")
        for index, (left, right) in enumerate(zip(actual, expected)):
            compare(left, right, f"{site}[{index}]")
    elif isinstance(actual, (float, np.floating)):
        require(expected is not None and abs(actual - expected) <= TOLERANCE,
                f"Numeric mismatch at {site}: {actual} versus {expected}")
    else:
        require(actual == expected, f"Audit mismatch at {site}: {actual} versus {expected}")


def nonmissing_average(numbers):
    actual = [float(x) for x in numbers if x is not None]
    return mean(actual) if actual else None


def block_summary(plan, rows):
    block = [((row["first_position"] - 1) // 4, (row["last_position"] - 1) // 4) for row in plan]
    hits = np.array([row["correct_direction"] for row in rows], dtype=int)
    contrast = np.array([row["paired_geometry_db"] or 0. for row in rows])
    boot, totals = [], []
    for sample in np.random.default_rng(510090).integers(0, 4, size=(4096, 4)):
        counts = Counter(sample)
        weights = [counts[a] if a == b else counts[a] * counts[b] for a, b in block]
        total = sum(weights)
        if total > 0:
            boot.append(weights)
            totals.append(total)
    boot = np.array(boot)
    directions = np.quantile(boot @ hits / totals, [.025, .975]).tolist() if totals else None
    geometry = np.quantile(boot @ contrast / totals, [.025, .975]).tolist() if totals else None
    omitted = []
    for k in range(4):
        kept = np.array([k not in endpoints for endpoints in block])
        omitted.append({"removed_block": k + 1, "comparisons": int(sum(kept)),
                        "correct_direction": int(sum(hits[kept])),
                        "mean_geometry_db": nonmissing_average(contrast[kept])})
    return {
        "comparisons": len(rows), "correct_direction": int(sum(hits)), "direction_fraction": mean(hits.tolist()),
        "direction_ci95_by_block": directions, "delta_mae_m": nonmissing_average(r["delta_absolute_error_m"] for r in rows),
        "both_endpoint_peaks_within_half_bin": sum(r["both_endpoint_peaks_within_half_bin"] for r in rows),
        "geometry_available": sum(r["paired_geometry_db"] is not None for r in rows),
        "mean_geometry_db": mean(contrast.tolist()), "geometry_ci95_by_block_db": geometry,
        "mean_same_side_rx_swap_db": nonmissing_average(r["swapped_rx_db"] for r in rows),
        "leave_one_block_out": omitted,
    }


def verify_delay_archive(out, geometry, blank_model, target_rows):
    with np.load(out / "delay_profiles.npz", allow_pickle=False) as saved:
        table = {key: saved[key] for key in saved.files}
    require(set(table) == {"methods", "grid_m", "excess_m", "floor", "primary", "repeat", "shams"}
            and tuple(table["methods"]) == METHODS, "Delay archive field or method layout changed")
    assert_allclose(table["grid_m"], GRID, atol=1e-14, rtol=0.)
    reference = [[[geometry[tx, rx][pos] for pos in POSITIONS] for rx in range(4)] for tx in range(2)]
    assert_allclose(table["excess_m"], reference, atol=TOLERANCE, rtol=0.)
    assert_allclose(table["floor"], blank_model["floor"], atol=0., rtol=0., equal_nan=True)
    assert_allclose(table["shams"], blank_model["shams"], atol=0., rtol=0., equal_nan=True)
    clock_rows = read_json(out / "target_clock.json")
    require(len(clock_rows) == len(target_rows), "Target clock frame count changed")
    eligible = {role: np.zeros((16, 2, 4), dtype=bool) for role in ("primary", "repeat")}
    for clock, frame in zip(clock_rows, target_rows):
        keys = ("tx", "position", "role", "acquisition_index")
        require(all(clock[key] == frame[key] for key in keys), "Target clock and scheduled roles disagree")
        tx, pos, role = (frame[key] for key in ("tx", "position", "role"))
        fractions = np.array(clock["valid_fraction"])
        require(fractions.shape == (4,) and np.all((0. <= fractions) & (fractions <= 1.))
                and np.array_equal(fractions * 64, np.rint(fractions * 64)), "Invalid target symbol count")
        eligible[role][pos - 1, tx] = (fractions >= .90) & blank_model["valid_links"][tx]
    for role, mask in eligible.items():
        values = table[role]
        require(values.shape == (3, 16, 2, 4, 201) and np.all(values[:, mask] >= 0.)
                and np.isfinite(values[:, mask]).all() and np.isnan(values[:, ~mask]).all(),
                f"{role} delay profiles disagree with frozen frame/symbol eligibility")
    return table


def verify_scores(out, geometry, table):
    archive_trials = read_json(out / "trials.json")
    floor = table["floor"]
    summaries = {}
    for panel, threshold in (("one_bin", RESOLUTION_M), ("half_bin", RESOLUTION_M / 2)):
        plan = candidate_groups(geometry, threshold)[0]
        series = {method: [pair_metrics(row, spectra, floor, geometry) for row in plan]
                  for method, spectra in zip(METHODS, table["primary"])}
        series["empty_sham"] = [pair_metrics(row, table["shams"], floor, geometry, blank=True) for row in plan]
        trials = [row | {method: guides[i] for method, guides in series.items()} for i, row in enumerate(plan)]
        compare(trials, archive_trials[panel], f"trials.{panel}")
        summaries[panel] = {method: block_summary(plan, guides) for method, guides in series.items()}
        repeat = [row for row in plan if {row["first_position"], row["last_position"]} <= REPEAT_PLACEMENTS]
        summaries[panel]["independent_frame_repeat"] = {
            label: block_summary(repeat, [pair_metrics(row, table[role][0], floor, geometry) for row in repeat])
            if repeat else None for role, label in (("primary", "primary_same_subset"), ("repeat", "repeat"))
        }
    primary = summaries["one_bin"]["subtracted"]
    sham = summaries["one_bin"]["empty_sham"]["mean_geometry_db"]
    real = primary["mean_geometry_db"]
    checks = {
        "direction": primary["correct_direction"] >= 13,
        "positive_geometry": real >= 1.,
        "above_empty_sham": real - sham >= 1. and abs(sham) <= max(.75, abs(real) / 2.),
        "leave_each_block_positive": all(r["mean_geometry_db"] is None or r["mean_geometry_db"] > 0.
                                         for r in primary["leave_one_block_out"]),
    }
    cross = [(peak_distance(table["primary"][0, p - 1, tx, rx]), excess[p])
             for (tx, rx), excess in geometry.items() if tx != rx % 2 for p in POSITIONS]
    diagnostic = {"cells": len(cross), "available": sum(fitted is not None for fitted, _ in cross),
                  "absolute_peak_error_m": nonmissing_average(abs(fitted - z) for fitted, z in cross if fitted is not None)}
    output = {"confirmed": all(checks.values()), "checks": checks, "comparisons": summaries,
              "near_direct_cross_side_diagnostic": diagnostic}
    compare(output, read_json(out / "results.json"), "results")
    return output


def run_audit(out):
    frozen = verify_freeze(out)
    reference, geometry, run, index = audit_reference(out)
    plan, plan_hash = verify_plan(out, run)
    original = read_json(out / "acquisition.json")
    empty = verify_receipt(out, original, plan, plan_hash, index, "empty")
    calibrated, same_side, model = check_calibration(out, empty)
    result = {"audit_passed": True, "freeze_sha256": frozen, "plan_sha256": plan_hash,
              "reference": reference, "empty_frames_verified": len(empty),
              "blank_gate_passed": calibrated, "same_side_links_passed": same_side,
              "independent_blank_iq": investigate_raw_blank(out, empty, run, original)}
    if calibrated:
        target = verify_receipt(out, original, plan, plan_hash, index, "target")
        powers = verify_delay_archive(out, geometry, model, target)
        result["target_frames_verified"] = len(target)
        result["recomputed"] = verify_scores(out, geometry, powers)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    out = parser.parse_args().out.resolve()
    result = run_audit(out)
    artifact = out / "audit.json"
    artifact.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{artifact} {digest(artifact)}")


if __name__ == "__main__":
    main()
