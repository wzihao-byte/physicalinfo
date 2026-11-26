"""Extract a six-receiver Widar3.0 Room 2 spectral replay cache from raw CSI."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import zipfile
import zlib

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RAW = Path(r"D:\datasets\Widar3.0\extracted")
RESULTS = ROOT / "results" / "physical_cycles"
COHORTS = {
    "pilot": ((("20181118", 2), ("20181118", 3), ("20181117", 4)), RESULTS / "06", "observations"),
    "confirmation": ((("20181204", 1), ("20181209", 6)), RESULTS / "07", "confirmation"),
    "challenge": ((("20181211", 7), ("20181211", 8)), RESULTS / "09", "challenge"),
    "bridge": ((("20181118", 3), ("20181208", 3), ("20181211", 3)), RESULTS / "11", "bridge"),
    "transfer9": ((("20181211", 9),), RESULTS / "12", "transfer9"),
    "room1panel": (tuple(("20181130", u) for u in range(10, 18)), RESULTS / "13", "room1panel"),
    "room1check5": ((("20181130", 5),), RESULTS / "14", "room1check5"),
    "room1clap": (tuple(("20181130", u) for u in range(10, 18)), RESULTS / "15", "room1clap"),
    "room1slide": (tuple(("20181130", u) for u in range(10, 18)), RESULTS / "16", "room1slide"),
    "room1drawo": (tuple(("20181130", u) for u in range(10, 18)), RESULTS / "17", "room1drawo"),
}
ROOM1_ZIP_USERS = {
    "20181130_user5_10_11.zip": {5, 10, 11},
    "20181130_user12_13_14.zip": {12, 13, 14},
    "20181130_user15_16_17.zip": {15, 16, 17},
}
GESTURES = (1, 2)
ORIENTATIONS = (1, 3)
REPETITIONS = (1, 2)
BRIDGE_ROOM = {"20181118": 2, "20181208": 2, "20181211": 3}
TRANSMITTER = np.array([0.0, 0.0])
RECEIVERS = np.array([[0.5, -0.5], [1.4, -0.5], [2.0, 0.0], [-0.5, 0.5], [-0.5, 1.4], [0.0, 2.0]])
POSITION_COORDS = np.array([
    [1.365, 0.455], [0.455, 0.455], [0.455, 1.365], [1.365, 1.365], [0.91, 0.91],
])
FACING_DEG = {1: -90, 2: -45, 3: 0, 4: 45, 5: 90}
N_RX = len(RECEIVERS)
FS = 1000
N_FFT = 1000
WINDOW_SAMPLES = 400
CENTERS_MS = np.array([250, 450, 650, 850, 1050])
FREQ_HZ = np.arange(-60, 61)
MIN_FREQ_HZ = 5
BROAD_MAX_HZ = 200
MIN_PACKET_COVERAGE = 0.75
MAX_GAP_S = 0.03
INTEL_RECORD_BYTES = 215
CSI_START_BYTE = 23
INTEL_HEADER = (0, INTEL_RECORD_BYTES - 2, 187)
CSI_BIT_STARTS = np.arange(30)[:, None] * 51 + 3 + 16 * np.arange(3)[None, :]
BYTE_BIT_WEIGHTS = 2 ** np.arange(8, dtype=np.uint16)
HANN = np.hanning(WINDOW_SAMPLES)


def intel_rows(data):
    """Read CSI record framing, using the fixed-width path for CSI-only captures."""
    byte_array = np.frombuffer(data, dtype=np.uint8)
    if len(data) % INTEL_RECORD_BYTES == 0:
        rows = byte_array.reshape(-1, INTEL_RECORD_BYTES)
        if np.all(rows[:, :3] == INTEL_HEADER):
            return rows
    chunks = []
    offset = 0
    while offset < len(data):
        if offset + 3 > len(data):
            raise ValueError("truncated Intel record header")
        size = int.from_bytes(data[offset:offset + 2], "big")
        stop = offset + size + 2
        if size < 1 or stop > len(data):
            raise ValueError("invalid Intel record length")
        if data[offset + 2] == 187:
            if stop - offset != INTEL_RECORD_BYTES:
                raise ValueError("unexpected Intel CSI packet length")
            chunks.append(data[offset:stop])
        offset = stop
    return np.frombuffer(b"".join(chunks), dtype=np.uint8).reshape(-1, INTEL_RECORD_BYTES)


def decode_intel(data):
    """Return uint32 hardware timestamps and complex CSI in time/antenna/carrier order."""
    rows = intel_rows(data)
    if len(rows) < 2:
        raise ValueError("fewer than two CSI packets")
    if not np.all(rows[:, 11:13] == (3, 1)) or not np.all(rows[:, 19:21] == (192, 0)):
        raise ValueError("expected one transmitter, three antennas, and 30 subcarriers")

    timestamp_us = rows[:, 3:7].astype(np.uint64) @ (256 ** np.arange(4, dtype=np.uint64))
    bits = np.unpackbits(rows[:, CSI_START_BYTE:], axis=1, bitorder="little")
    real_idx = CSI_BIT_STARTS[:, :, None] + np.arange(8)
    real = (bits[:, real_idx] @ BYTE_BIT_WEIGHTS).astype(np.uint8).view(np.int8)
    imag = (bits[:, real_idx + 8] @ BYTE_BIT_WEIGHTS).astype(np.uint8).view(np.int8)
    csi = real.astype(np.complex64) + 1j * imag

    antenna = rows[:, 18]
    perm = (antenna[:, None] >> (2 * np.arange(3))) & 3
    if not np.all(np.sort(perm, axis=1) == np.arange(3)):
        raise ValueError("invalid Intel antenna permutation")
    ordered = np.empty_like(csi)
    ordered[np.arange(len(rows))[:, None, None], np.arange(30)[None, :, None], perm[:, None, :]] = csi
    return timestamp_us.astype(np.uint32), ordered.transpose(0, 2, 1)


def elapsed_time(clock_us):
    modulus = 2 ** 32
    diffs = (np.diff(clock_us.astype(np.int64)) + modulus // 2) % modulus - modulus // 2
    if np.any(diffs < 0):
        raise ValueError("hardware time reverses")
    keep = np.r_[True, diffs > 0]
    return np.r_[0, np.cumsum(diffs)][keep] * 1e-6, keep


def interpolate_window(time_s, values, target_s):
    right = np.searchsorted(time_s, target_s, side="right").clip(1, len(time_s) - 1)
    left = right - 1
    weight = (target_s - time_s[left]) / (time_s[right] - time_s[left])
    return values[left] + weight[:, None, None] * (values[right] - values[left])


def motion_spectrum(window):
    """Stabilize phase with a reference antenna and summarize a complex power spectrum."""
    amp = np.abs(window)
    stability = np.median(amp.mean(axis=0) / np.maximum(amp.std(axis=0), 0.1), axis=1)
    reference = int(stability.argmax())
    other = np.flatnonzero(np.arange(3) != reference)
    amp_sense = amp[:, other]
    amp_ref = amp[:, reference]
    floor = np.quantile(amp_sense, 0.1, axis=0)
    boost = np.median(amp_ref, axis=0)
    compensation = window[:, other] * window[:, reference, None, :].conj()
    phase = compensation / np.maximum(np.abs(compensation), 1e-9)
    dynamic = ((amp_sense - floor).clip(min=0) * (amp_ref + boost)[:, None]) * phase
    center = np.average(dynamic, axis=0, weights=HANN)
    spectrum = np.abs(np.fft.fft((dynamic - center) * HANN[:, None, None], n=N_FFT, axis=0)) ** 2
    spectrum = spectrum.sum(axis=(1, 2))

    band = spectrum[FREQ_HZ % N_FFT].copy()
    band[np.abs(FREQ_HZ) < MIN_FREQ_HZ] = 0
    band_power = band.sum()
    moving_hz = np.arange(MIN_FREQ_HZ, BROAD_MAX_HZ + 1)
    broad_power = (spectrum[moving_hz] + spectrum[-moving_hz]).sum()
    if not np.isfinite(band_power) or band_power <= 0 or broad_power <= 0:
        return None
    power = band / band_power
    return power, float(power @ FREQ_HZ), float(power @ np.abs(FREQ_HZ)), float(band_power / broad_power), reference + 1


def link_observations(path, archive_member=None):
    data = path.read_bytes()
    if archive_member is not None:
        if len(data) != archive_member["uncompressed_bytes"]:
            raise ValueError("extracted file length does not match official archive member")
        if f"{zlib.crc32(data):08x}" != archive_member["crc32"]:
            raise ValueError("extracted file CRC32 does not match official archive member")
    clock_us, csi = decode_intel(data)
    time_s, keep = elapsed_time(clock_us)
    csi = csi[keep]
    if len(time_s) < 2:
        raise ValueError("fewer than two unique hardware timestamps")

    n_windows = len(CENTERS_MS)
    power = np.zeros((n_windows, len(FREQ_HZ)), np.float32)
    signed = np.full(n_windows, np.nan, np.float32)
    unsigned = signed.copy()
    quality = signed.copy()
    max_gap_ms = signed.copy()
    coverage = np.zeros(n_windows, np.float32)
    valid = np.zeros(n_windows, bool)
    reference_antenna = np.zeros(n_windows, np.int8)
    for i, center_ms in enumerate(CENTERS_MS):
        start_ms = center_ms - WINDOW_SAMPLES // 2
        target_s = (start_ms + np.arange(WINDOW_SAMPLES)) / FS
        start, stop = target_s[0], target_s[-1]
        left, right = np.searchsorted(time_s, [start, stop])
        count = int(right - left + (right < len(time_s) and time_s[right] == stop))
        coverage[i] = min(count / WINDOW_SAMPLES, 1)
        if start < time_s[0] or stop > time_s[-1] or coverage[i] < MIN_PACKET_COVERAGE:
            continue
        first = max(left - 1, 0)
        last = min(right + 1, len(time_s))
        gap = np.diff(time_s[first:last]).max()
        max_gap_ms[i] = gap * 1000
        if gap > MAX_GAP_S:
            continue
        result = motion_spectrum(interpolate_window(time_s, csi, target_s))
        if result is not None:
            power[i], signed[i], unsigned[i], quality[i], reference_antenna[i] = result
            valid[i] = True

    arrays = {
        "power": power,
        "signed_hz": signed,
        "unsigned_hz": unsigned,
        "quality": quality,
        "valid": valid,
        "packet_coverage": coverage,
        "max_gap_ms": max_gap_ms,
        "reference_antenna": reference_antenna,
        "packet_count": len(csi),
        "elapsed_s": time_s[-1],
        "median_packet_dt_ms": np.median(np.diff(time_s)) * 1000,
    }
    audit = {
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "duplicate_timestamps": int((~keep).sum()),
    }
    if archive_member is not None:
        audit["verified_archive_member"] = archive_member
    return arrays, audit


def event_specs(rx_root, people, repetitions=REPETITIONS, *, gestures=GESTURES, flat_layout=False):
    for (session, subject), gesture, position, orientation, repetition in itertools.product(
        people, gestures, range(1, len(POSITION_COORDS) + 1), ORIENTATIONS, repetitions,
    ):
        stem = f"user{subject}-{gesture}-{position}-{orientation}-{repetition}"
        folder = (rx_root if flat_layout else rx_root / session) / f"user{subject}"
        metadata = {
            "event_id": f"{session}/{stem}",
            "session": session,
            "subject": subject,
            "gesture": gesture,
            "position": position,
            "position_xy_m": POSITION_COORDS[position - 1],
            "orientation": orientation,
            "orientation_deg": FACING_DEG[orientation],
            "repetition": repetition,
        }
        yield metadata, [folder / f"{stem}-r{r}.dat" for r in range(1, N_RX + 1)]


def room1_members(archive_root, rx_root, specs):
    """Resolve flat extracted files to their exact official 20181130 ZIP members."""
    verified_names = {}
    sources = []
    for zip_name, users in ROOM1_ZIP_USERS.items():
        wanted = {
            path.relative_to(rx_root).as_posix()
            for event, paths in specs if event["subject"] in users
            for path in paths
        }
        if not wanted:
            continue
        path = archive_root / zip_name
        with zipfile.ZipFile(path) as archive:
            indexed = {}
            for member in archive.infolist():
                if member.filename not in wanted:
                    continue
                if member.filename in indexed:
                    raise ValueError(f"Duplicate official ZIP member {member.filename} in {path}")
                indexed[member.filename] = {
                    "zip_name": zip_name,
                    "member": member.filename,
                    "crc32": f"{member.CRC:08x}",
                    "uncompressed_bytes": member.file_size,
                }
            if set(indexed) != wanted:
                raise ValueError(f"Official ZIP archive missing requested members: {path}")
        verified_names.update(indexed)
        sources.append({"zip_name": zip_name, "zip_bytes": path.stat().st_size,
                        "selected_members_in_central_directory": len(indexed)})
    return verified_names, sources


def quantiles(values):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return np.quantile(finite, [0, 0.1, 0.5, 0.9, 1]).tolist() if len(finite) else None


def make_cache(rx_root, output, cohort, archive_root=None):
    people, _, name = COHORTS[cohort]
    events = []
    rejected = []
    sources = []
    repetitions = (1, 2, 3, 4, 5) if cohort in ("bridge", "transfer9") else REPETITIONS
    flat = cohort in ("room1panel", "room1check5", "room1clap", "room1slide", "room1drawo")
    gestures = {"room1clap": (3,), "room1slide": (4,), "room1drawo": (5,)}.get(cohort, GESTURES)
    specs = list(event_specs(rx_root, people, repetitions, gestures=gestures, flat_layout=flat))
    expected_members, sources_archives = room1_members(
        archive_root or rx_root.parent / "CSI", rx_root, specs
    ) if flat else ({}, [])
    for index, (meta, paths) in enumerate(specs, 1):
        missing = [p.name for p in paths if not p.is_file() or p.stat().st_size == 0]
        if missing:
            rejected.append({"event_id": meta["event_id"], "missing_receivers": missing})
            continue

        rx_arrays, rx_audits = [], []
        for path in paths:
            local_name = path.relative_to(rx_root).as_posix()
            try:
                link, audit = link_observations(path, expected_members[local_name] if flat else None)
            except ValueError as exc:
                rejected.append({"event_id": meta["event_id"], "read_error": path.name, "reason": str(exc)})
                break
            rx_arrays.append(link)
            audit["file"] = local_name
            rx_audits.append(audit)
        if len(rx_arrays) == N_RX:
            arrays = {key: np.stack([r[key] for r in rx_arrays]) for key in rx_arrays[0]}
            events.append(meta | arrays)
            sources.append({"event_id": meta["event_id"], "receivers": rx_audits})
        if index % 20 == 0:
            print(f"{index}/{len(specs)} event candidates processed", flush=True)
    if not events:
        raise ValueError("No complete six-receiver events could be decoded")

    cache = {key: np.stack([event[key] for event in events]) for key in events[0]}
    cache.update({
        "centers_s": CENTERS_MS / 1000,
        "freq_hz": FREQ_HZ,
        "transmitter_xy_m": TRANSMITTER,
        "receiver_xy_m": RECEIVERS,
        "receiver_id": np.arange(1, N_RX + 1),
    })
    valid = cache["valid"]
    elapsed_range = np.ptp(cache["elapsed_s"], axis=1)
    audit = {
        "cohort": cohort,
        "source_root": str(rx_root),
        "candidate_events": len(specs),
        "events": len(events),
        "rejected_events": rejected,
        "subject_event_counts": {
            str(subject): int((cache["subject"] == subject).sum()) for _, subject in people
        },
        "event_receivers": sources,
        "packet_bytes_total": sum(rx["bytes"] for event in sources for rx in event["receivers"]),
        "valid_rx_windows": int(valid.sum()),
        "total_rx_windows": valid.size,
        "valid_rx_windows_by_receiver": valid.sum(axis=(0, 2)).tolist(),
        "valid_rx_windows_by_center": valid.sum(axis=(0, 1)).tolist(),
        "all_receivers_valid_windows": int(valid.all(axis=1).sum()),
        "all_windows_and_receivers_valid_events": int(valid.all(axis=(1, 2)).sum()),
        "quantiles": [0, 0.1, 0.5, 0.9, 1],
        "packet_coverage": quantiles(cache["packet_coverage"]),
        "median_packet_interval_ms": quantiles(cache["median_packet_dt_ms"]),
        "capture_duration_s": quantiles(cache["elapsed_s"]),
        "within_event_capture_duration_range_ms": quantiles(1000 * elapsed_range),
        "window_max_packet_gap_ms": quantiles(cache["max_gap_ms"]),
        "band_quality": quantiles(cache["quality"]),
        "window_centers_s": cache["centers_s"].tolist(),
        "duration_s": WINDOW_SAMPLES / FS,
        "minimum_doppler_hz": MIN_FREQ_HZ,
        "maximum_doppler_hz": max(FREQ_HZ).item(),
        "alignment": "shared relative window centers, each receiver uses its own first packet",
        "signed_convention": "decoded I+jQ, reference-conjugate product, positive FFT frequency",
        "geometry_source": "official Widar3.0 README.pdf, p. 6 deployment drawing and torso location table",
        "limitations": [
            "No external trajectory or absolute cross-device clock calibration.",
            "The signed spectral centroid is a measurement of the compensated mixture.",
        ],
    }
    if cohort in ("challenge", "transfer9"):
        cache["room"] = np.full(len(events), 3, dtype=np.int8)
        cache["geometry_nominal_only"] = np.array(True)
        audit["room"] = 3
        audit["geometry_source"] += " (nominal deployment, not reverified for Room 3)"
        audit["limitations"].append("Room 3's physical receiver coordinates were not independently verified.")
    elif cohort == "bridge":
        cache["room"] = np.array([BRIDGE_ROOM[date] for date in cache["session"]], dtype=np.int8)
        cache["geometry_nominal_only"] = np.array(True)
        audit["sessions"] = {
            date: {"room": room, "events": int((cache["session"] == date).sum())}
            for date, room in BRIDGE_ROOM.items()
        }
        audit["geometry_source"] += " (common nominal deployment, not reverified in any session)"
        audit["limitations"].append("Physical receiver coordinates are not independently verified by session.")
    elif flat:
        cache["room"] = np.full(len(events), 1, dtype=np.int8)
        cache["geometry_nominal_only"] = np.array(True)
        audit["room"] = 1
        audit["geometry_source"] += " (nominal deployment, not reverified for Room 1)"
        audit["limitations"].append("Room 1's physical receiver coordinates were not independently verified.")
        audit["source_archives"] = sources_archives
        audit["archive_members_length_and_crc32_verified"] = sum(len(event["receivers"]) for event in sources)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / f"{name}.npz", **cache)
    (output / f"{name}_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"{len(events)} events, {valid.sum()}/{valid.size} valid receiver windows, saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--archives", type=Path, help="Official ZIP directory for Room 1 cohorts")
    parser.add_argument("--cohort", choices=COHORTS, default="pilot")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output if args.output is not None else COHORTS[args.cohort][1]
    make_cache(args.raw, output, args.cohort, args.archives)


if __name__ == "__main__":
    main()
