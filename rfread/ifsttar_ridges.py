"""Detect and track blind arrival-time ridges in a MALÅ B-scan."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter, maximum_filter1d
from scipy.signal import hilbert


REQUESTED_OFFSETS_M = tuple(round(i / 10., 1) for i in range(-19, 20) if i)
APEX_NS = (6., 68.)
MAX_ARRIVAL_NS = 86.
NEAR_RADII_M = (.20, .40, .60)
SEED_DEPTHS_M = (.36, .58, .88, 1.25, 1.80, 2.65, 4.00)
SEED_SPEEDS_M_PER_NS = (.070, .090, .118, .155, .210)
NEAR_GATE_NS = .45
MIN_APEX_ENVELOPE = 1.8
MIN_NEAR_ENVELOPE = 1.50
MIN_TRACK_ENVELOPE = 1.65
MAX_ANCHORS = 180
MAX_EVENTS = 12
CENTER_EXCLUSION_M = .48
CENTER_EXCLUSION_NS = 1.75
MAX_MISSED_STEPS = 3
MAX_SLOPE_NS_PER_M = 2. / SEED_SPEEDS_M_PER_NS[0]


@dataclass(frozen=True)
class RidgeEvent:
    apex_m: float
    apex_ns: float
    detection_score: float
    requested_offsets_m: np.ndarray
    offsets_m: np.ndarray
    arrival_ns: np.ndarray
    strength: np.ndarray

    @property
    def support(self):
        """True only where a native trace had a supported local time peak."""
        return np.isfinite(self.arrival_ns)


def _uniform_step(axis):
    step = np.diff(axis)
    typical = float(np.median(step))
    if typical <= 0. or not np.allclose(step, typical, rtol=.02, atol=1e-10):
        raise ValueError("B-scan axes must be increasing and approximately uniform")
    return typical


def _relative_arrival_ns(radius_m, depth_m, speed_m_per_ns, baseline_m):
    half = baseline_m / 2.
    relative = (
        np.hypot(depth_m, radius_m - half) + np.hypot(depth_m, radius_m + half)
        - 2. * np.hypot(depth_m, half)
    )
    return relative / speed_m_per_ns


def _normalized_envelope(amplitude, step_m, step_ns):
    centered = amplitude - np.median(amplitude, axis=0, keepdims=True)
    envelope = np.abs(hilbert(centered, axis=1))
    envelope = gaussian_filter(envelope, sigma=(.028 / step_m, .12 / step_ns), mode="nearest")
    gain = gaussian_filter1d(np.median(envelope, axis=0), sigma=.85 / step_ns, mode="nearest")
    floor = max(.20 * float(np.median(gain)), 1e-12)
    return envelope / np.maximum(gain, floor)


def _shifted(matrix, trace_delta, time_delta):
    """At each returned coordinate, read a shifted input; outside stays zero."""
    rows, columns = matrix.shape
    dx0, dx1 = max(0, -trace_delta), min(rows, rows - trace_delta)
    dt0, dt1 = max(0, -time_delta), min(columns, columns - time_delta)
    result = np.zeros_like(matrix)
    if dx1 > dx0 and dt1 > dt0:
        result[dx0:dx1, dt0:dt1] = matrix[
            dx0 + trace_delta:dx1 + trace_delta, dt0 + time_delta:dt1 + time_delta
        ]
    return result


def _native_peak_mask(envelope):
    peaks = np.zeros(envelope.shape, dtype=bool)
    peaks[:, 1:-1] = (envelope[:, 1:-1] >= envelope[:, :-2]) & (envelope[:, 1:-1] > envelope[:, 2:])
    return peaks


def _scan_near(envelope, time_ns, step_m, step_ns, baseline_m):
    steps = np.rint(np.asarray(NEAR_RADII_M) / step_m).astype(int)
    gate = max(1, int(round(NEAR_GATE_NS / step_ns)))
    window_envelope = maximum_filter1d(envelope, size=2 * gate + 1, axis=1, mode="constant")
    local_scores = np.zeros_like(envelope)
    templates = np.zeros(envelope.shape, dtype=np.uint8)
    grid = [(depth, speed) for depth in SEED_DEPTHS_M for speed in SEED_SPEEDS_M_PER_NS]
    tested_shifts = set()
    for template_id, (depth, speed) in enumerate(grid):
        changes = _relative_arrival_ns(steps * step_m, depth, speed, baseline_m)
        delays = tuple(np.rint(changes / step_ns).astype(int))
        if delays in tested_shifts:
            continue
        tested_shifts.add(delays)
        sides = []
        for sign in (-1, 1):
            near = np.stack([
                _shifted(window_envelope, sign * distance, delay)
                for distance, delay in zip(steps, delays)
            ])
            average = near.mean(axis=0)
            sides.append(np.where((near >= MIN_NEAR_ENVELOPE).sum(axis=0) >= 2, average, 0.))
        score = np.sqrt(np.log1p(envelope) * np.log1p(np.minimum(*sides)))
        better = score > local_scores
        local_scores[better] = score[better]
        templates[better] = template_id

    local_scores[:, (time_ns < APEX_NS[0]) | (time_ns > APEX_NS[1])] = 0.
    local_scores[(envelope < MIN_APEX_ENVELOPE) | ~_native_peak_mask(envelope)] = 0.
    neighborhood = (
        2 * max(1, round(.10 / step_m)) + 1,
        2 * max(1, round(.55 / step_ns)) + 1,
    )
    maxima = (local_scores > 0.) & (
        local_scores == maximum_filter(local_scores, size=neighborhood, mode="constant")
    )
    rows, columns = np.nonzero(maxima)
    order = np.lexsort((columns, rows, -local_scores[rows, columns]))[:MAX_ANCHORS]
    return [
        (int(rows[i]), int(columns[i]), float(local_scores[rows[i], columns[i]]),
         grid[templates[rows[i], columns[i]]])
        for i in order
    ]


def _subsample_ns(time_ns, trace, peak):
    before, center, after = trace[peak - 1:peak + 2]
    curvature = before - 2. * center + after
    if curvature >= 0.:
        return float(time_ns[peak])
    fraction = np.clip(.5 * (before - after) / curvature, -.5, .5)
    return float(time_ns[peak] + fraction * (time_ns[peak + 1] - time_ns[peak]))


def _nearest_rows(x_m, desired):
    right = np.clip(np.searchsorted(x_m, desired), 1, len(x_m) - 1)
    left = right - 1
    return np.where(abs(desired - x_m[left]) <= abs(desired - x_m[right]), left, right)


def _local_slope(history):
    radius, arrival = np.asarray(history[-4:]).T
    centered = radius - radius.mean()
    slope = np.dot(centered, arrival - arrival.mean()) / np.dot(centered, centered)
    return float(np.clip(slope, 0., MAX_SLOPE_NS_PER_M))


def _track_wing(offset_indices, actual, trace_rows, time_ns, envelope, peaks_by_trace,
                apex_ns, depth, speed, baseline_m):
    """Follow adjacent native maxima without fitting a wide travel-time model."""
    arrivals, strengths = np.full(len(offset_indices), np.nan), np.full(len(offset_indices), np.nan)
    history = [(0., apex_ns)]
    misses = 0
    for j, position in enumerate(offset_indices):
        distance = abs(actual[position])
        if not np.isfinite(distance) or misses > MAX_MISSED_STEPS:
            break
        previous_distance, previous_time = history[-1]
        step = distance - previous_distance
        if step <= 0.:
            continue

        if distance <= .61 or len(history) < 2:
            coarse_increase = _relative_arrival_ns(distance, depth, speed, baseline_m)
            coarse_increase -= _relative_arrival_ns(previous_distance, depth, speed, baseline_m)
            increase = coarse_increase if len(history) < 2 else .5 * (
                coarse_increase + _local_slope(history) * step
            )
        else:
            increase = _local_slope(history) * step
        predicted = previous_time + increase
        gate = 1.05 + .32 * misses
        row = trace_rows[position]
        columns = peaks_by_trace[row]
        times = time_ns[columns]
        in_gate = (
            (abs(times - predicted) <= gate)
            & (times >= previous_time - .50)
            & (times <= previous_time + MAX_SLOPE_NS_PER_M * step + .60)
            & (times >= apex_ns - .50)
            & (times <= MAX_ARRIVAL_NS)
        )
        columns = columns[in_gate]
        if not len(columns):
            misses += 1
            continue
        quality = np.log(envelope[row, columns]) - .60 * ((time_ns[columns] - predicted) / gate) ** 2
        best = columns[np.argmax(quality)]
        arrival = _subsample_ns(time_ns, envelope[row], best)
        history.append((distance, arrival))
        arrivals[j], strengths[j] = arrival, envelope[row, best]
        misses = 0
    return arrivals, strengths


def extract_events(x_m, time_ns, amplitude, baseline_m):
    """Return up to 12 RF-ranked events and one native time pick per requested radius.

    Input amplitude is indexed by trace first and time second. Apex selection uses only
    the envelope within 0.60 m. Requested and actual signed offsets have the same order
    and report coordinates relative to the apex in meters. A missing arrival remains NaN.
    """
    x, time, raw = (np.asarray(value, dtype=np.float64) for value in (x_m, time_ns, amplitude))
    if (
        x.ndim != 1 or time.ndim != 1 or len(x) < 3 or len(time) < 3
        or raw.shape != (len(x), len(time))
        or not all(np.isfinite(value).all() for value in (x, time, raw))
        or not np.isfinite(baseline_m) or baseline_m < 0.
    ):
        raise ValueError("Expected finite coordinates, a trace × time B-scan and a nonnegative baseline")
    step_m, step_ns = _uniform_step(x), _uniform_step(time)
    if step_m > .10:
        raise ValueError("B-scan trace spacing is coarser than the fixed tracking grid")

    envelope = _normalized_envelope(raw, step_m, step_ns)
    candidates = _scan_near(envelope, time, step_m, step_ns, baseline_m)
    native_peaks = _native_peak_mask(envelope) & (envelope >= MIN_TRACK_ENVELOPE)
    peaks_by_trace = [np.flatnonzero(mask) for mask in native_peaks]
    requested = np.asarray(REQUESTED_OFFSETS_M)
    left = np.flatnonzero(requested < 0.)[::-1]
    right = np.flatnonzero(requested > 0.)

    events = []
    for row, column, score, (depth, speed) in candidates:
        apex_m = float(x[row])
        apex_ns = _subsample_ns(time, envelope[row], column)
        if any(
            abs(apex_m - event.apex_m) < CENTER_EXCLUSION_M
            and abs(apex_ns - event.apex_ns) < CENTER_EXCLUSION_NS for event in events
        ):
            continue

        desired = apex_m + requested
        trace_rows = _nearest_rows(x, desired)
        actual = np.where((desired < x[0]) | (desired > x[-1]), np.nan, x[trace_rows] - apex_m)
        arrivals, strength = np.full(len(requested), np.nan), np.full(len(requested), np.nan)
        for side in (left, right):
            arrivals[side], strength[side] = _track_wing(
                side, actual, trace_rows, time, envelope, peaks_by_trace, apex_ns, depth, speed, baseline_m
            )
        events.append(RidgeEvent(apex_m, apex_ns, score, requested.copy(), actual, arrivals, strength))
        if len(events) == MAX_EVENTS:
            break
    return events

