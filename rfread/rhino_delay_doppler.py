"""Read signed delay-Doppler peaks from uniformly sampled complex channel responses."""

from typing import NamedTuple

import numpy as np
from scipy.ndimage import maximum_filter


METHODS = (
    "ordered", "slow_shuffle", "no_static_removal", "doppler_only", "delay_only",
    "reverse_time", "short_aperture",
)
DELAY_NS = (8.0, 42.0)
DOPPLER_MAGNITUDE_HZ = (80.0, 800.0)
OVERSAMPLE = 4
MAX_PEAKS = 6
NMS_FRACTION = 0.75
SHORT_ROWS = 50


class Peaks(NamedTuple):
    """Ranked peak columns with rank zero indicating an unused row."""

    delay_ns: np.ndarray
    doppler_hz: np.ndarray
    relative_score: np.ndarray
    rank: np.ndarray


def roi_with_neighbors(axis, limits):
    """Keep one grid neighbor on either side for a true local-maximum check."""
    inside = np.flatnonzero((axis >= limits[0]) & (axis <= limits[1]))
    if not len(inside):
        return slice(0, 0)
    return slice(max(0, inside[0] - 1), inside[-1] + 2)


def window_iq(iq, method, rng):
    values = np.asarray(iq, dtype=np.complex128)
    if method == "slow_shuffle":
        generator = np.random.default_rng(0 if rng is None else rng)
        values = values[generator.permutation(len(values))]
    elif method == "reverse_time":
        values = values[::-1]
    elif method == "short_aperture":
        if len(values) < SHORT_ROWS:
            raise ValueError(f"The short aperture requires at least {SHORT_ROWS} rows")
        start = (len(values) - SHORT_ROWS) // 2
        values = values[start:start + SHORT_ROWS]
    if method != "no_static_removal":
        # Center against an observed row first so a constant tone is exactly zero.
        values = values - values[:1]
        values -= values.mean(axis=0, keepdims=True)
    slow_window = np.hamming(values.shape[0])
    fast_window = np.hamming(values.shape[1])
    return values * slow_window[:, None] * fast_window[None, :]


def ranked_indices(power, allowed, coordinates, native_intervals):
    if not np.any(allowed):
        return []
    maxima = maximum_filter(power, size=3, mode="constant", cval=-np.inf)
    locations = np.argwhere(allowed & (power > 0) & (power == maxima))
    strengths = power[tuple(locations.T)]
    ranked = np.argsort(-strengths, kind="stable")
    selected = []
    prior_centers = []
    suppression = NMS_FRACTION * np.asarray(native_intervals)
    spacing_slack = 8. * np.finfo(np.float64).eps * np.maximum(1., suppression)
    for i in ranked:
        location = tuple(locations[i])
        center = np.array([axis[j] for axis, j in zip(coordinates, location)])
        if any(np.all(np.abs(previous - center) <= suppression + spacing_slack) for previous in prior_centers):
            continue
        selected.append(location)
        prior_centers.append(center)
        if len(selected) == MAX_PEAKS:
            break
    return selected


def summarize_peaks(power, valid, delay_axis, doppler_axis, delay_interval, doppler_interval):
    coordinates = tuple(axis for axis in (doppler_axis, delay_axis) if axis is not None)
    native_intervals = tuple(
        native for axis, native in ((doppler_axis, doppler_interval), (delay_axis, delay_interval))
        if axis is not None
    )
    peaks = ranked_indices(power, valid, coordinates, native_intervals)
    result = Peaks(
        np.full(MAX_PEAKS, np.nan),
        np.full(MAX_PEAKS, np.nan),
        np.full(MAX_PEAKS, np.nan),
        np.zeros(MAX_PEAKS, dtype=np.int8),
    )
    for i, index in enumerate(peaks):
        if delay_axis is not None:
            result.delay_ns[i] = delay_axis[index[-1]]
        if doppler_axis is not None:
            result.doppler_hz[i] = doppler_axis[index[0]]
        result.relative_score[i] = power[index] / power[peaks[0]]
        result.rank[i] = i + 1
    return result


def estimate(iq, dt, df, method="ordered", rng=None):
    """Return up to six blind peaks for IQ shaped (time, ascending RF frequency).

    The time spacing dt is in seconds and tone spacing df is in hertz.
    A response exp(j 2π(f_D t - f τ)) gives positive f_D and positive τ.
    One-dimensional controls pool power rather than phase along the other axis.
    Relative scores are powers normalized to the top peak of that method.
    Missing or unobserved coordinates are NaN, and padded ranks are zero.
    """
    data = np.asarray(iq)
    if data.ndim != 2 or min(data.shape) < 2 or not np.iscomplexobj(data) or not np.isfinite(data).all():
        raise ValueError("Expected finite complex IQ with at least two rows and two columns")
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(df) or df <= 0:
        raise ValueError("Time and frequency spacings must be finite and positive")
    if method not in METHODS:
        raise ValueError(f"Unknown estimate method: {method!r}")
    values = window_iq(data, method, rng)
    rows, tones = values.shape
    delay_interval = 1e9 / (tones * df)
    doppler_interval = 1.0 / (rows * dt)
    delay_size = OVERSAMPLE * tones
    doppler_size = OVERSAMPLE * rows
    delay_axis = np.arange(delay_size) * (delay_interval / OVERSAMPLE)
    doppler_axis = np.fft.fftshift(np.fft.fftfreq(doppler_size, dt))
    delay_section = roi_with_neighbors(delay_axis, DELAY_NS)
    doppler_bound = DOPPLER_MAGNITUDE_HZ[1]
    doppler_section = roi_with_neighbors(doppler_axis, (-doppler_bound, doppler_bound))
    delay_axis = delay_axis[delay_section]
    doppler_axis = doppler_axis[doppler_section]
    delay_ok = (delay_axis >= DELAY_NS[0]) & (delay_axis <= DELAY_NS[1])
    doppler_ok = (np.abs(doppler_axis) >= DOPPLER_MAGNITUDE_HZ[0]) & (np.abs(doppler_axis) <= doppler_bound)

    if method == "delay_only":
        fast_spectrum = np.fft.ifft(values, n=delay_size, axis=1)[:, delay_section]
        power = (np.abs(fast_spectrum) ** 2).sum(axis=0)
        return summarize_peaks(power, delay_ok, delay_axis, None, delay_interval, doppler_interval)

    slow_spectrum = np.fft.fftshift(np.fft.fft(values, n=doppler_size, axis=0), axes=0)[doppler_section]
    if method == "doppler_only":
        power = (np.abs(slow_spectrum) ** 2).sum(axis=1)
        return summarize_peaks(power, doppler_ok, None, doppler_axis, delay_interval, doppler_interval)

    joint_spectrum = np.fft.ifft(slow_spectrum, n=delay_size, axis=1)[:, delay_section]
    power = np.abs(joint_spectrum) ** 2
    valid = doppler_ok[:, None] & delay_ok[None, :]
    return summarize_peaks(power, valid, delay_axis, doppler_axis, delay_interval, doppler_interval)
