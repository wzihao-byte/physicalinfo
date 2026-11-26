"""Measure peaks and envelope shifts on calibrated VNA time coordinates."""

from typing import NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


BACK_WINDOW_PS = (-150.0, 150.0)
FRONT_LATE_WINDOW_PS = (350.0, 650.0)
PEAK_MARGIN_PS = 5.0
GRID_STEP_PS = 0.1
LAG_LIMIT_PS = 60.0


class Peak(NamedTuple):
    time_ps: float
    power: float


class Shift(NamedTuple):
    shift_ps: float
    correlation: float


def trace(t_ps, z):
    times = np.asarray(t_ps, dtype=np.float64)
    values = np.asarray(z, dtype=np.complex128)
    if times.ndim != 1 or values.shape != times.shape or len(times) < 3:
        raise ValueError("Expected matching one-dimensional time and S11 arrays with at least three samples")
    if not np.isfinite(times).all() or not np.isfinite(values).all() or not (np.diff(times) > 0).all():
        raise ValueError("S11 values must be finite and picosecond coordinates must be strictly increasing")
    return times, values


def crop_window(t_ps, z, limits_ps):
    """Keep native samples within the inclusive physical window without resampling."""
    times, values = trace(t_ps, z)
    lo, hi = limits_ps
    if not np.isfinite([lo, hi]).all() or hi <= lo:
        raise ValueError("The crop needs two increasing finite physical boundaries")
    first = np.searchsorted(times, lo, side="left")
    last = np.searchsorted(times, hi, side="right")
    if last - first < 3:
        raise ValueError("The requested physical window contains fewer than three samples")
    return times[first:last], values[first:last]


def peak(t_ps, z):
    """Fit the global power maximum and its two neighbors on their native times.

    An unusable peak has NaN time and retains the highest sampled power.
    """
    times, values = trace(t_ps, z)
    power = np.abs(values) ** 2
    index = int(np.argmax(power))
    sampled = float(power[index])
    if index == 0 or index == len(power) - 1:
        return Peak(np.nan, sampled)

    center = times[index]
    left = times[index - 1] - center
    right = times[index + 1] - center
    left_slope = (power[index - 1] - sampled) / left
    right_slope = (power[index + 1] - sampled) / right
    quadratic = (right_slope - left_slope) / (right - left)
    linear = left_slope - quadratic * left
    if not quadratic < 0:
        return Peak(np.nan, sampled)
    offset = -linear / (2.0 * quadratic)
    time = center + offset
    if not left <= offset <= right or min(time - times[0], times[-1] - time) <= PEAK_MARGIN_PS:
        return Peak(np.nan, sampled)
    fitted_power = sampled + offset * (linear + quadratic * offset)
    return Peak(float(time), float(fitted_power))


def correlation_shift(t_bare_ps, z_bare, t_sample_ps, z_sample, bare_peak_ps=None, half_width_ps=50.0):
    """Match the envelope to bare S11 on the same physical support at all lags.

    Positive lags mean the sample arrives later. Boundary maxima have NaN lag.
    """
    bare_t, bare = trace(t_bare_ps, z_bare)
    sample_t, sample = trace(t_sample_ps, z_sample)
    if bare_peak_ps is None:
        bare_peak_ps = peak(bare_t, bare).time_ps
    if not np.isfinite(half_width_ps) or half_width_ps <= 0:
        raise ValueError("The envelope half width must be finite and positive")
    if not np.isfinite(bare_peak_ps):
        return Shift(np.nan, np.nan)

    # Every shifted sample must remain within its native time coordinates.
    low = max(bare_t[0], sample_t[0] + LAG_LIMIT_PS, bare_peak_ps - half_width_ps)
    high = min(bare_t[-1], sample_t[-1] - LAG_LIMIT_PS, bare_peak_ps + half_width_ps)
    first = int(np.ceil(low / GRID_STEP_PS))
    last = int(np.floor(high / GRID_STEP_PS))
    if last - first < 2:
        return Shift(np.nan, np.nan)

    lag_steps = round(LAG_LIMIT_PS / GRID_STEP_PS)
    bare_grid = GRID_STEP_PS * np.arange(first, last + 1)
    sample_grid = GRID_STEP_PS * np.arange(first - lag_steps, last + lag_steps + 1)
    reference = np.interp(bare_grid, bare_t, np.abs(bare))
    sample_line = np.interp(sample_grid, sample_t, np.abs(sample))

    reference -= reference[0]
    reference -= reference.mean()
    norm = np.linalg.norm(reference)
    if not norm > 0:
        return Shift(np.nan, np.nan)
    reference /= norm

    windows = sliding_window_view(sample_line, len(reference))
    centered = windows - windows[:, :1]
    centered -= centered.mean(axis=1, keepdims=True)
    norms = np.sqrt(np.einsum("ij,ij->i", centered, centered))
    numerator = np.einsum("ij,j->i", centered, reference)
    scores = np.divide(numerator, norms, out=np.full(len(windows), -np.inf), where=norms > 0)
    index = int(np.argmax(scores))
    if not np.isfinite(scores[index]):
        return Shift(np.nan, np.nan)
    coefficient = float(np.clip(scores[index], -1.0, 1.0))
    lag = (index - lag_steps) * GRID_STEP_PS
    if index == 0 or index == len(scores) - 1:
        return Shift(np.nan, coefficient)
    return Shift(lag, coefficient)
