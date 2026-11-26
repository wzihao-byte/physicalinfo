"""Fit depth, propagation speed, and a free time origin to bistatic moveout."""

from dataclasses import dataclass

import numpy as np


DEPTH_GRID_M = np.arange(35, 341, dtype=float) / 100.
VELOCITY_BOUNDS_M_PER_NS = (.045, .20)
DEPTH_GRID_M.setflags(write=False)


def bistatic_path_m(offsets_m, depth_m, baseline_m):
    """Return the path from transmitter to target and back to receiver."""
    offsets = np.asarray(offsets_m, dtype=float)
    depth = np.asarray(depth_m, dtype=float)
    half_baseline = np.asarray(baseline_m, dtype=float) / 2.
    return np.hypot(depth, offsets - half_baseline) + np.hypot(depth, offsets + half_baseline)


@dataclass(frozen=True)
class MoveoutFit:
    depth_m: float
    velocity_m_per_ns: float
    t0_ns: float
    rms_ns: float
    baseline_m: float
    depth_at_bound: bool
    velocity_at_bound: bool
    distinct_absolute_offsets: int
    profile_depth_m: np.ndarray
    profile_rms_ns: np.ndarray
    profile_velocity_m_per_ns: np.ndarray
    profile_margin_ns: float
    profile_bounds_m: tuple[float, float]

    @property
    def profile_width_m(self):
        low, high = self.profile_bounds_m
        return high - low

    def predict(self, offsets_m):
        """Predict travel times on the same relative coordinate and clock."""
        path = bistatic_path_m(offsets_m, self.depth_m, self.baseline_m)
        return self.t0_ns + path / self.velocity_m_per_ns


def fit_moveout(offsets_m, times_ns, baseline_m, *, profile_margin_ns=.25):
    """Profile depth over 0.35–3.40 m using equal weight per observation.

    At each depth, the free intercept absorbs a constant shift in all
    measured times. Fit inverse velocity on the centered path distances,
    projecting it onto the feasible interval to minimize constrained
    squared error exactly. Ties follow the increasing depth grid.

    The reported profile span includes all trial depths within the chosen
    RMS margin above the minimum. It is a sensitivity diagnostic.
    """
    offsets = np.asarray(offsets_m, dtype=float)
    times = np.asarray(times_ns, dtype=float)
    baseline = float(baseline_m)
    margin = float(profile_margin_ns)
    if (offsets.ndim != 1 or offsets.shape != times.shape or len(offsets) < 3
            or not np.isfinite(offsets).all() or not np.isfinite(times).all()):
        raise ValueError("Expected at least three finite paired offsets and travel times.")
    if not np.isfinite(baseline) or baseline < 0. or not np.isfinite(margin) or margin < 0.:
        raise ValueError("Expected a finite nonnegative baseline and profile margin.")
    distinct = len(np.unique(abs(offsets)))
    if distinct < 2:
        raise ValueError("At least two distinct offset magnitudes are needed to estimate speed.")

    paths = bistatic_path_m(offsets[None, :], DEPTH_GRID_M[:, None], baseline)
    relative_paths = paths - paths[:, :1]
    relative_times = times - times[0]
    centered_paths = relative_paths - relative_paths.mean(axis=1, keepdims=True)
    centered_times = relative_times - relative_times.mean()
    path_energy = np.sum(centered_paths**2, axis=1)
    if not np.isfinite(path_energy).all() or np.any(path_energy <= 0.):
        raise ValueError("Path variation is too small or too large for the depth grid.")

    velocity_min, velocity_max = VELOCITY_BOUNDS_M_PER_NS
    slowest, fastest = 1. / velocity_min, 1. / velocity_max
    fitted_slowness = np.clip(np.einsum("ij,j->i", centered_paths, centered_times) / path_energy,
                              fastest, slowest)
    residual = centered_times - fitted_slowness[:, None] * centered_paths
    rms = np.sqrt(np.mean(residual**2, axis=1))
    if not np.isfinite(rms).all():
        raise ValueError("The recorded time differences are too large to profile.")
    best = int(np.argmin(rms))
    velocity = 1. / fitted_slowness
    t0 = times[0] + relative_times.mean() - paths[best].mean() * fitted_slowness[best]
    inside = DEPTH_GRID_M[rms <= rms[best] + margin]
    rms.setflags(write=False)
    velocity.setflags(write=False)
    return MoveoutFit(
        depth_m=float(DEPTH_GRID_M[best]),
        velocity_m_per_ns=float(velocity[best]),
        t0_ns=float(t0),
        rms_ns=float(rms[best]),
        baseline_m=baseline,
        depth_at_bound=best in (0, len(DEPTH_GRID_M) - 1),
        velocity_at_bound=bool(fitted_slowness[best] in (fastest, slowest)),
        distinct_absolute_offsets=distinct,
        profile_depth_m=DEPTH_GRID_M,
        profile_rms_ns=rms,
        profile_velocity_m_per_ns=velocity,
        profile_margin_ns=margin,
        profile_bounds_m=(float(inside[0]), float(inside[-1])),
    )
