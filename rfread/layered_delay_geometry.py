"""Specular travel times for a ray reflected behind a planar dielectric layer."""

import numpy as np
from scipy.constants import speed_of_light


PS_PER_ROUND_TRIP_M = 2e12 / speed_of_light


def optical_half_path(air_m, slab_m, index, separation_m):
    """Return one-way optical length of a symmetric bistatic plate reflection.

    air_m and slab_m are the separate normal thicknesses; separation_m is
    the full transmitter-to-receiver distance along the parallel interface.
    The index is constant within the slab and air has unit index.
    """
    air, slab, index, separation = np.broadcast_arrays(
        *[np.asarray(arg, dtype=np.float64) for arg in (air_m, slab_m, index, separation_m)],
    )
    if not all(np.isfinite(arg).all() for arg in (air, slab, index, separation)):
        raise ValueError("Expected finite layered ray parameters")
    if (air <= 0).any() or (slab <= 0).any() or (index < 1).any() or (separation < 0).any():
        raise ValueError("Layer thicknesses must be positive, index at least one and separation nonnegative")

    half_baseline = separation / 2
    lower = np.zeros_like(half_baseline)
    upper = np.full_like(half_baseline, np.nextafter(1., 0.))
    # Snell's conserved transverse component increases monotonically with offset.
    for _ in range(56):
        q = (lower + upper) / 2
        horizontal = q * (air / np.sqrt(1. - q ** 2) + slab / np.sqrt(index ** 2 - q ** 2))
        below = horizontal < half_baseline
        lower = np.where(below, q, lower)
        upper = np.where(below, upper, q)
    q = (lower + upper) / 2
    length = air / np.sqrt(1. - q ** 2) + slab * index ** 2 / np.sqrt(index ** 2 - q ** 2)
    return np.where(separation == 0., air + slab * index, length)


def twin_delay_changes_ps(air_m, slab_m, index, delta_m, separation_m):
    """Return timing changes for matched mechanical and index interventions."""
    reference = optical_half_path(air_m, slab_m, index, separation_m)
    delta = np.asarray(delta_m, dtype=np.float64)
    moved = optical_half_path(np.asarray(air_m) + delta, slab_m, index, separation_m)
    loaded = optical_half_path(air_m, slab_m, np.asarray(index) + delta / np.asarray(slab_m), separation_m)
    normal = np.asarray(separation_m) == 0.
    mechanical = np.where(normal, delta, moved - reference) * PS_PER_ROUND_TRIP_M
    dielectric = np.where(normal, delta, loaded - reference) * PS_PER_ROUND_TRIP_M
    return mechanical, dielectric
