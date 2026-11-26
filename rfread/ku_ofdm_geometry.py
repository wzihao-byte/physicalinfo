"""Predict the extra bistatic path length from independent planar positions."""

from itertools import combinations

import numpy as np
from scipy.constants import speed_of_light


PATH_RESOLUTION_M = speed_of_light / 198e6


def excess_distance_m(tx_xy_m, rx_xy_m, target_xy_m):
    """Return extra travel distance indexed by transmitter, receiver and target."""
    tx, rx, target = (np.asarray(value, dtype=np.float64) for value in (tx_xy_m, rx_xy_m, target_xy_m))
    for coordinates in (tx, rx, target):
        if coordinates.ndim != 2 or coordinates.shape[1] != 2 or not np.isfinite(coordinates).all():
            raise ValueError("Expected finite planar coordinate arrays with shape (n, 2)")
    direct = np.linalg.norm(tx[:, None, :] - rx[None, :, :], axis=-1)
    outgoing = np.linalg.norm(tx[:, None, :] - target[None, :, :], axis=-1)
    returning = np.linalg.norm(rx[:, None, :] - target[None, :, :], axis=-1)
    return np.maximum(outgoing[:, None, :] + returning[None, :, :] - direct[:, :, None], 0.)


def comparison_candidates(excess_m, *, minimum_gap_m=PATH_RESOLUTION_M):
    """Enumerate by optical geometry alone after both endpoints clear the direct-path band."""
    excess = np.asarray(excess_m, dtype=np.float64)
    if excess.ndim != 3 or not np.isfinite(excess).all() or minimum_gap_m <= 0:
        raise ValueError("Expected a finite link/pose tensor and positive separation threshold")
    candidates = []
    for tx, receiver in np.ndindex(excess.shape[:2]):
        separated = np.flatnonzero(excess[tx, receiver] >= PATH_RESOLUTION_M)
        for earlier, later in combinations(separated, 2):
            departure, arrival = excess[tx, receiver, [earlier, later]]
            delta = arrival - departure
            if abs(delta) >= minimum_gap_m:
                candidates.append({
                    "tx": int(tx), "rx": int(receiver), "first_position_index": int(earlier),
                    "last_position_index": int(later), "first_excess_m": float(departure),
                    "last_excess_m": float(arrival), "delta_m": float(delta),
                })
    return candidates
