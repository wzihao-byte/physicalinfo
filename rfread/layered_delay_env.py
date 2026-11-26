"""One-probe environment for matched motion and material delay changes."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index as integer_index

import numpy as np

from .layered_delay_geometry import PS_PER_ROUND_TRIP_M, twin_delay_changes_ps


MODES = ("phase", "timing")
PANELS = ("train", "primary", "noise", "spacing", "uniform_phase", "clutter")
BASELINES_M = np.array([0., .15, .30, .60])
PROBE_COST = .04 + .04 * BASELINES_M / .60
BASELINES_M.setflags(write=False)
PROBE_COST.setflags(write=False)

FIRST_SIGMA_PS = .70
PHASE_SIGMA = .25
TIMING_SIGMA_PS = 1.50
CARRIER_PER_PS = .077
CLUTTER_AMPLITUDE = .8
HELD_BANDS_MM = np.array([[.60, .82], [1.50, 1.80], [2.05, 2.30]])


@dataclass(frozen=True)
class DelayBank:
    first: np.ndarray
    probes: np.ndarray
    labels: np.ndarray
    band: np.ndarray
    air_m: np.ndarray
    slab_m: np.ndarray
    index: np.ndarray
    delta_m: np.ndarray
    masked_first: np.ndarray
    masked_second: np.ndarray


def _uniform_bands(rng, pairs, intervals):
    selected = np.asarray(intervals)[rng.integers(0, len(intervals), pairs)]
    return rng.uniform(selected[:, 0], selected[:, 1])


def _held_interventions(rng, pairs):
    # Exact balance when divisible by six, with counts as close as possible
    # for smaller banks. Randomize the excess bands and the signs of odd bands.
    order = rng.permutation(3)
    band = rng.permutation(np.resize(order, pairs))
    sign = np.empty(pairs, dtype=float)
    for code in range(3):
        subset = band == code
        count = int(subset.sum())
        extra_sign = rng.choice((-1., 1.))
        signs = np.resize([extra_sign, -extra_sign], count)
        sign[subset] = rng.permutation(signs)
    limits = HELD_BANDS_MM[band]
    delta = rng.uniform(limits[:, 0], limits[:, 1]) * sign * 1e-3
    return band, delta


def _geometry(rng, pairs, training):
    if training:
        air = rng.uniform(.128, .155, pairs)
        slab = rng.uniform(.071, .079, pairs)
        index = rng.uniform(1.040, 1.055, pairs)
        delta = rng.uniform(.50, 2.40, pairs) * rng.choice((-1., 1.), pairs) * 1e-3
        band = np.full(pairs, -1, dtype=np.int8)
    else:
        air = _uniform_bands(rng, pairs, ((.116, .128), (.155, .175)))
        slab = _uniform_bands(rng, pairs, ((.067, .071), (.079, .084)))
        index = _uniform_bands(rng, pairs, ((1.037, 1.040), (1.055, 1.061)))
        band, delta = _held_interventions(rng, pairs)
    return air, slab, index, delta, band


def _repeat_twins(values):
    return np.repeat(values, 2, axis=0)


def _followup_noise(normal, mode, scale):
    if mode == "timing":
        return normal[:, 0] * TIMING_SIGMA_PS * scale
    return (normal[:, 0] + 1j * normal[:, 1]) * PHASE_SIGMA * scale


def _phase_observation(delay_ps, phase, panel):
    signal = np.exp(-2j * np.pi * CARRIER_PER_PS * delay_ps)
    unknown_phase = np.exp(1j * phase)[:, None]
    if panel == "uniform_phase":
        return signal * unknown_phase
    if panel == "clutter":
        background = CLUTTER_AMPLITUDE * unknown_phase
        cross = (signal + background) * (1. + background).conj()
        return cross / abs(cross)
    return signal


def draw_bank(seed, pairs, mode="phase", panel="primary"):
    """Return adjacent, randomized-order counterfactual twins for each geometry.

    Label 0 changes the air thickness. Label 1 changes the refractive index.
    Modes share the real normal delay observation. Only their follow-up
    measurements differ. Each pair shares all latent geometry and nuisance
    draws. The follow-up noise is also shared across candidate baselines.
    """
    pairs = integer_index(pairs)
    if pairs < 1:
        raise ValueError("Expected at least one matched pair.")
    if mode not in MODES or panel not in PANELS:
        raise ValueError("Unknown layered-delay observation mode or panel.")
    if mode == "timing" and panel in ("uniform_phase", "clutter"):
        raise ValueError(f"The {panel} panel requires phase observations.")

    rng = np.random.default_rng(seed)
    air, slab, index, delta, band = _geometry(rng, pairs, panel == "train")
    first_label = rng.integers(0, 2, pairs)
    labels = np.column_stack((first_label, 1 - first_label)).ravel()
    spacing_error = rng.choice((.95, 1.05), pairs)
    phase = rng.uniform(-np.pi, np.pi, pairs)
    first_noise = FIRST_SIGMA_PS * rng.standard_normal(pairs)
    followup_normal = rng.standard_normal((pairs, 2))
    masked_first = FIRST_SIGMA_PS * rng.standard_normal(pairs)
    masked_normal = rng.standard_normal((pairs, 2))

    separation = BASELINES_M[None, :]
    if panel == "spacing":
        separation = separation * spacing_error[:, None]
    motion, medium = twin_delay_changes_ps(
        air[:, None], slab[:, None], index[:, None], delta[:, None], separation,
    )
    followup = np.where(labels[:, None] == 0, _repeat_twins(motion), _repeat_twins(medium))
    if mode == "phase":
        followup = _phase_observation(followup, _repeat_twins(phase), panel)
    scale = 2. if panel == "noise" else 1.
    followup_noise = _repeat_twins(_followup_noise(followup_normal, mode, scale))
    return DelayBank(
        first=_repeat_twins(delta * PS_PER_ROUND_TRIP_M + first_noise),
        probes=followup + followup_noise[:, None],
        labels=labels,
        band=_repeat_twins(band),
        air_m=_repeat_twins(air),
        slab_m=_repeat_twins(slab),
        index=_repeat_twins(index),
        delta_m=_repeat_twins(delta),
        masked_first=_repeat_twins(masked_first),
        masked_second=_repeat_twins(_followup_noise(masked_normal, mode, scale)),
    )


def observe_probe(bank, rows, indices):
    """Return only the follow-up at the requested baseline index."""
    return bank.probes[rows, indices]


def report_reward(bank, rows, reports):
    """Return +1 for a correct diagnosis and −1 otherwise."""
    return np.where(bank.labels[rows] == reports, 1., -1.)


@dataclass(frozen=True)
class DelayObservation:
    first: float
    second: float | complex | None
    baseline_m: float


class DelayEpisode:
    """Report immediately or request one baseline before a terminal report."""

    def __init__(self, bank):
        self._bank = bank
        self._row = None
        self._probed = False
        self._done = True

    def reset(self, row):
        row = integer_index(row)
        if not 0 <= row < len(self._bank.first):
            raise IndexError("Delay episode row is outside the bank.")
        self._row = row
        self._probed = False
        self._done = False
        return DelayObservation(float(self._bank.first[row]), None, 0.)

    def step(self, action):
        """Return the next observation, reward, and termination flag."""
        if self._done:
            raise RuntimeError("Reset before starting a delay episode.")
        action = integer_index(action)
        if action in (0, 1):
            self._done = True
            return None, float(report_reward(self._bank, self._row, action)), True
        probe_index = action - 2
        if self._probed or not 0 <= probe_index < len(BASELINES_M):
            raise ValueError("Only one baseline probe is allowed before reporting.")
        self._probed = True
        observation = DelayObservation(
            float(self._bank.first[self._row]),
            observe_probe(self._bank, self._row, probe_index).item(),
            float(BASELINES_M[probe_index]),
        )
        return observation, -float(PROBE_COST[probe_index]), False
