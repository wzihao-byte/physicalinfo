"""Paired simulation of one-turn spatial alias disambiguation."""

from dataclasses import dataclass
from operator import index

import numpy as np


ACTION_YAW_DEG = np.array([-20., -10., 0., 10., 20.])
PROBE_COST = .06 + .04 * np.abs(ACTION_YAW_DEG) / 20.
ACTION_YAW_DEG.setflags(write=False)
PROBE_COST.setflags(write=False)

CLUTTER_AMPLITUDES = {"clutter_025": .25, "clutter_070": .70, "clutter_130": 1.30}
PANELS = ("train", "primary", "noise", *CLUTTER_AMPLITUDES)


@dataclass(frozen=True)
class YawBank:
    first: np.ndarray
    probes: np.ndarray
    labels: np.ndarray
    family: np.ndarray
    base_u: np.ndarray
    masked_first: np.ndarray
    masked_second: np.ndarray


def _steering(u, spacing):
    return np.exp(2j * np.pi * spacing * u)


def _complex_noise(rng, count, sigma):
    samples = rng.standard_normal((count, 2))
    return sigma * (samples[:, 0] + 1j * samples[:, 1])


def _normalized_correlation(reference, other):
    cross = other * reference.conj()
    magnitude = np.abs(cross)
    return np.divide(cross, magnitude, out=np.zeros_like(cross), where=magnitude > 1e-12)


def draw_bank(seed, pairs, panel="primary", spacing=1.0):
    """Draw adjacent left/right target twins in randomized within-pair order.

    Spacing is measured in wavelengths. The pair shares its alias family,
    independent clutter angle and coefficient, and noise. The same second
    noise is used at every candidate yaw, which permits matched policy
    comparisons. An agent sees only the first observation and the observation
    from its chosen probe.
    """
    pairs = index(pairs)
    if pairs < 1 or not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Expected a positive pair count and receiver spacing.")
    if panel not in PANELS:
        raise ValueError(f"Unknown yaw panel {panel!r}.")

    rng = np.random.default_rng(seed)
    family = rng.integers(0, 2, pairs)
    held_band = rng.integers(0, 2, pairs)
    unit = rng.random(pairs)
    if panel == "train":
        base_u = -.69 + .08 * unit
    else:
        base_u = np.where(held_band == 0, -.71, -.61) + .02 * unit
    base_u = np.where(family == 0, base_u, -1. - base_u)
    pair_first_label = rng.integers(0, 2, pairs)
    labels = np.column_stack((pair_first_label, 1 - pair_first_label)).ravel()
    base_u = np.repeat(base_u, 2)
    family = np.repeat(family, 2)
    target_u = base_u + labels

    yaw = np.deg2rad(ACTION_YAW_DEG)
    target_at_probe = np.sin(np.arcsin(target_u)[:, None] - yaw)
    # Integer-spacing aliases have identical complex steering at zero yaw.
    # Use one canonical input for both labels to avoid roundoff side cues.
    target_at_start = base_u if spacing == 1.0 else target_u
    target_at_probe[:, ACTION_YAW_DEG == 0.] = target_at_start[:, None]
    clean_first = _steering(target_at_start, spacing)
    clean_second = _steering(target_at_probe, spacing)

    # Both paths sum coherently at each receiver. The pivot receiver retains
    # its path coefficients as the other receiver rotates around it.
    clutter_azimuth = np.deg2rad(rng.uniform(-65., 65., pairs))
    clutter_phase = rng.uniform(-np.pi, np.pi, pairs)
    clutter_amplitude = CLUTTER_AMPLITUDES.get(panel, 0.)
    if clutter_amplitude:
        coefficient = np.repeat(clutter_amplitude * np.exp(1j * clutter_phase), 2)
        clutter_azimuth = np.repeat(clutter_azimuth, 2)
        at_start = _steering(np.sin(clutter_azimuth), spacing)
        at_probe = _steering(np.sin(clutter_azimuth[:, None] - yaw), spacing)
        pivot = 1. + coefficient
        clean_first = _normalized_correlation(pivot, clean_first + coefficient * at_start)
        clean_second = _normalized_correlation(
            pivot[:, None], clean_second + coefficient[:, None] * at_probe,
        )

    sigma = .30 if panel == "noise" else .20
    first_noise = np.repeat(_complex_noise(rng, pairs, sigma), 2)
    second_noise = np.repeat(_complex_noise(rng, pairs, sigma), 2)
    masked_first = np.repeat(_complex_noise(rng, pairs, sigma), 2)
    masked_second = np.repeat(_complex_noise(rng, pairs, sigma), 2)
    return YawBank(
        first=clean_first + first_noise,
        probes=clean_second + second_noise[:, None],
        labels=labels,
        family=family,
        base_u=base_u,
        masked_first=masked_first,
        masked_second=masked_second,
    )


def observe_probe(bank, rows, probe_index):
    """Return only the requested post-yaw observation."""
    return bank.probes[rows, probe_index]


def report_reward(bank, rows, reports):
    """Return terminal rewards without exposing target labels to the agent."""
    return np.where(bank.labels[rows] == reports, 1., -1.)


@dataclass(frozen=True)
class YawObservation:
    first: complex
    second: complex | None
    yaw_deg: float


class YawEpisodeEnv:
    """Scalar one-turn interaction over a bank, with no ground truth in observations."""

    def __init__(self, bank):
        self._bank = bank
        self._row = None
        self._probed = False
        self._done = True

    def reset(self, row):
        row = index(row)
        if not 0 <= row < len(self._bank.first):
            raise IndexError("Yaw episode row is outside the bank.")
        self._row = row
        self._probed = False
        self._done = False
        return YawObservation(complex(self._bank.first[row]), None, 0.)

    def step(self, action):
        """Return observation, reward, and termination flag for one action."""
        if self._done:
            raise RuntimeError("Reset before starting a yaw episode.")
        action = index(action)
        if action in (0, 1):
            self._done = True
            return None, float(report_reward(self._bank, self._row, action)), True
        probe_index = action - 2
        if self._probed or not 0 <= probe_index < len(ACTION_YAW_DEG):
            raise ValueError("Only one yaw probe is allowed before reporting.")
        self._probed = True
        observation = YawObservation(
            complex(self._bank.first[self._row]),
            complex(observe_probe(self._bank, self._row, probe_index)),
            float(ACTION_YAW_DEG[probe_index]),
        )
        return observation, -float(PROBE_COST[probe_index]), False
