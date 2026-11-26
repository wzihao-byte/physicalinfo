"""Reward-only tabular policies for probing layered-medium delay changes."""

import numpy as np

from .layered_delay_env import (
    BASELINES_M,
    CARRIER_PER_PS,
    MODES,
    PROBE_COST,
    draw_bank,
    observe_probe,
    report_reward,
)
from .spatial_yaw_learning import accumulate, action_values, phase_bin


TRAINING_SEEDS = (4901, 4902, 4903, 4904)
TERMINAL_EPISODES = 240_000
ACTION_EPISODES = 192_000
BATCH_SIZE = 6_000
FIRST_EDGES_PS = np.arange(-30, 31, dtype=float) * .6
TIMING_DELTA_EDGES_PS = np.arange(-20, 21, dtype=float) * .6
FIRST_EDGES_PS.setflags(write=False)
TIMING_DELTA_EDGES_PS.setflags(write=False)
PHASE_BINS = 32
REPORTS = 2
PROBES = len(BASELINES_M)
ACTIONS = REPORTS + PROBES


def first_state(z0):
    return np.searchsorted(FIRST_EDGES_PS, np.asarray(z0, dtype=float), side="right")


def report_state(mode, z0, z1, probe_index):
    z0 = np.asarray(z0, dtype=float)
    if mode == "phase":
        corrected = np.asarray(z1) * np.exp(2j * np.pi * CARRIER_PER_PS * z0)
        delta = phase_bin(corrected, PHASE_BINS)
    elif mode == "timing":
        delta = np.searchsorted(TIMING_DELTA_EDGES_PS, np.asarray(z1, dtype=float) - z0, side="right")
    else:
        raise ValueError(f"Unknown observation mode: {mode!r}")
    return first_state(z0), np.asarray(probe_index, dtype=np.intp), delta


def choose_first(model, z0):
    """Return 0/1 for an immediate report or 2..5 for one probe."""
    return np.argmax(model["first_q"][first_state(z0)], axis=-1)


def choose_report(model, z0, z1, probe_index):
    """Return a terminal report given only the received RF and zero-based probe."""
    mode = np.asarray(model["mode"]).item()
    state = report_state(mode, z0, z1, probe_index)
    return np.argmax(model["terminal_q"][state], axis=-1)


def training_batches(mode, scene_rng, action_rng, episodes):
    for start in range(0, episodes, BATCH_SIZE):
        count = min(BATCH_SIZE, episodes - start)
        scene_seed = int(scene_rng.integers(np.iinfo(np.int64).max))
        bank = draw_bank(scene_seed, count, mode=mode, panel="train")
        # Execute only one randomly chosen member of each adjacent twin pair.
        rows = 2 * np.arange(count) + action_rng.integers(2, size=count)
        yield bank, rows, bank.first[rows]


def train_terminal(mode, scene_rng, action_rng):
    delta_bins = PHASE_BINS if mode == "phase" else len(TIMING_DELTA_EDGES_PS) + 1
    shape = (len(FIRST_EDGES_PS) + 1, PROBES, delta_bins, REPORTS)
    visits = np.zeros(shape, dtype=np.int64)
    totals = np.zeros(shape, dtype=np.float64)
    for bank, rows, z0 in training_batches(mode, scene_rng, action_rng, TERMINAL_EPISODES):
        probes = action_rng.integers(PROBES, size=len(rows))
        z1 = observe_probe(bank, rows, probes)
        reports = action_rng.integers(REPORTS, size=len(rows))
        reward = report_reward(bank, rows, reports)
        accumulate(visits, totals, (*report_state(mode, z0, z1, probes), reports), reward)
    return action_values(totals, visits), visits


def train_first(model, mode, scene_rng, action_rng):
    shape = (len(FIRST_EDGES_PS) + 1, ACTIONS)
    visits = np.zeros(shape, dtype=np.int64)
    totals = np.zeros(shape, dtype=np.float64)
    costs = np.asarray(PROBE_COST)
    for bank, rows, z0 in training_batches(mode, scene_rng, action_rng, ACTION_EPISODES):
        actions = action_rng.integers(ACTIONS, size=len(rows))
        probed = actions >= REPORTS
        probes = actions[probed] - REPORTS
        z1 = observe_probe(bank, rows[probed], probes)
        reports = actions.copy()
        reports[probed] = choose_report(model, z0[probed], z1, probes)
        reward = np.array(report_reward(bank, rows, reports), dtype=np.float64)
        reward[probed] -= costs[probes]
        accumulate(visits, totals, (first_state(z0), actions), reward)
    return action_values(totals, visits), visits


def train(seed, mode="phase") -> dict[str, np.ndarray]:
    """Freeze the terminal table before estimating first-action values from fresh episodes."""
    if mode not in MODES:
        raise ValueError(f"Unknown observation mode: {mode!r}")
    rngs = [np.random.default_rng(key) for key in np.random.SeedSequence(seed).spawn(4)]
    terminal_q, terminal_visits = train_terminal(mode, *rngs[:2])
    model = {
        "mode": np.asarray(mode),
        "training_seed": np.asarray(seed, dtype=np.int64),
        "terminal_q": terminal_q,
        "terminal_visits": terminal_visits,
    }
    model["first_q"], model["first_visits"] = train_first(model, mode, *rngs[2:])
    if terminal_visits.sum() != TERMINAL_EPISODES or model["first_visits"].sum() != ACTION_EPISODES:
        raise ValueError("Executed training episodes differ from the fixed budgets")
    return model
