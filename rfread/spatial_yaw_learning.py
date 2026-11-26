"""Learn when to turn and how to report bearing from executed RF episodes."""

import numpy as np

from .spatial_yaw_env import ACTION_YAW_DEG, PROBE_COST, draw_bank, observe_probe, report_reward


TRAINING_SEEDS = (4601, 4602, 4603, 4604, 4605)
TERMINAL_EPISODES = 192_000
ACTION_EPISODES = 144_000
BATCH_SIZE = 6_000
FIRST_BINS = 24
DELTA_BINS = 24
REPORTS = 2
PROBES = len(ACTION_YAW_DEG)
ACTIONS = REPORTS + PROBES


def phase_bin(observation, bins):
    """Map complex phase to cyclic bins centered at integer steps from zero."""
    turns = np.angle(observation) / (2 * np.pi)
    return np.floor(turns * bins + 0.5).astype(np.intp) % bins


def report_state(z0, z1, probe_idx):
    initial = phase_bin(z0, FIRST_BINS)
    relative = phase_bin(np.asarray(z1) * np.conjugate(z0), DELTA_BINS)
    return initial, np.asarray(probe_idx, dtype=np.intp), relative


def choose_first(model, z0):
    """Return 0/1 to report immediately or 2..6 to execute one yaw probe."""
    return np.argmax(model["first_q"][phase_bin(z0, FIRST_BINS)], axis=-1)


def choose_report(model, z0, z1, probe_idx):
    """Return 0/1 from the two RF observations and zero-based reported probe."""
    return np.argmax(model["terminal_q"][report_state(z0, z1, probe_idx)], axis=-1)


def training_batches(scene_rng, action_rng, episodes):
    for start in range(0, episodes, BATCH_SIZE):
        count = min(BATCH_SIZE, episodes - start)
        seed = int(scene_rng.integers(np.iinfo(np.int64).max))
        bank = draw_bank(seed, count, panel="train")
        # One member of each adjacent pair is executed, independently of the true side.
        rows = 2 * np.arange(count) + action_rng.integers(2, size=count)
        yield bank, rows, bank.first[rows]


def accumulate(visits, totals, state_action, reward):
    index = np.ravel_multi_index(state_action, visits.shape)
    visits += np.bincount(index, minlength=visits.size).reshape(visits.shape)
    totals += np.bincount(index, weights=reward, minlength=totals.size).reshape(totals.shape)


def action_values(totals, visits):
    return np.divide(totals, visits, out=np.zeros_like(totals), where=visits > 0)


def train_terminal(scene_rng, action_rng):
    shape = (FIRST_BINS, PROBES, DELTA_BINS, REPORTS)
    visits = np.zeros(shape, dtype=np.int64)
    totals = np.zeros(shape, dtype=np.float64)
    for bank, rows, z0 in training_batches(scene_rng, action_rng, TERMINAL_EPISODES):
        probes = action_rng.integers(PROBES, size=len(rows))
        z1 = observe_probe(bank, rows, probes)
        reports = action_rng.integers(REPORTS, size=len(rows))
        reward = report_reward(bank, rows, reports)
        accumulate(visits, totals, (*report_state(z0, z1, probes), reports), reward)
    return action_values(totals, visits), visits


def train_first(model, scene_rng, action_rng):
    shape = (FIRST_BINS, ACTIONS)
    visits = np.zeros(shape, dtype=np.int64)
    totals = np.zeros(shape, dtype=np.float64)
    costs = np.asarray(PROBE_COST)
    for bank, rows, z0 in training_batches(scene_rng, action_rng, ACTION_EPISODES):
        actions = action_rng.integers(ACTIONS, size=len(rows))
        probed = actions >= REPORTS
        probes = actions[probed] - REPORTS
        z1 = observe_probe(bank, rows[probed], probes)
        reports = actions.copy()
        reports[probed] = choose_report(model, z0[probed], z1, probes)
        reward = np.asarray(report_reward(bank, rows, reports), dtype=np.float64)
        reward[probed] -= costs[probes]
        accumulate(visits, totals, (phase_bin(z0, FIRST_BINS), actions), reward)
    return action_values(totals, visits), visits


def train(seed):
    """Fit the terminal table first, then learn the turn decision from fresh episodes."""
    rngs = [np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(4)]
    terminal_q, terminal_visits = train_terminal(*rngs[:2])
    model = {
        "training_seed": np.asarray(seed, dtype=np.int64),
        "terminal_q": terminal_q,
        "terminal_visits": terminal_visits,
    }
    model["first_q"], model["first_visits"] = train_first(model, *rngs[2:])
    if terminal_visits.sum() != TERMINAL_EPISODES or model["first_visits"].sum() != ACTION_EPISODES:
        raise ValueError("Executed training episodes differ from the fixed budget")
    return model
