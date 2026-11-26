"""Train and evaluate a two-decision RF sensing policy on held-out physical configurations."""
import argparse
import numpy as np

from .active_doppler_env import ActiveDopplerEnv, FREQ_HZ, PROBE_COST, PROBE_SPEED_MPS, WAVELENGTH_M, generate_bank
from .widar_fixed_term import RESULTS, digest, write_json


ROUND = RESULTS / "22"
SEEDS = tuple(range(2201, 2206))
PANELS = ("matched", "shift", "clutter")
METHODS = ("active", "static", "masked_rf", "sham", "fixed_x", "fixed_y",
           "geometry_learned", "physics", "wrong_axis", "physics_x", "physics_y")
ACTIONS = ("approach", "recede", "static", "x", "y")
EDGES = (-2.5, -.5, .5, 2.5)
N_BATCH = 32
N_PAIR = 128


def locked_hash():
    value = digest(ROUND / "protocol.md")
    if value != (ROUND / "protocol.sha256").read_text("ascii").strip():
        raise ValueError("Round 22 protocol checksum mismatch")
    return value


def select_action(q, rng, epsilon):
    if rng.random() < epsilon:
        return int(rng.integers(len(q)))
    return int(rng.choice(np.flatnonzero(q == q.max())))


def update(q, n, index, reward):
    n[index] += 1
    q[index] += (reward - q[index]) / n[index]


def train(seed):
    rng = np.random.default_rng(seed)
    initial = np.zeros((2, len(ACTIONS)))
    terminal = np.zeros((2, 3, 5, 2))
    n0, n1 = np.zeros_like(initial, dtype=int), np.zeros_like(terminal, dtype=int)
    # Each sampled pair supplies exactly one training episode; counterfactuals stay hidden.
    for batch in range(32):
        bank = generate_bank(seed * 100 + batch, 500, "train")
        env = ActiveDopplerEnv(bank, seed=seed + batch)
        for pair in range(500):
            obs = env.reset(pair=pair, sign_index=int(rng.integers(2)))
            geometry = int(obs["bearing_deg"] > 45)
            epsilon = 1 if batch < 2 else .25
            action = select_action(initial[geometry], rng, epsilon)
            second, reward, done = env.step(ACTIONS[action])
            total = reward
            if not done:
                delta = np.argmax(second["spectrum"]) - np.argmax(obs["spectrum"])
                state = (geometry, action-2, int(np.searchsorted(EDGES, delta)))
                guess = select_action(terminal[state], rng, epsilon)
                _, reward, done = env.step(ACTIONS[guess])
                if not done:
                    raise ValueError("A direction decision must end the episode")
                update(terminal, n1, state + (guess,), reward)
                total += reward
            update(initial, n0, (geometry, action), total)
    return initial, n0, terminal, n1


def freeze():
    protocol = locked_hash()
    values = [train(seed) for seed in SEEDS]
    keys = ("initial_q", "initial_n", "terminal_q", "terminal_n")
    arrays = {name: np.stack([row[i] for row in values]) for i, name in enumerate(keys)}
    if not (arrays["initial_n"].sum(axis=(1, 2)) == 16000).all():
        raise ValueError("Training count mismatch")
    np.savez_compressed(ROUND / "policies.npz", protocol_sha256=protocol,
                        training_seeds=SEEDS, actions=ACTIONS, **arrays)


def evaluate_batch(bank, policies):
    # Arrays below contain observations only. The true sign is used later to score decisions.
    bearing = bank["bearing_deg"]
    geometry = (bearing > 45).astype(int)
    initial_peak = np.argmax(bank["first"], axis=-1)
    second_peak = np.argmax(bank["second"], axis=-1)
    rows = np.arange(len(geometry))[:, None]
    signs = np.arange(2)[None, :]
    shape = (len(METHODS), len(SEEDS), len(bearing), 2)
    decisions, actions = np.empty(shape, np.int8), np.empty(shape, np.int8)
    for s, (q0, q1) in enumerate(zip(policies["initial_q"], policies["terminal_q"])):
        greedy = q0.argmax(axis=-1)[geometry]
        for j, name in enumerate(METHODS):
            if name in ("active", "sham", "wrong_axis", "masked_rf"):
                cmd = greedy
            elif name in ("physics", "geometry_learned"):
                cmd = 3 + geometry
            else:
                fixed = {"static": 2, "fixed_x": 3, "fixed_y": 4, "physics_x": 3, "physics_y": 4}
                cmd = np.full(len(geometry), fixed[name])
            actions[j, s] = cmd[:, None]
            probe = np.maximum(cmd - 2, 0)  # immediate answers bypass this observation
            actual = probe
            if name == "sham":
                actual = np.zeros_like(probe)
            elif name == "wrong_axis":
                actual = np.array([0, 2, 1])[probe]
            after = second_peak[rows, signs, actual[:, None]]
            delta = after - initial_peak if name != "masked_rf" else np.zeros_like(initial_peak)
            if name in ("physics", "physics_x", "physics_y"):
                bearing_rad = np.deg2rad(bearing)
                projected = PROBE_SPEED_MPS * np.where(cmd == 3, np.cos(bearing_rad), np.sin(bearing_rad))
                projected[np.abs(projected) < 1e-14] = 0
                projected_hz = (2 / WAVELENGTH_M) * projected[:, None]
                before_hz = FREQ_HZ[initial_peak]
                measured = FREQ_HZ[after]
                err_approach = np.abs(measured - (before_hz + projected_hz))
                err_recede = np.abs(measured - np.abs(before_hz - projected_hz))
                guess = (err_recede < err_approach - 1e-10).astype(int)
            else:
                state = np.searchsorted(EDGES, delta)
                guess = q1[geometry[:, None], probe[:, None], state].argmax(axis=-1)
            decisions[j, s] = np.where(cmd[:, None] < 2, cmd[:, None], guess)
    return decisions, actions, geometry


def resampling_weights():
    rng = np.random.default_rng(22400)
    samples = [rng.integers(n, size=(10000, n)) for n in (len(SEEDS), N_BATCH)]
    weights = [np.stack([(idx == k).mean(1) for k in range(idx.shape[1])], axis=1) for idx in samples]
    return (weights[0][:, :, None] * weights[1][:, None, :]).reshape(10000, -1)


def estimate(mean, distribution):
    return {"mean": float(mean), "ci95": np.quantile(distribution, [.025, .975]).tolist()}


def summarize(guess, action, geometry, weights):
    correct = guess == np.arange(2)
    probe = action >= 2
    matched = action == 3 + geometry[None, None, :, :, None]
    rewards = 2.0 * correct - 1 - PROBE_COST * probe
    metrics = {"accuracy": correct, "return": rewards, "probe_rate": probe, "near_axis_rate": matched}
    result = {m: {} for m in METHODS}
    contrasts = {}
    for key, values in metrics.items():
        means = values.mean(axis=(-1, -2))  # method, seed, scene batch
        bootstrap = weights @ means.reshape(len(METHODS), -1).T
        points = means.mean(axis=(1, 2))
        for j, m in enumerate(METHODS):
            result[m][key] = estimate(points[j], bootstrap[:, j])
        if key in ("accuracy", "return"):
            comparisons = {}
            for j, m in enumerate(METHODS[1:], start=1):
                comparisons["active_vs_" + m] = estimate(points[0] - points[j], bootstrap[:, 0] - bootstrap[:, j])
            for label, names in (("best_fixed", ("fixed_x", "fixed_y")),
                                 ("best_fixed_physics", ("physics_x", "physics_y"))):
                fixed = [METHODS.index(m) for m in names]
                comparisons["active_vs_" + label] = estimate(points[0] - points[fixed].max(),
                                                              bootstrap[:, 0] - bootstrap[:, fixed].max(axis=1))
            contrasts[key] = comparisons
    controls = ("active_vs_static", "active_vs_masked_rf", "active_vs_sham")
    info = (result["active"]["accuracy"]["ci95"][0] > .5 and
            all(contrasts["accuracy"][c]["ci95"][0] > 0 for c in controls))
    choice = info and all(contrasts[k]["active_vs_best_fixed"]["ci95"][0] > 0 for k in ("accuracy", "return"))
    return {"methods": result, "contrasts": contrasts, "uses_active_rf": bool(info), "adaptive_axis_gain": bool(choice),
            "active_accuracy_by_seed": correct[0].mean(axis=(1, 2, 3)).tolist()}


def score():
    protocol = locked_hash()
    addendum = digest(ROUND / "controls_addendum.md")
    if addendum != (ROUND / "controls_addendum.sha256").read_text("ascii").strip():
        raise ValueError("Controls addendum checksum mismatch")
    path = ROUND / "policies.npz"
    with np.load(path, allow_pickle=False) as archive:
        policies = dict(archive)
    if policies["protocol_sha256"].item() != protocol or tuple(policies["training_seeds"]) != SEEDS:
        raise ValueError("Incompatible policy archive")
    shape = (len(PANELS), len(METHODS), len(SEEDS), N_BATCH, N_PAIR, 2)
    guess, action = np.empty(shape, np.int8), np.empty(shape, np.int8)
    geometry = np.empty((len(PANELS), N_BATCH, N_PAIR), np.int8)
    weights, reports = resampling_weights(), {}
    for p, panel in enumerate(PANELS):
        for b in range(N_BATCH):
            seed = (222000 if panel == "matched" else 223000) + b
            bank = generate_bank(seed, N_PAIR, panel)
            np.testing.assert_array_equal(bank["first"][:, 0], bank["first"][:, 1])
            np.testing.assert_array_equal(bank["second"][:, 0, 0], bank["second"][:, 1, 0])
            g, a, geom = evaluate_batch(bank, policies)
            guess[p, :, :, b], action[p, :, :, b], geometry[p, b] = g, a, geom
        reports[panel] = summarize(guess[p], action[p], geometry[p], weights)
    archive = ROUND / "trials.npz"
    np.savez_compressed(archive, panels=PANELS, methods=METHODS, guess=guess, first_action=action, geometry=geometry)
    write_json(ROUND / "results.json", {"protocol_sha256": protocol, "controls_addendum_sha256": addendum,
                                        "policies_sha256": digest(path),
                                        "trials_sha256": digest(archive), "training_seeds": list(SEEDS),
                                        "batches": N_BATCH, "pairs_per_batch": N_PAIR, "panels": reports})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "score"))
    if parser.parse_args().stage == "train":
        freeze()
    else:
        score()
