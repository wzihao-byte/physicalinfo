"""Choose whether to counterprobe a folded Doppler spectrum in strong clutter."""

import json

import numpy as np
from scipy.special import logsumexp

from .active_doppler_env import FREQ_HZ, FS_HZ, N_SAMPLES, PROBE_COST, PROBE_SPEED_MPS, WAVELENGTH_M, fold_spectrum
from .operanet_observations import sha256_file
from .widar_fixed_term import RESULTS

OUT = RESULTS / "30"
TIME = np.arange(N_SAMPLES) / FS_HZ
DOPPLER = 2 / WAVELENGTH_M
SPEED = np.arange(8, 71) / 100
SIGNS = np.array([-1, 1])
LABEL = np.arange(2)
U = PROBE_SPEED_MPS
ACTIONS = ("stop", "repeat", "reverse")
METHODS = ("guess", "stop", "repeat", "reverse", "threshold", "learned", "masked", "sham")
PANELS = ("collision", "different_speed", "bearing_error")
TRAIN_SEEDS = tuple(range(3001, 3006))
COST = PROBE_COST


def template(movement):
    keep = ((FREQ_HZ > 0) & (FREQ_HZ < FREQ_HZ[-1])
            & (abs(FREQ_HZ - DOPPLER * abs(movement)) > 8))
    return template_for_bins(movement, keep)


def template_for_bins(movement, keep):
    center = DOPPLER * abs(SIGNS[:, None] * SPEED - movement)
    amplitude = 4 * np.exp(-.5 * ((FREQ_HZ[keep] - center.reshape(-1, 1)) / 4)**2)
    weight = amplitude / (1 + amplitude)
    penalty = np.log1p(amplitude).sum(axis=1)
    return keep, weight.T, penalty


TEMPLATES = {movement: template(movement) for movement in (0., U, -U)}


def evidence(spectrum, expected_movement):
    return evidence_for_template(spectrum, TEMPLATES[expected_movement])


def evidence_for_template(spectrum, band_template):
    keep, weight, penalty = band_template
    power = spectrum[..., keep]
    scale = np.maximum(1.19 * np.median(power, axis=-1, keepdims=True), np.finfo(power.dtype).tiny)
    evidence_values = (power / scale) @ weight - penalty
    return evidence_values.reshape(*power.shape[:-1], len(SIGNS), len(SPEED))


def draw_scenes(rng, size, condition):
    if condition == "train":
        speed = rng.uniform(.14, .65, size)
        snr = rng.uniform(-12, 0, size)
        clutter = rng.uniform(1.1, 2., size)
    else:
        speed = rng.uniform(.39, .49, size)
        snr = rng.uniform(-11, -5, size)
        clutter = rng.uniform(1.5, 2.4, size)
        if condition == "different_speed":
            group = np.arange(size) % 2
            rng.shuffle(group)
            speed = np.where(group == 0, .16 + .13 * (speed-.39)/.10, .55 + .09 * (speed-.39)/.10)
    bearing_draw = rng.uniform(.50, .80, size)
    factor = bearing_draw if condition == "bearing_error" else np.ones(size)
    return speed, snr, clutter, factor


def slot(rng, speed, snr, clutter):
    """Independent phases and noise for one possible measurement time."""
    phases = rng.uniform(-np.pi, np.pi, (len(speed), 2, 1))
    target = np.exp(1j * (phases[:, 0] + 2 * np.pi * DOPPLER * speed[:, None] * TIME))
    stationary = clutter[:, None] * np.exp(1j * phases[:, 1])
    sigma = np.sqrt(.5 * 10**(-snr / 10))[:, None]
    noise = sigma * (rng.normal(size=(len(speed), N_SAMPLES)) + 1j * rng.normal(size=(len(speed), N_SAMPLES)))
    return target, stationary, noise


def measure(observation, movement, factor):
    target, stationary, noise = observation
    target_shift = np.exp(-2j * np.pi * DOPPLER * movement * TIME)
    stationary_shift = np.exp(-2j * np.pi * DOPPLER * (factor * movement)[:, None] * TIME)
    toward = target.conj() * target_shift + stationary.conj() * stationary_shift + noise.conj()
    away = target * target_shift + stationary * stationary_shift + noise
    return fold_spectrum(np.stack((toward, away), axis=1))


def decide(scores):
    support = logsumexp(scores, axis=-1)
    margin = support[..., 1] - support[..., 0]
    return (margin >= 0).astype(np.int8), margin


def choices(quiet, first, repeat, reverse):
    first_scores = quiet + first
    stop, margin = decide(first_scores)
    repetition, _ = decide(first_scores + repeat)
    reversal, _ = decide(first_scores + reverse)
    quiet_speed = SPEED[quiet[..., 0, :].argmax(axis=-1)]
    near_collision = abs(quiet_speed - 2*U) <= .07 + 1e-12
    confidence = np.searchsorted([.75, 2., 4.], abs(margin), side="right")
    state = 8*stop + 4*near_collision + confidence
    return {"state": state.astype(np.int8), "margin": margin,
            "quiet_speed_mps": quiet_speed, "decisions": np.stack([stop, repetition, reversal], axis=-1)}


def bank(seed, count, condition, controls=False):
    rng = np.random.default_rng(seed)
    speed, snr, clutter, factor = draw_scenes(rng, count, condition)
    quiet = measure(slot(rng, speed, snr, clutter), 0., factor)
    first = slot(rng, speed, snr, clutter)
    second = slot(rng, speed, snr, clutter)
    quiet_e = evidence(quiet, 0.)
    result = choices(quiet_e, evidence(measure(first, U, factor), U),
                     evidence(measure(second, U, factor), U), evidence(measure(second, -U, factor), -U))
    result.update(speed_mps=speed, snr_db=snr, clutter_amplitude=clutter, clutter_projection=factor,
                  quiet_mirror_max_abs=float(np.max(abs(quiet[:, 0] - quiet[:, 1]))))
    if controls:
        no_first = measure(first, 0., factor)
        no_second = measure(second, 0., factor)
        result["sham"] = choices(quiet_e, evidence(no_first, U), evidence(no_second, U), evidence(no_second, -U))
        zero = np.zeros_like(quiet_e)
        result["masked"] = choices(zero, zero, zero, zero)
    return result


def realized(decisions, actions):
    chosen = np.take_along_axis(decisions, actions[..., None], axis=-1)[..., 0]
    return chosen, 2*(chosen == LABEL) - 1 - COST * (1 + (actions != 0))


def learn():
    policies, visits, values = [], [], []
    for seed in TRAIN_SEEDS:
        train = bank(seed, 8000, "train")
        exploration = np.random.default_rng(seed + 400).integers(len(ACTIONS), size=train["state"].shape)
        _, reward = realized(train["decisions"], exploration)
        counts = np.zeros((16, len(ACTIONS)), dtype=np.int64)
        reward_sum = np.zeros_like(counts, dtype=float)
        chosen = (train["state"].ravel(), exploration.ravel())
        np.add.at(counts, chosen, 1)
        np.add.at(reward_sum, chosen, reward.ravel())
        q = np.divide(reward_sum, counts, out=np.full_like(reward_sum, -np.inf), where=counts > 0)
        policies.append(q.argmax(axis=1))
        visits.append(counts)
        values.append(q)
    return np.array(policies), np.array(visits), np.array(values)


def score_bank(pool, policies):
    decisions, state = pool["decisions"], pool["state"]
    trial_shape = (len(policies), *state.shape)
    action = {name: np.full(trial_shape, index, dtype=np.int8) for index, name in enumerate(ACTIONS)}
    action["threshold"] = np.broadcast_to(np.where(abs(pool["margin"]) < .75, 2, 0), trial_shape)
    action["learned"] = policies[:, state]
    for name in ("masked", "sham"):
        action[name] = policies[:, pool[name]["state"]]
    picked, reward = {}, {}
    for name, performed in action.items():
        observed = pool[name]["decisions"] if name in ("masked", "sham") else decisions
        picked[name], reward[name] = realized(np.broadcast_to(observed, (*trial_shape, len(ACTIONS))), performed)
    picked["guess"] = np.ones(trial_shape, dtype=np.int8)
    reward["guess"] = 2*(picked["guess"] == LABEL) - 1
    action["guess"] = np.zeros(trial_shape, dtype=np.int8)
    return (np.stack([picked[k] for k in METHODS]), np.stack([reward[k] for k in METHODS]),
            np.stack([action[k] for k in METHODS]))


def weighted_bootstrap(values, seed_counts, batch_counts):
    return np.einsum("is,sb,ib->i", seed_counts, values, batch_counts)


def count_weights(rng, size):
    draws = rng.integers(size, size=(10000, size))
    return (draws[:, :, None] == np.arange(size)).mean(axis=1)


def interval(values, empirical):
    return [float(empirical), *np.quantile(values, [.025, .975]).tolist()]


def summarize(decisions, reward, action):
    # Input dimensions are method, training seed, test batch, pair, true direction.
    correct = decisions == LABEL
    approach = correct[..., 0].mean(axis=-1)
    recede = correct[..., 1].mean(axis=-1)
    by_batch = {"accuracy": correct.mean(axis=(-1, -2)), "approach_recall": approach,
                "recede_recall": recede, "net_return": reward.mean(axis=(-1, -2)),
                "second_probe_rate": (action != 0).mean(axis=(-1, -2))}
    rng = np.random.default_rng(30200)
    seed_counts = count_weights(rng, decisions.shape[1])
    batch_counts = count_weights(rng, decisions.shape[2])
    points = {metric: metric_values.mean(axis=(1, 2)) for metric, metric_values in by_batch.items()}
    bootstrap = {metric: np.array([weighted_bootstrap(row, seed_counts, batch_counts) for row in metric_values])
                 for metric, metric_values in by_batch.items()}
    points["worst_recall"] = np.minimum(points["approach_recall"], points["recede_recall"])
    bootstrap["worst_recall"] = np.minimum(bootstrap["approach_recall"], bootstrap["recede_recall"])
    metrics = {name: {k: interval(bootstrap[k][i], point[i]) for k, point in points.items()}
               for i, name in enumerate(METHODS)}
    returns = {name: bootstrap["net_return"][i] for i, name in enumerate(METHODS)}
    observed = {name: points["net_return"][i] for i, name in enumerate(METHODS)}
    trials = {name: bootstrap["worst_recall"][i] for i, name in enumerate(METHODS)}
    worst = {name: points["worst_recall"][i] for i, name in enumerate(METHODS)}
    controls = ("stop", "repeat", "reverse", "threshold")
    comparisons = {
        "reverse_minus_stop": interval(returns["reverse"]-returns["stop"], observed["reverse"]-observed["stop"]),
        "reverse_minus_repeat": interval(returns["reverse"]-returns["repeat"], observed["reverse"]-observed["repeat"]),
        "learned_minus_best_rule": interval(returns["learned"]-np.maximum.reduce([returns[k] for k in controls]),
                                           observed["learned"]-max(observed[k] for k in controls)),
        "learned_minus_masked": interval(returns["learned"]-returns["masked"], observed["learned"]-observed["masked"]),
        "learned_minus_sham": interval(returns["learned"]-returns["sham"], observed["learned"]-observed["sham"]),
    }
    return {"metrics": metrics, "paired_return_differences": comparisons,
            "reverse_minus_repeat_worst_recall": interval(trials["reverse"]-trials["repeat"],
                                                          worst["reverse"]-worst["repeat"]),
            "reverse_gate_passed": min(comparisons[k][1] for k in ("reverse_minus_stop", "reverse_minus_repeat")) > 0,
            "learning_gate_passed": min(comparisons[f"learned_minus_{k}"][1]
                                        for k in ("best_rule", "masked", "sham")) > 0}


def main():
    digest = sha256_file(OUT / "protocol.md")
    if digest != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol digest mismatch")
    policies, visits, q = learn()
    np.savez_compressed(OUT / "policies.npz", policy=policies, visits=visits, action_values=q,
                        actions=np.array(ACTIONS), training_seed=np.array(TRAIN_SEEDS))
    archived = {}
    scores = {}
    for condition in PANELS:
        start = 30100 if condition == "different_speed" else 30000
        test = [bank(seed, 128, condition, controls=True) for seed in range(start, start+32)]
        decisions, reward, action = (np.stack(items, axis=2) for items in zip(*(score_bank(pool, policies) for pool in test)))
        result = summarize(decisions, reward, action)
        result["quiet_mirror_max_abs"] = max(pool["quiet_mirror_max_abs"] for pool in test)
        scores[condition] = result
        records = {"decisions": decisions, "return": reward, "action": action}
        for name in ("speed_mps", "snr_db", "clutter_amplitude", "clutter_projection", "state", "margin", "quiet_speed_mps"):
            records[name] = np.stack([pool[name] for pool in test])
        archived.update({f"{condition}_{key}": values for key, values in records.items()})
        print(condition, "reverse", result["reverse_gate_passed"], "learning", result["learning_gate_passed"], flush=True)
    np.savez_compressed(OUT / "trials.npz", methods=np.array(METHODS), **archived)
    result = {"protocol_sha256": digest, "policies_sha256": sha256_file(OUT / "policies.npz"),
              "trials_sha256": sha256_file(OUT / "trials.npz"), "methods": list(METHODS), "panels": scores}
    (OUT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
