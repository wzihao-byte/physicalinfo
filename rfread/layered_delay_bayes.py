"""Bayes policies for a layered reflector and one choice of bistatic offset."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from .layered_delay_geometry import PS_PER_ROUND_TRIP_M, twin_delay_changes_ps


MENU = (0., .15, .30, .60)
DELTA_ABS_M = (.00050, .00240)
AIR_M = (.128, .155)
SLAB_M = (.071, .079)
INDEX = (1.040, 1.055)
CARRIER_GHZ = 77.
SIGMA_FIRST_PS = .70
SIGMA_PHASE_PER_AXIS = .25
SIGMA_TIMING_PS = 1.50


def probe_cost(offset_m):
    """Cost of one additional observation at the given full Tx–Rx offset."""
    return .04 + .04 * np.asarray(offset_m, dtype=float) / MENU[-1]


def phase_reading(delay_ps):
    """Unit phasor at 77 GHz, with a differential round-trip delay in ps."""
    return np.exp(-2j * np.pi * (CARRIER_GHZ / 1000.) * np.asarray(delay_ps))


def _uniform_nodes(bounds, count):
    if type(count) is not int or count < 1:
        raise ValueError("Quadrature node counts must be positive integers")
    center = sum(bounds) / 2.
    radius = (bounds[1] - bounds[0]) / 2.
    nodes, weights = np.polynomial.legendre.leggauss(count)
    return center + radius * nodes, weights / 2.


def _edges(values, name):
    values = np.asarray(values, dtype=float)
    if (
        values.ndim != 1 or not len(values)
        or not np.isfinite(values).all() or (np.diff(values) <= 0.).any()
    ):
        raise ValueError(f"{name} must be a strictly increasing vector of finite cut points")
    return values


def _normal_cell_mass(mean, sigma, edges):
    bounds = np.r_[-np.inf, edges, np.inf]
    z = (bounds - mean[..., None]) / sigma
    lower, upper = z[..., :-1], z[..., 1:]
    # In the positive tail, differencing survival functions avoids cancellation.
    return np.where(lower > 0., ndtr(-lower) - ndtr(-upper), ndtr(upper) - ndtr(lower))


def _second_cell_mass(delay, sigma, edges, mode):
    if mode == "timing":
        return _normal_cell_mass(delay, sigma, edges)
    reading = phase_reading(delay)
    real = _normal_cell_mass(reading.real, sigma, edges)
    imag = _normal_cell_mass(reading.imag, sigma, edges)
    return (real[..., :, None] * imag[..., None, :]).reshape(*delay.shape, -1)


def _choose_rows(net, allow_stop):
    actions = np.argmax(net, axis=0)
    if allow_stop:
        best = np.take_along_axis(net, actions[None, ...], axis=0)[0]
        actions = np.where(best > 0., actions, -1)
    return actions


def _summarize(actions, payout, costs, first_mass):
    columns = np.flatnonzero(actions >= 0)
    probes = actions[columns]
    accuracy_advantage = float(payout[probes, columns].sum())
    expense = float(costs[probes, columns].sum())
    return {
        "accuracy": .5 * (1. + accuracy_advantage),
        "expected_cost": expense,
        "expected_reward": accuracy_advantage - expense,
        "probe_probability": float(first_mass[columns].sum()),
        "action_probability": {
            str(offset): float(first_mass[actions == action].sum())
            for action, offset in enumerate(MENU)
        },
    }


@dataclass(frozen=True)
class BayesPolicy:
    """Integrated training-prior action and terminal classification tables."""

    mode: str
    first_edges: np.ndarray
    second_edges: np.ndarray
    net_reward_mass: np.ndarray
    decisions: np.ndarray
    second_only_decisions: np.ndarray
    values: dict

    def _quantize_first(self, observation):
        reading = np.asarray(observation)
        if np.iscomplexobj(reading) or not np.isfinite(reading).all():
            raise ValueError("Initial normal timing observation must be finite and real")
        return np.searchsorted(self.first_edges, reading, side="right")

    def _quantize_second(self, observation):
        reading = np.asarray(observation)
        if not np.isfinite(reading).all():
            raise ValueError("Additional RF observation must be finite")
        if self.mode == "timing":
            if np.iscomplexobj(reading):
                raise ValueError("Additional timing observation must be real")
            return np.searchsorted(self.second_edges, reading, side="right")
        real = np.searchsorted(self.second_edges, reading.real, side="right")
        imag = np.searchsorted(self.second_edges, reading.imag, side="right")
        return real * (len(self.second_edges) + 1) + imag

    def choose(self, z0, allow_stop=True, fixed=None):
        """Return a menu index or -1 to stop. A fixed choice is a menu index."""
        first = self._quantize_first(z0)
        net = self.net_reward_mass[:, first]
        if fixed is None:
            chosen = _choose_rows(net, allow_stop)
        else:
            if (
                isinstance(fixed, (bool, np.bool_))
                or not isinstance(fixed, (int, np.integer)) or not 0 <= fixed < len(MENU)
            ):
                raise ValueError("fixed must be an integer index in MENU")
            selected = np.full(first.shape, fixed, dtype=int)
            chosen = np.where(net[fixed] > 0., selected, -1) if allow_stop else selected
        return chosen.item() if chosen.ndim == 0 else chosen

    def decode(self, z0, z1, action):
        """Predict 0 for plate motion and 1 for refractive-index change."""
        action = np.asarray(action)
        if action.dtype.kind not in "iu" or ((action < -1) | (action >= len(MENU))).any():
            raise ValueError("action must contain integer menu indices or -1 for stopping")
        first = self._quantize_first(z0)
        second = self._quantize_second(np.where(action == -1, 0, z1))
        prediction = np.where(action == -1, 0, self.decisions[action, first, second])
        return prediction.item() if prediction.ndim == 0 else prediction

    def decode_second(self, z1, action):
        """Classify using the additional RF alone, marginalizing the first readout."""
        action = np.asarray(action)
        if action.dtype.kind not in "iu" or ((action < 0) | (action >= len(MENU))).any():
            raise ValueError("action must contain integer menu indices")
        second = self._quantize_second(z1)
        prediction = self.second_only_decisions[action, second]
        return prediction.item() if prediction.ndim == 0 else prediction


def build_policy(
    mode="phase", *, sigma_first_ps=SIGMA_FIRST_PS, sigma_second=None,
    delta_nodes=80, air_nodes=4, slab_nodes=3, index_nodes=3,
    first_edges=None, second_edges=None,
):
    """Integrate equal-probability causes over the independent uniform training prior.

    First RF is signed normal differential timing in ps. The second RF is either
    differential timing in ps or a complex differential phasor with independent
    equal-variance Gaussian I/Q noise. Cut points have implicit infinite tails.
    Rewards use +1/−1 for a correct/wrong answer minus any additional probe cost.
    """
    if mode not in ("phase", "timing"):
        raise ValueError("mode must be phase or timing")
    if sigma_second is None:
        sigma_second = SIGMA_PHASE_PER_AXIS if mode == "phase" else SIGMA_TIMING_PS
    if not (np.isfinite(sigma_first_ps) and sigma_first_ps > 0. and np.isfinite(sigma_second) and sigma_second > 0.):
        raise ValueError("Both observation standard deviations must be finite and positive")
    if first_edges is None:
        first_edges = np.arange(-20., 20.25, .5)
    if second_edges is None:
        second_edges = np.arange(-1.75, 1.875, .25) if mode == "phase" else np.arange(-36., 36.25, .5)
    first_edges = _edges(first_edges, "first_edges")
    second_edges = _edges(second_edges, "second_edges")

    delta_abs, delta_weights = _uniform_nodes(DELTA_ABS_M, delta_nodes)
    delta = np.r_[-delta_abs[::-1], delta_abs]
    signed_weights = np.r_[delta_weights[::-1], delta_weights] / 2.
    air, air_weights = _uniform_nodes(AIR_M, air_nodes)
    slab, slab_weights = _uniform_nodes(SLAB_M, slab_nodes)
    index, index_weights = _uniform_nodes(INDEX, index_nodes)
    nuisance_weights = np.einsum("i,j,k->ijk", air_weights, slab_weights, index_weights)
    first_joint = _normal_cell_mass(delta * PS_PER_ROUND_TRIP_M, sigma_first_ps, first_edges).T * signed_weights
    first_mass = first_joint.sum(axis=1)
    if not np.isclose(first_mass.sum(), 1., rtol=0., atol=1e-12):
        raise ValueError("First-observation probability does not sum to one")

    second_axis_cells = len(second_edges) + 1
    second_cells = second_axis_cells ** 2 if mode == "phase" else second_axis_cells
    payout = np.empty((len(MENU), len(first_mass)))
    decisions = np.zeros((len(MENU), len(first_mass), second_cells), dtype=np.int8)
    second_only_decisions = np.zeros((len(MENU), second_cells), dtype=np.int8)
    second_only_payout = np.zeros(len(MENU))
    for action, offset in enumerate(MENU):
        if offset == 0.:
            # At normal incidence the paired causes give exactly the same distribution.
            payout[action] = 0.
            continue

        delay_motion, delay_index = twin_delay_changes_ps(
            air[None, :, None, None], slab[None, None, :, None], index[None, None, None, :],
            delta[:, None, None, None], offset,
        )
        # Average over nuisance variables first. The normal reading depends only on delta.
        motion_cells = _second_cell_mass(delay_motion, sigma_second, second_edges, mode)
        index_cells = _second_cell_mass(delay_index, sigma_second, second_edges, mode)
        difference = np.einsum("ijk,dijko->do", nuisance_weights, index_cells - motion_cells)
        joint = first_joint @ difference
        payout[action] = .5 * np.abs(joint).sum(axis=1)
        decisions[action] = joint > 0.
        marginal = signed_weights @ difference
        second_only_payout[action] = .5 * np.abs(marginal).sum()
        second_only_decisions[action] = marginal > 0.

    action_costs = probe_cost(MENU)
    costs = action_costs[:, None] * first_mass
    net = payout - costs
    adaptive_forced = _summarize(_choose_rows(net, False), payout, costs, first_mass)
    adaptive_optional = _summarize(_choose_rows(net, True), payout, costs, first_mass)
    fixed = []
    for action, offset in enumerate(MENU):
        forced = np.full(len(first_mass), action, dtype=int)
        optional = np.where(net[action] > 0., action, -1)
        fixed.append({
            "action_index": action,
            "offset_m": offset,
            "forced": _summarize(forced, payout, costs, first_mass),
            "optional": _summarize(optional, payout, costs, first_mass),
            "second_rf_only_accuracy": float(.5 * (1. + second_only_payout[action])),
            "second_rf_only_reward": float(second_only_payout[action] - action_costs[action]),
        })
    best_fixed_forced = max(fixed, key=lambda row: row["forced"]["expected_reward"])
    best_fixed_optional = max(fixed, key=lambda row: row["optional"]["expected_reward"])
    best_second = max(fixed, key=lambda row: row["second_rf_only_reward"])
    values = {
        "mode": mode,
        "training_prior": {
            "signed_absolute_delta_m": list(DELTA_ABS_M),
            "air_m": list(AIR_M),
            "slab_m": list(SLAB_M),
            "refractive_index": list(INDEX),
        },
        "quadrature_nodes": {"delta_per_sign": delta_nodes, "air": air_nodes, "slab": slab_nodes, "index": index_nodes},
        "sigma_first_ps": float(sigma_first_ps),
        "sigma_second": float(sigma_second),
        "first_quantizer_edges_ps": first_edges.tolist(),
        "second_quantizer_edges": second_edges.tolist(),
        "fixed": fixed,
        "best_fixed_forced": best_fixed_forced,
        "best_fixed_optional": best_fixed_optional,
        "adaptive_forced": adaptive_forced,
        "adaptive_optional": adaptive_optional,
        "adaptive_gain_over_fixed_forced": adaptive_forced["expected_reward"] - best_fixed_forced["forced"]["expected_reward"],
        "adaptive_gain_over_fixed_optional": adaptive_optional["expected_reward"] - best_fixed_optional["optional"]["expected_reward"],
        "first_rf_masked_best_fixed": {
            "action_index": best_second["action_index"],
            "offset_m": best_second["offset_m"],
            "accuracy": best_second["second_rf_only_accuracy"],
            "forced_reward": best_second["second_rf_only_reward"],
            "optional_reward": max(0., best_second["second_rf_only_reward"]),
        },
        "immediate_accuracy": .5,
        "immediate_reward": 0.,
    }
    return BayesPolicy(mode, first_edges, second_edges, net, decisions, second_only_decisions, values)

