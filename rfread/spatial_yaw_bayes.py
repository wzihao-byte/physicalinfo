"""Bayes decisions for a paired spatial-alias prior and one extra yaw reading."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr


MENU = (-20, -10, 0, 10, 20)
TRAIN_INTERVALS = ((-.69, -.61), (-.39, -.31))
HELD_INTERVALS = ((-.71, -.69), (-.61, -.59), (-.41, -.39), (-.31, -.29))
DEFAULT_SIGMA = .20
YAW_LIMIT_DEG = 20.
PROBE_COST = .06
TURN_COST_AT_LIMIT = .04


def yaw_cost(yaw_deg):
    return PROBE_COST + TURN_COST_AT_LIMIT * abs(np.asarray(yaw_deg)) / YAW_LIMIT_DEG


def _reading(u, yaw_deg):
    """Unit-amplitude phasor with a one-wavelength baseline."""
    angle = np.deg2rad(yaw_deg)
    projected = u * np.cos(angle) - np.sqrt(1. - u ** 2) * np.sin(angle)
    return np.exp(2j * np.pi * projected)


def _priors(intervals, nodes_per_interval):
    limits = np.asarray(intervals, dtype=float)
    if (
        limits.ndim != 2 or limits.shape[1] != 2 or not len(limits)
        or not np.isfinite(limits).all()
        or np.any(limits[:, 0] > limits[:, 1])
        or np.any((limits <= -1.) | (limits >= 0.))
    ):
        raise ValueError("Each alias-prior interval must lie within (-1, 0)")
    if type(nodes_per_interval) is not int or nodes_per_interval < 1:
        raise ValueError("nodes_per_interval must be a positive integer")
    abscissa, weights = np.polynomial.legendre.leggauss(nodes_per_interval)
    width = limits[:, 1] - limits[:, 0]
    center = limits.mean(axis=1)
    s = (center[:, None] + width[:, None] * abscissa / 2.).ravel()
    masses = np.tile(weights / (2. * len(limits)), len(limits))
    return s, masses


def _cell_mass(mean, sigma, bound):
    # Each component has standard deviation sigma, with no residual I/Q covariance.
    standardized = (bound[None, None, :] - np.stack((mean.real, mean.imag), axis=1)[:, :, None]) / sigma
    lower, upper = standardized[..., :-1], standardized[..., 1:]
    # Subtract survival probabilities in the positive tail to keep small masses.
    masses = np.where(lower > 0, ndtr(-lower) - ndtr(-upper), ndtr(upper) - ndtr(lower))
    re, im = masses[:, 0, :], masses[:, 1, :]
    return (re[:, :, None] * im[:, None, :]).reshape(len(mean), -1)


def _side_means(s, yaw_deg):
    negative = _reading(s, yaw_deg)
    if yaw_deg == 0.:
        # The two means are identical by construction at the starting yaw.
        return negative, negative
    return negative, _reading(s + 1., yaw_deg)


def _action_tables(s, masses, first_joint, bound, sigma, yaw_deg, terminal_table):
    negative, positive = _side_means(s, yaw_deg)
    difference = _cell_mass(positive, sigma, bound) - _cell_mass(negative, sigma, bound)
    first_cells = first_joint.shape[0]
    signed_reward = np.empty(first_cells)
    decisions = np.empty((first_cells, first_cells), dtype=np.int8) if terminal_table else None
    for start in range(0, first_cells, 128):
        end = min(first_cells, start + 128)
        # This is P(z0,z1 | +) - P(z0,z1 | -), with the alias prior integrated out.
        joint_difference = first_joint[start:end] @ difference
        signed_reward[start:end] = .5 * np.abs(joint_difference).sum(axis=1)
        if decisions is not None:
            decisions[start:end] = np.where(joint_difference >= 0, 1, -1)
    second_only_difference = masses @ difference
    oracle = 2. * ndtr(abs(positive - negative) / (2. * sigma)) - 1.
    return signed_reward, decisions, second_only_difference, oracle


def _summarize_choice(chosen, reward, costs, first_mass, menu):
    rows = np.flatnonzero(chosen >= 0)
    action = chosen[rows]
    payout = reward[action, rows].sum()
    expense = costs[action, rows].sum()
    return {
        "accuracy": float(.5 * (1. + payout)),
        "expected_cost": float(expense),
        "expected_reward": float(payout - expense),
        "probe_probability": float(first_mass[rows].sum()),
        "action_probability": {
            str(float(yaw)): float(first_mass[chosen == i].sum()) for i, yaw in enumerate(menu)
        },
    }


def _best_actions(net_reward, allow_stop):
    chosen = np.argmax(net_reward, axis=0)
    if allow_stop:
        maximum = np.take_along_axis(net_reward, chosen[None, :], axis=0)[0]
        chosen = np.where(maximum > 0, chosen, -1)
    return chosen


def _scan_fixed(s, masses, first_joint, first_mass, bound, sigma, requested):
    angles = np.unique(np.r_[requested, [-YAW_LIMIT_DEG, YAW_LIMIT_DEG]])
    curve = []
    for yaw in angles:
        reward, _, _, oracle = _action_tables(s, masses, first_joint, bound, sigma, yaw, False)
        cost = float(yaw_cost(yaw))
        quantized_net = reward - cost * first_mass
        oracle_net = oracle - cost
        curve.append({
            "yaw_deg": float(yaw),
            "quantized_forced_reward": float(quantized_net.sum()),
            "quantized_optional_reward": float(np.maximum(quantized_net, 0.).sum()),
            "known_family_parameter_forced_reward": float(masses @ oracle_net),
            "known_family_parameter_optional_reward": float(masses @ np.maximum(oracle_net, 0.)),
        })
    # The separation chord is 2|sin(pi*(u_plus' - u_minus'))|. Its action
    # derivative in radians is bounded by 4*pi, since both projected u slopes
    # have magnitude at most one. The Gaussian known-parameter reward is
    # 2*Phi(chord/(2*sigma))-1, and optional stopping is a 1-Lipschitz clipping.
    gap = np.deg2rad(np.diff(angles).max() / 2.)
    reward_slope = 4. * np.pi / (sigma * np.sqrt(2. * np.pi))
    cost_slope = TURN_COST_AT_LIMIT / np.deg2rad(YAW_LIMIT_DEG)
    slack = float(gap * (reward_slope + cost_slope))
    return {
        "yaw_interval_deg": [-YAW_LIMIT_DEG, YAW_LIMIT_DEG],
        "best_quantized_forced_yaw": max(curve, key=lambda row: row["quantized_forced_reward"]),
        "best_quantized_optional_yaw": max(curve, key=lambda row: row["quantized_optional_reward"]),
        "physical_continuous_fixed_forced_oracle_bound_with_angle_slack": min(
            1. - PROBE_COST, max(row["known_family_parameter_forced_reward"] for row in curve) + slack
        ),
        "physical_continuous_fixed_optional_oracle_bound_with_angle_slack": min(
            1. - PROBE_COST, max(row["known_family_parameter_optional_reward"] for row in curve) + slack
        ),
        "angle_lipschitz_slack": slack,
        "curve": curve,
    }


@dataclass(frozen=True)
class BayesPolicy:
    """Frozen I/Q decision tables for a declared population prior."""

    edges: np.ndarray
    menu: np.ndarray
    net_reward_mass: np.ndarray
    decisions: np.ndarray
    second_only_decisions: np.ndarray
    values: dict

    def quantize(self, reading):
        """Convert complex I/Q readings to a flat index, including tail cells."""
        value = np.asarray(reading, dtype=complex)
        if not np.isfinite(value).all():
            raise ValueError("I/Q observations must be finite")
        i = np.searchsorted(self.edges, value.real, side="right")
        j = np.searchsorted(self.edges, value.imag, side="right")
        return i * (len(self.edges) + 1) + j

    def choose(self, z0, allow_stop=True, fixed_yaw=None):
        """Return a chosen yaw in degrees, using NaN for an immediate guess."""
        cells = self.quantize(z0)
        net = self.net_reward_mass[:, cells]
        if fixed_yaw is None:
            indices = _best_actions(net.reshape(len(self.menu), -1), allow_stop).reshape(cells.shape)
        else:
            matches = np.flatnonzero(self.menu == fixed_yaw)
            if len(matches) != 1:
                raise ValueError("fixed_yaw must be in the policy menu")
            choice = int(matches[0])
            indices = np.full(cells.shape, choice, dtype=int)
            if allow_stop:
                indices = np.where(net[choice] > 0, indices, -1)
        yaw = np.where(indices >= 0, self.menu[indices], np.nan)
        return yaw.item() if yaw.ndim == 0 else yaw

    def decode(self, z0, z1, yaw_deg):
        """Predict -1 or +1 after the selected yaw. A stopped decision ties at +1."""
        yaw = np.asarray(yaw_deg, dtype=float)
        observed = np.where(np.isnan(yaw), 0j, z1)
        a, b, yaw = np.broadcast_arrays(self.quantize(z0), self.quantize(observed), yaw)
        if np.any(~np.isnan(yaw) & ~np.isin(yaw, self.menu)):
            raise ValueError("Yaw must be a policy action or NaN for stop")
        result = np.ones(yaw.shape, dtype=np.int8)
        for i, action in enumerate(self.menu):
            here = yaw == action
            result[here] = self.decisions[i, a[here], b[here]]
        return result.item() if result.ndim == 0 else result

    def decode_second(self, z1, yaw_deg):
        """Decode a fixed action's second reading when the first RF was masked."""
        cell, yaw = np.broadcast_arrays(self.quantize(z1), yaw_deg)
        if np.any(~np.isin(yaw, self.menu)):
            raise ValueError("Yaw must be in the policy menu")
        result = np.ones(yaw.shape, dtype=np.int8)
        for i, action in enumerate(self.menu):
            here = yaw == action
            result[here] = self.second_only_decisions[i, cell[here]]
        return result.item() if result.ndim == 0 else result


def build_policy(
    intervals=TRAIN_INTERVALS, sigma=DEFAULT_SIGMA, edges=None, menu=MENU,
    nodes_per_interval=32, continuous_fixed_yaws_deg=None,
):
    """Integrate the prior and exact Gaussian I/Q bins to build a policy.

    The paired latent branches have equal prior probability. Every interval is
    given equal mass internally uniform in the negative direction cosine.
    Sigma is the standard deviation of either I or Q, and edge values are
    finite cut points with implicit infinite tails. The continuous-angle
    option evaluates a declared grid using the same quantized two observations.
    Its known-parameter envelope includes the stated angle interpolation slack
    and uses the selected finite (quadrature) prior.
    """
    if not np.isfinite(sigma) or sigma <= 0.:
        raise ValueError("sigma must be positive")
    s, masses = _priors(intervals, nodes_per_interval)
    edges = np.linspace(-1.5, 1.5, 13) if edges is None else np.asarray(edges, dtype=float)
    if edges.ndim != 1 or not len(edges) or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0.):
        raise ValueError("I/Q edges must be a strictly increasing vector of finite cut points")
    menu = np.asarray(menu, dtype=float)
    if (
        menu.ndim != 1 or not len(menu) or not np.isfinite(menu).all()
        or len(np.unique(menu)) != len(menu) or np.any(abs(menu) > YAW_LIMIT_DEG)
    ):
        raise ValueError("Menu yaws must be unique and within [-20, 20] degrees")
    bound = np.r_[-np.inf, edges, np.inf]
    first_joint = _cell_mass(_reading(s, 0.), sigma, bound).T * masses
    first_mass = first_joint.sum(axis=1)
    if not np.isclose(first_mass.sum(), 1., rtol=0., atol=1e-12):
        raise ValueError("Integrated probability does not sum to one")

    payouts = []
    decisions = []
    second_only_decisions = []
    fixed = []
    for yaw in menu:
        payout, terminal, second_difference, oracle = _action_tables(
            s, masses, first_joint, bound, sigma, yaw, True
        )
        payouts.append(payout)
        decisions.append(terminal)
        second_only_decisions.append(np.where(second_difference >= 0., 1, -1))
        costs = yaw_cost(yaw) * first_mass
        benefit = payout - costs
        second_payoff = float(.5 * np.abs(second_difference).sum())
        combo = lambda chosen: _summarize_choice(chosen, payout[None, :], costs[None, :], first_mass, [yaw])
        fixed.append({
            "yaw_deg": float(yaw),
            "forced": combo(np.zeros(len(first_mass), dtype=int)),
            "optional": combo(np.where(benefit > 0., 0, -1)),
            "second_rf_only_accuracy": .5 * (1. + second_payoff),
            "second_rf_only_reward": second_payoff - float(yaw_cost(yaw)),
            "known_family_parameter_forced_reward": float(masses @ oracle - yaw_cost(yaw)),
            "known_family_parameter_optional_reward": float(masses @ np.maximum(oracle - yaw_cost(yaw), 0.)),
        })
    payouts = np.stack(payouts)
    costs = yaw_cost(menu)[:, None] * first_mass
    net = payouts - costs
    best_forced = max(fixed, key=lambda action: action["forced"]["expected_reward"])
    best_optional = max(fixed, key=lambda action: action["optional"]["expected_reward"])
    forced = _summarize_choice(_best_actions(net, False), payouts, costs, first_mass, menu)
    optional = _summarize_choice(_best_actions(net, True), payouts, costs, first_mass, menu)
    second_only = max(fixed, key=lambda action: action["second_rf_only_reward"])
    values = {
        "intervals": np.asarray(intervals, dtype=float).tolist(),
        "nodes_per_interval": nodes_per_interval,
        "sigma_per_iq_axis": float(sigma),
        "quantizer_edges": edges.tolist(),
        "fixed": fixed,
        "best_fixed_forced": best_forced,
        "best_fixed_optional": best_optional,
        "adaptive_forced": forced,
        "adaptive_optional": optional,
        "adaptive_gain_over_fixed_forced": forced["expected_reward"] - best_forced["forced"]["expected_reward"],
        "adaptive_gain_over_fixed_optional": optional["expected_reward"] - best_optional["optional"]["expected_reward"],
        "first_rf_masked_best_fixed": {
            "yaw_deg": second_only["yaw_deg"], "accuracy": second_only["second_rf_only_accuracy"],
            "forced_reward": second_only["second_rf_only_reward"],
            "optional_reward": max(0., second_only["second_rf_only_reward"]),
        },
        "immediate_accuracy": .5,
        "immediate_reward": 0.,
    }
    if continuous_fixed_yaws_deg is not None:
        yaws = np.asarray(continuous_fixed_yaws_deg, dtype=float)
        if yaws.ndim != 1 or not len(yaws) or not np.isfinite(yaws).all() or np.any(abs(yaws) > YAW_LIMIT_DEG):
            raise ValueError("Continuous fixed scan yaws must be within [-20, 20] degrees")
        values["continuous_fixed_grid"] = _scan_fixed(s, masses, first_joint, first_mass, bound, sigma, yaws)
    return BayesPolicy(edges, menu, net, np.stack(decisions), np.stack(second_only_decisions), values)
