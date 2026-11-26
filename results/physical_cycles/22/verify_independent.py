"""Independently check Round 22 waveforms, episode interface and archived trial scores."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))


def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_protocol():
    expected = (HERE / "protocol.sha256").read_text(encoding="ascii").split()[0]
    assert filehash(HERE / "protocol.md") == expected
    return expected


def folded_direct(iq):
    """Direct projection onto signed sinusoidal bases, then sum each frequency pair."""
    n = np.arange(128)
    window = .5 - .5 * np.cos(2 * np.pi * n / 127)
    frequencies = np.arange(-63, 65)
    coefficients = np.exp(-2j * np.pi * frequencies[:, None] * n / 128)
    energy = np.abs(coefficients @ (iq * window / window.sum()))**2
    return np.bincount(np.abs(frequencies), weights=energy, minlength=65)


def check_fold(env):
    n = np.arange(128)
    rng = np.random.default_rng(178302)
    cases = [np.exp(2j*np.pi*k*n/128) for k in (0, 1, -1, 19, -19, 63, 64)]
    cases.append(rng.normal(size=128) + 1j*rng.normal(size=128))
    deviations = []
    for iq in cases:
        expected = folded_direct(iq)
        got = env.fold_spectrum(iq)
        np.testing.assert_allclose(got, expected, rtol=2e-6, atol=2e-8)
        np.testing.assert_allclose(got, env.fold_spectrum(iq.conj()), rtol=2e-6, atol=2e-8)
        # Integrating all folded bins should recover the Hann-weighted signal energy.
        h = np.hanning(128)
        np.testing.assert_allclose(got.sum(), 128*np.sum(np.abs(iq*h/h.sum())**2), rtol=2e-6)
        deviations.append(float(np.max(np.abs(got - expected))))
    return {"waveforms": len(cases), "max_abs_direct_dft_difference": max(deviations)}


def check_motion(env):
    # Write each target's and clutter's *relative* velocity separately. Unlike the
    # simulator, this does not construct a static signal and shift the entire trace.
    wavelength = 299792458.0/24e9
    t = np.arange(128)/512
    v = np.array([.38, .14, .21, .6])
    theta = np.array([0., 87., 38., 90.])
    p = np.array([1., -1., .75, -1.4])
    cp = np.array([.3, .1, -1.25, .12])
    random = np.random.default_rng(123191)
    noise = .35*(random.normal(size=(4, 128)) + 1j*random.normal(size=(4, 128)))
    largest = 0.
    count = 0
    for amp in (0., 1.3):
        made = env.render_window(v, theta, p, cp, noise, clutter_amplitude=amp)
        for i in range(len(v)):
            th = theta[i]*np.pi/180
            for a, u in enumerate((0., .22*np.cos(th), .22*np.sin(th))):
                for j, sign in enumerate((-1, 1)):
                    target = np.exp(1j*(sign*p[i] + 2*np.pi*2*(sign*v[i]-u)/wavelength*t))
                    clutter = amp*np.exp(1j*(sign*cp[i] + 2*np.pi*2*(-u)/wavelength*t))
                    expected = folded_direct(target + clutter + (noise[i] if sign == 1 else noise[i].conj()))
                    actual = made[i, j, a]
                    np.testing.assert_allclose(actual, expected, rtol=1.5e-6, atol=2e-8)
                    largest = max(largest, float(np.max(np.abs(actual - expected))))
                    count += 1
    # Without noise both relative-frequency observations satisfy the analytic signed inversion.
    for v0 in (-.4, -.13, .13, .4):
        for u in (.22, .12):
            reconstructed = (abs(v0)**2 + u*u - abs(v0-u)**2)/(2*u)
            np.testing.assert_allclose(reconstructed, v0, atol=8e-16)
    return {"independent_spectra": count, "max_abs_difference": largest}


def check_api(env):
    bank = env.generate_bank(77890, 27, "train")
    t0, t1 = bank["first"], bank["second"]
    assert t0.shape == (27, 2, 65) and t1.shape == (27, 2, 3, 65)
    np.testing.assert_array_equal(t0[:, 0], t0[:, 1])
    np.testing.assert_array_equal(t1[:, 0, 0], t1[:, 1, 0])
    assert np.isfinite(t0).all() and np.isfinite(t1).all()
    assert (t0 >= 0).all() and (t1 >= 0).all()
    theta = bank["bearing_deg"]
    np.testing.assert_array_equal(t1[theta == 0, :, 2], t1[theta == 0, :, 0])
    np.testing.assert_array_equal(t1[theta == 90, :, 1], t1[theta == 90, :, 0])
    interface = env.ActiveDopplerEnv(bank, seed=504)
    trials = 0
    for index in (0, 3, 7):
        for sign, label in enumerate(("approach", "recede")):
            for second, action in enumerate(("static", "x", "y")):
                obs = interface.reset(pair=index, sign_index=sign)
                assert set(obs) == {"bearing_deg", "spectrum", "probe"} and obs["probe"] is None
                assert obs["bearing_deg"] == bank["bearing_deg"][index]
                np.testing.assert_array_equal(obs["spectrum"], t0[index, sign])
                obs, reward, done = interface.step(action)
                assert not done and np.isclose(reward, -.08)
                assert set(obs) == {"bearing_deg", "spectrum", "probe"} and obs["probe"] == action
                np.testing.assert_array_equal(obs["spectrum"], t1[index, sign, second])
                obs, reward, done = interface.step(label)
                assert done and reward == 1 and obs is None
                trials += 1
            interface.reset(pair=index, sign_index=sign)
            wrong = "recede" if sign == 0 else "approach"
            obs, reward, done = interface.step(wrong)
            assert done and reward == -1 and obs is None
            trials += 1
    return {"checked_episodes": trials, "mirror_pairs": len(t0)}


def decisions(q0, q1, geom, bank, method):
    values = []
    for i, k in enumerate(geom):
        for sign in (0, 1):
            if method == "static":
                command = 2
            elif method in ("geometry_learned", "physics"):
                command = 3 + k
            elif method in ("fixed_x", "fixed_y", "physics_x", "physics_y"):
                command = 3 if method.endswith("_x") else 4
            else:
                command = np.argmax(q0[k])
            if command < 2:
                values.append((command, command))
                continue
            physical = command - 2
            if method == "sham":
                physical = 0
            elif method == "wrong_axis" and physical:
                physical = 3 - physical
            before = int(bank["first"][i, sign].argmax())
            after = int(bank["second"][i, sign, physical].argmax())
            if method in ("physics", "physics_x", "physics_y"):
                theta = np.deg2rad(bank["bearing_deg"][i])
                axis = np.cos(theta) if command == 3 else np.sin(theta)
                projection_bins = 2*.22*axis/(299792458./24e9)/4.
                # Direction candidates correspond to the initial speed magnitude,
                # combined with the known signed platform velocity.
                residuals = [abs(after - abs(v-projection_bins)) for v in (-before, before)]
                guess = int(residuals[1] < residuals[0]-2.5e-11)
            else:
                offset = 0 if method == "masked_rf" else after-before
                group = 0 if offset <= -3 else 1 if offset < 0 else 2 if offset == 0 else 3 if offset < 3 else 4
                guess = np.argmax(q1[k, command-2, group])
            values.append((guess, command))
    return np.array(values).reshape(len(geom), 2, 2)


def bootstrap_weights():
    rng = np.random.default_rng(22400)
    si = rng.integers(5, size=(10000, 5))
    bi = rng.integers(32, size=(10000, 32))
    return (np.column_stack([(si == i).sum(axis=1)/5 for i in range(5)]),
            np.column_stack([(bi == i).sum(axis=1)/32 for i in range(32)]))


def metric_cells(guesses, first, geom):
    # Reduce pair member and pair dimensions first. Seed and batch remain separate.
    correct = guesses == [0, 1]
    probe = first >= 2
    near = first == (3 + geom[None, :, :, None])
    return {name: values.mean(axis=(-1, -2)) for name, values in
            (("accuracy", correct), ("return", correct*2-1-.08*probe),
             ("probe_rate", probe), ("near_axis_rate", near))}


def compare_number(actual, expected, statistics):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=1e-12)
    statistics["values"] += actual.size
    statistics["max_absolute_difference"] = max(statistics["max_absolute_difference"],
                                               float(np.max(np.abs(actual - expected))))


def bootstrap(matrix, weights):
    sw, bw = weights
    # Multiplicities encode the same Cartesian product as explicit resampling.
    return np.sum((sw @ matrix) * bw, axis=1)


def compare_estimate(record, matrix, weights, statistics, replicates=None):
    sims = bootstrap(matrix, weights) if replicates is None else replicates
    compare_number(record["mean"], matrix.mean(), statistics)
    compare_number(record["ci95"], np.percentile(sims, [2.5, 97.5]), statistics)


def check_policy_counts(artifact):
    q0, q1 = artifact["initial_q"], artifact["terminal_q"]
    n0, n1 = artifact["initial_n"], artifact["terminal_n"]
    assert q0.shape == n0.shape == (5, 2, 5)
    assert q1.shape == n1.shape == (5, 2, 3, 5, 2)
    assert np.issubdtype(n0.dtype, np.integer) and np.issubdtype(n1.dtype, np.integer)
    assert np.all(n0 >= 0) and np.all(n1 >= 0)
    np.testing.assert_array_equal(n0.sum(axis=(1, 2)), np.full(5, 16000))
    np.testing.assert_array_equal(n1.sum(axis=(-1, -2)), n0[..., 2:])
    # Every empirical terminal return is a ±1 reward. Multiplying the table mean
    # by its count gives a sum of equally many positive/negative signed decisions.
    for v, count in ((q1, n1), (q0[..., :2], n0[..., :2]), (q0[..., 2:]+.08, n0[..., 2:])):
        successes = (v+1)*count/2
        np.testing.assert_allclose(successes, np.rint(successes), rtol=0, atol=2e-9)
        assert np.all(np.rint(successes) >= 0) and np.all(np.rint(successes) <= count)
    return {"episodes_per_seed": n0.sum(axis=(1, 2)).tolist(),
            "second_measurements_per_seed": n1.sum(axis=(1, 2, 3, 4)).tolist()}


def archive_scores(methods, first, guesses, geom, recorded, weights, statistics):
    rows = {}
    for idx, method in enumerate(methods):
        values = metric_cells(guesses[idx], first[idx], geom)
        rows[method] = {}
        for key, matrix in values.items():
            replicates = bootstrap(matrix, weights)
            field = recorded["methods"][method][key]
            compare_estimate(field, matrix, weights, statistics, replicates)
            rows[method][key] = (matrix.mean(), replicates)
    for key in ("accuracy", "return"):
        a, sa = rows["active"][key]
        for contrast, record in recorded["contrasts"][key].items():
            name = contrast.removeprefix("active_vs_")
            if name in ("best_fixed", "best_fixed_physics"):
                names = ("fixed_x", "fixed_y") if name == "best_fixed" else ("physics_x", "physics_y")
                v = max(rows[names[0]][key][0], rows[names[1]][key][0])
                sv = np.maximum(rows[names[0]][key][1], rows[names[1]][key][1])
            else:
                v, sv = rows[name][key]
            compare_number(record["mean"], a-v, statistics)
            compare_number(record["ci95"], np.percentile(sa-sv, [2.5, 97.5]), statistics)
    _, lower = rows["active"]["accuracy"]
    info = np.quantile(lower, .025) > .5
    for method in ("static", "masked_rf", "sham"):
        info = info and np.quantile(lower - rows[method]["accuracy"][1], .025) > 0
    axis = info
    for key in ("accuracy", "return"):
        v = np.maximum(rows["fixed_x"][key][1], rows["fixed_y"][key][1])
        axis = axis and np.quantile(rows["active"][key][1]-v, .025) > 0
    assert bool(info) == recorded["uses_active_rf"] and bool(axis) == recorded["adaptive_axis_gain"]
    check_seeds = (guesses[methods.index("active")] == np.arange(2)).mean(axis=(1, 2, 3))
    compare_number(recorded["active_accuracy_by_seed"], check_seeds, statistics)
    for method in ("static", "masked_rf", "sham"):
        idx = methods.index(method)
        np.testing.assert_array_equal(guesses[idx, ..., 0], guesses[idx, ..., 1])
        assert rows[method]["accuracy"][0] == .5
    return {"learned_accuracy": rows["active"]["accuracy"][0], "active_information_gate": bool(info),
            "adaptive_axis_gate": bool(axis)}


def check_trials(env, policy, results):
    with np.load(HERE/"trials.npz", allow_pickle=False) as archive:
        names, methods = archive["panels"].tolist(), archive["methods"].tolist()
        guesses, first, geometry = archive["guess"], archive["first_action"], archive["geometry"]
    assert names == ["matched", "shift", "clutter"]
    assert set(methods) == {"active", "static", "masked_rf", "sham", "fixed_x", "fixed_y", "geometry_learned",
                            "physics", "wrong_axis", "physics_x", "physics_y"}
    assert guesses.shape == first.shape == (3, len(methods), 5, 32, 128, 2)
    assert geometry.shape == (3, 32, 128)
    metrics = {"values": 0, "max_absolute_difference": 0.0}
    output = {}
    shift_conditions = {}
    weights = bootstrap_weights()
    for i, panel in enumerate(names):
        chunk = results["panels"][panel]
        output[panel] = archive_scores(methods, first[i], guesses[i], geometry[i], chunk, weights, metrics)
        for batch in range(32):
            seed = (222000 if panel == "matched" else 223000)+batch
            bank = env.generate_bank(seed, 128, panel)
            geom = (bank["bearing_deg"] > 45).astype(int)
            np.testing.assert_array_equal(geom, geometry[i, batch])
            np.testing.assert_array_equal(bank["first"][:, 0], bank["first"][:, 1])
            np.testing.assert_array_equal(bank["second"][:, 0, 0], bank["second"][:, 1, 0])
            if panel == "matched":
                assert set(bank["bearing_deg"]) <= {0., 90.}
                assert np.all((bank["speed_mps"] >= .26) & (bank["speed_mps"] < .85))
                assert np.all((bank["snr_db"] >= -9) & (bank["snr_db"] < 3))
            else:
                angles = np.minimum(bank["bearing_deg"], 90-bank["bearing_deg"])
                assert np.all((angles >= 4) & (angles <= 18))
                assert np.all((bank["speed_mps"] >= .12) & (bank["speed_mps"] < .25))
                assert np.all((bank["snr_db"] >= -11) & (bank["snr_db"] < -4))
                conditions = np.column_stack([bank[field] for field in ("bearing_deg", "speed_mps", "snr_db")])
                if panel == "shift":
                    shift_conditions[batch] = conditions
                else:
                    np.testing.assert_array_equal(conditions, shift_conditions[batch])
            for k, (q0, q1) in enumerate(zip(policy["initial_q"], policy["terminal_q"])):
                for j, method in enumerate(methods):
                    decoded = decisions(q0, q1, geom, bank, method)
                    np.testing.assert_array_equal(decoded[..., 0], guesses[i, j, k, batch],
                                                  err_msg=f"direction {panel}, batch {batch}, seed {k}, {method}")
                    np.testing.assert_array_equal(decoded[..., 1], first[i, j, k, batch])
    return {"decisions_reconstructed": guesses.size, "first_actions_reconstructed": first.size,
            "score_and_interval_checks": metrics, "panels": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    protocol_hash = check_protocol()
    from rfread import active_doppler_env as env
    result = json.loads((HERE/"results.json").read_text(encoding="utf8"))
    with np.load(HERE/"policies.npz", allow_pickle=False) as archive:
        policies = dict(archive)
    assert policies["protocol_sha256"].item() == result["protocol_sha256"] == protocol_hash
    assert policies["training_seeds"].tolist() == list(range(2201, 2206))
    assert result["trials_sha256"] == filehash(HERE/"trials.npz")
    assert result["policies_sha256"] == filehash(HERE/"policies.npz")
    addendum = filehash(HERE/"controls_addendum.md")
    assert addendum == result["controls_addendum_sha256"]
    assert addendum == (HERE/"controls_addendum.sha256").read_text().strip().split()[0]
    summary = {"sha256": {"protocol": protocol_hash, "controls_addendum": addendum,
                          "trials": result["trials_sha256"], "policies": result["policies_sha256"],
                          "results": filehash(HERE/"results.json")},
               "direct_dft": check_fold(env), "physical_signals": check_motion(env), "interaction": check_api(env),
               "reward_counts": check_policy_counts(policies), "trial_scores": check_trials(env, policies, result)}
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
