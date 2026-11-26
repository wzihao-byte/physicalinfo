"""Independently recover the untemplated common-mode experiment from spectra."""

import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
ROUNDS = HERE.parent
# These already independent helpers use SVD, augmented least-squares, and raw cached spectra.
R18 = runpy.run_path(str(ROUNDS / "18" / "verify_independent.py"))
read = R18["read"]
fit = R18["fit"]
trace_hz = R18["trace_hz"]
take = R18["take"]
keys = R18["keys"]
groups_for = R18["groups_for"]
Comparison = R18["Comparison"]
PAIR = ("subject", "position", "orientation")
METHODS = ("raw", "scaled", "fitted", "common", "full")
REPORT_NAMES = {"raw_mean": "raw", "scaled_mean": "scaled", "fitted_mean": "fitted", "projected": "common"}
DRAWS = 20000


def source_weights(source, band, model):
    table, operators = model
    residual = trace_hz(source, band) - np.stack([table[k] for k in keys(source, PAIR[1:])])
    scale = residual.reshape(-1, 6).std(axis=0)
    standardized = residual / scale
    variants = []
    for opened, held, full, _ in operators:
        q = standardized[:, :, opened].mean(axis=2).ravel()
        y = residual[:, :, held].reshape(-1, 3)
        least_squares = np.linalg.lstsq(q[:, None], y, rcond=None)[0][0]
        variants.append((opened, held, full, least_squares))
    return scale, variants


def outcomes(data, band, scale, variants, repetitions):
    trace = trace_hz(data, band)
    swap = np.empty(len(trace), dtype=int)
    for group in groups_for(data, PAIR).values():
        np.testing.assert_array_equal(data["repetition"][group], repetitions)
        swap[group] = group[::-1]
    losses, parts = {}, {}
    for opened, held, full, coefficient in variants:
        truth = trace[:, :, held]

        def predict(signals):
            x = signals[:, :, opened]
            q = (x / scale[opened]).mean(axis=-1, keepdims=True)
            return {"raw": np.broadcast_to(x.mean(axis=-1, keepdims=True), truth.shape),
                    "scaled": q * scale[held],
                    "fitted": q * coefficient,
                    "common": (q * scale[opened]) @ full.T,
                    "full": x @ full.T}

        estimates = predict(trace)
        mask = trace.copy()
        mask[:, :, held] = np.nan
        sentinel = predict(mask)
        layout = {"zero": truth**2}
        for name, value in estimates.items():
            np.testing.assert_array_equal(value, sentinel[name])
            np.testing.assert_allclose(value.mean(axis=1), 0, atol=1e-11)
            layout[name] = (truth - value)**2
            layout[name + "_swap"] = (truth - value[swap])**2
            layout[name + "_shift"] = (truth - np.roll(value, 2, axis=1))**2
            energy = value**2
            alignment = 2 * truth * value
            np.testing.assert_allclose(layout["zero"] - layout[name], alignment - energy, atol=1e-11)
            parts.setdefault(name + "_energy", []).append(energy)
            parts.setdefault(name + "_alignment", []).append(alignment)
        contrast = estimates["full"] - estimates["common"]
        energy = contrast**2
        link_difference = 2 * (truth - estimates["common"]) * contrast
        np.testing.assert_allclose(layout["common"] - layout["full"], link_difference - energy, atol=1e-11)
        parts.setdefault("difference_energy", []).append(energy)
        parts.setdefault("difference_alignment", []).append(link_difference)
        for name, array in layout.items():
            losses.setdefault(name, []).append(array)
    return ({k: np.stack(v, axis=1) for k, v in losses.items()},
            {k: np.stack(v, axis=1) for k, v in parts.items()})


def resampling(data, seed):
    rng = np.random.default_rng(seed)
    grouped = groups_for(data, PAIR)
    return {str(u): (rows, rng.integers(len(rows), size=(DRAWS, len(rows))))
            for u in np.unique(data["subject"])
            for rows in [np.asarray([grouped[k] for k in sorted(grouped) if k[0] == u])]}


def evaluate(data, errors, energy_align, seed):
    plan = resampling(data, seed)
    people = tuple(plan)

    def pack(value):
        per_condition = [value[row].mean(axis=1) for row, _ in plan.values()]
        by_person = {p: float(v.mean()) for p, v in zip(people, per_condition)}
        samples = np.stack([v[idx].mean(axis=1) for v, (_, idx) in zip(per_condition, plan.values())])
        return describe(by_person, samples), samples

    mse = {name: x.mean(axis=(1, 2, 3)) for name, x in errors.items()}
    worst = {name: np.sqrt(x.mean(axis=2)).max(axis=2).mean(axis=1) for name, x in errors.items()}
    losses = {kind: {k: pack(v)[0] for k, v in family.items()}
              for kind, family in (("mse", mse), ("worst", worst))}
    vectors = {f"{name}_vs_{control}": mse[base] - mse[name]
               for name in METHODS for control, base in
               (("zero", "zero"), ("swap", name + "_swap"), ("shift", name + "_shift"))}
    vectors.update({f"worst_{name}_vs_zero": worst["zero"] - worst[name] for name in METHODS})
    vectors.update({f"full_vs_{ref}": mse[ref] - mse["full"]
                    for ref in ("raw", "scaled", "fitted", "common")})
    for method in (*METHODS, "zero"):
        vectors["mse_" + method] = mse[method]
        vectors["worst_" + method] = worst[method]
    vectors.update({name: values.mean(axis=(1, 2, 3)) for name, values in energy_align.items()})
    estimates, samples = {}, {}
    for key, val in vectors.items():
        estimates[key], samples[key] = pack(val)

    layouts = {}
    for method in METHODS:
        gain = errors["zero"] - errors[method]
        rows = [gain[index].mean(axis=(0, 1, 3)) for index, _ in plan.values()]
        layouts[method] = np.mean(rows, axis=0)
    directional = estimates["full_vs_fitted"]
    full_pass = (directional["conditional_ci95"][0] > 0 and min(directional["by_person"].values()) > 0
                 and all(estimates[key]["conditional_ci95"][0] > 0 for key in ("full_vs_zero", "full_vs_swap")))
    common_pass = all(estimates[key]["conditional_ci95"][0] > 0 and min(estimates[key]["by_person"].values()) > 0
                      for key in ("fitted_vs_zero", "fitted_vs_swap", "worst_fitted_vs_zero"))
    return {"events": data["event_id"].tolist(),
            "events_by_person": {p: int(len(v[0]) * 2) for p, v in plan.items()},
            "metrics": losses, "estimates": estimates,
            "layouts": layouts, "full_pass": full_pass, "common_pass": common_pass}, samples


def describe(by_person, samples):
    return {"estimate": float(np.mean(list(by_person.values()))),
            "conditional_ci95": np.quantile(samples.mean(axis=0), [.025, .975]).tolist(),
            "by_person": by_person,
            "by_person_ci95": dict(zip(by_person, np.quantile(samples, [.025, .975], axis=1).T.tolist()))}


def paired_change(before, after, metric):
    old, old_draws = before
    new, new_draws = after
    left, right = (d["estimates"][metric]["by_person"] for d in (old, new))
    assert left.keys() == right.keys()
    return describe({p: right[p] - left[p] for p in left}, new_draws[metric] - old_draws[metric])


def count_and_match():
    old = read(ROUNDS / "18" / "room3drawo.npz", 4, (7, 8, 9))
    new = read(HERE / "room3_repeat34.npz", 4, (7, 8, 9))
    assert len(old["subject"]) == 58 and len(new["subject"]) == 60
    assert not set(old["event_id"]) & set(new["event_id"])
    common = sorted(set(keys(old, PAIR)) & set(keys(new, PAIR)))
    paired = [take(d, np.array([k in common for k in keys(d, PAIR)])) for d in (old, new)]
    assert len(common) == 29
    assert keys(paired[0], PAIR) == keys(paired[1], PAIR)
    return old, new, common, paired


def recompute(frozen):
    parts = [read(p, 5) for p in R18["SOURCE"]]
    source = {k: np.concatenate(tuple(p[k] for p in parts)) for k in parts[0]}
    assert len(source["subject"]) == 188
    old, new, common, matched = count_and_match()
    result = {}
    for band in (60, 45):
        from_cache = fit(source, band)
        scale, variants = source_weights(source, band, from_cache)
        coefficients = np.stack([x[-1] for x in variants])
        check = Comparison()
        check.fit(from_cache, source, frozen[str(band)]["source_state"])
        cohorts = {}
        for tag, data, seed, repetitions in (
            ("old", old, 1901, (1, 2)), ("new", new, 1902, (3, 4)),
            ("old_matched", matched[0], 1903, (1, 2)), ("new_matched", matched[1], 1903, (3, 4)),
        ):
            error, energy = outcomes(data, band, scale, variants, repetitions)
            cohorts[tag] = evaluate(data, error, energy, seed)
        result[str(band)] = (source["event_id"].tolist(), scale, coefficients, common, cohorts, check)
    return result


def independent_metric(report_name):
    key = report_name.replace("twice_alignment", "alignment").replace("contrast_", "difference_")
    for name, abbreviation in REPORT_NAMES.items():
        key = key.replace(name, abbreviation)
    return key


def compare_stat(check, expected, report, key):
    check.check(expected["estimate"], report["estimate"], key)
    check.check(expected["conditional_ci95"], report["conditional_ci95"], key + "/interval")
    assert expected["by_person"].keys() == report["by_person"].keys()
    for person in expected["by_person"]:
        check.check(expected["by_person"][person], report["by_person"][person], key + "/user" + person)
        check.check(expected["by_person_ci95"][person], report["by_person_ci95"][person],
                    key + "/user" + person + "/interval")


def compare_split(check, independent, actual):
    assert independent["events"] == actual["event_ids"]
    assert len(independent["events"]) == actual["events"]
    assert independent["events_by_person"] == actual["events_by_person"]
    for name, number in actual["rmse_hz"].items():
        alias = REPORT_NAMES.get(name, name)
        check.check(np.sqrt(independent["metrics"]["mse"][alias]["estimate"]), number, name + "/rmse")
        check.check(independent["metrics"]["worst"][alias]["estimate"], actual["worst_rmse_hz"][name],
                    name + "/worst")
    assert set(independent["estimates"]) == {independent_metric(key) for key in actual["metrics"]}
    for name, reference in actual["metrics"].items():
        compare_stat(check, independent["estimates"][independent_metric(name)], reference, name)

    expected = independent["layouts"]["full"] - independent["layouts"]["fitted"]
    observed = actual["by_layout"]
    assert len(observed) == len(R18["THREE_OPEN"])
    for opened, entry in zip(R18["THREE_OPEN"], observed):
        assert entry["open_rx"] == (opened + 1).tolist()
        assert entry["held_rx"] == np.setdiff1d(np.arange(1, 7), opened + 1).tolist()
    check.check(expected, [row["full_vs_fitted_mean_by_hidden_hz2"] for row in observed], "layout gains")
    assert actual["gates"] == {"beyond_common": independent["full_pass"], "common_signal": independent["common_pass"]}


def main():
    report = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    for name in ("protocol", "observations_protocol"):
        checksum = hashlib.sha256((HERE / f"{name}.md").read_bytes()).hexdigest()
        assert checksum == (HERE / f"{name}.sha256").read_text(encoding="ascii").split()[0]
        assert checksum == report[name + "_sha256"]
    snapshot = R18["FROZEN"]
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == R18["FROZEN_SHA256"]
    assert R18["FROZEN_SHA256"] == report["frozen_snapshot_sha256"]
    frozen = json.loads(snapshot.read_text(encoding="utf-8"))["bands"]

    total = 0
    largest = 0.0
    for band, (source_ids, scale, coefficients, shared, cohorts, check) in recompute(frozen).items():
        official = report["bands"][band]
        source = official["source_model"]
        assert source_ids == source["source_ids"]
        check.check(scale, source["source_sd_hz"], "source receiver scales")
        check.check(coefficients, [row["common_beta_hz"] for row in source["layouts"]], "common coefficients")
        for fitted, old in zip(source["layouts"], frozen[band]["source_state"]["layouts"]):
            assert all(fitted[key] == old[key] for key in old)
        for split in ("old", "new"):
            compare_split(check, cohorts[split][0], official[split])
        matched = official["matched_change"]
        np.testing.assert_array_equal(shared, matched["conditions"])
        assert matched["events_per_batch"] == len(cohorts["old_matched"][0]["events"])
        assert matched["events_per_batch"] == len(cohorts["new_matched"][0]["events"])
        for name, record in matched["metrics"].items():
            expected = paired_change(cohorts["old_matched"], cohorts["new_matched"], independent_metric(name))
            compare_stat(check, expected, record, name + "/matched")
        old_count, new_count = (official[s]["events"] for s in ("old", "new"))
        print(f"{band} Hz: {old_count} old and {new_count} new events, 20 layouts, 29 matched conditions, both gates verified")
        total += check.count
        largest = max(largest, check.largest_error)
    print(f"{total:,} numeric elements verified. Maximum absolute difference {largest:.3g}.")


if __name__ == "__main__":
    main()
