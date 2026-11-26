"""Compare matched Widar sessions for the same person with a fixed source model."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .widar_confirmation import EVENT_FIELDS, RESULTS, SHARED_FIELDS
from .widar_gain_audit import terms, verify_unseen_receiver
from .widar_holdout import geometry, matching_template, normalize, paired_cohort
from .widar_moments import STABILITY, quadratic_rows, sqrt_width
from .widar_observations import BRIDGE_ROOM
from .widar_shrinkage import components


ROUND = RESULTS / "11"
KEYS = ("gesture", "position", "orientation", "repetition")
SESSIONS = tuple(BRIDGE_ROOM)
SOURCE_SUBJECTS = {1, 2, 4, 6}
TEST_SUBJECT = 3
GEOMETRY_WEIGHT = 0.1
BOOTSTRAP_DRAWS = 5000
METHOD_PAIRS = (
    ("ridge", "blend"),
    ("mean_geometry_blend", "blend"),
    ("wrong_blend", "blend"),
    ("trace_blend", "blend"),
    ("blend_swap", "blend"),
    ("template", "ridge"),
)


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locked_protocol(protocol, digest_path):
    actual = hash_file(protocol)
    expected = digest_path.read_text(encoding="ascii").strip()
    if actual != expected:
        raise ValueError(f"Bridge protocol changed after it was locked: {protocol}")
    return actual


def load_source(paths):
    source = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            order, _, _ = paired_cohort(data)
            keep = order[data["subject"][order] != TEST_SUBJECT]
            for name in EVENT_FIELDS:
                source[name] = np.concatenate((source[name], data[name][keep])) if name in source else data[name][keep]
            for name in SHARED_FIELDS:
                if name in source:
                    np.testing.assert_array_equal(source[name], data[name], err_msg=name)
                else:
                    source[name] = data[name]
    if set(source["subject"].tolist()) != SOURCE_SUBJECTS:
        raise ValueError("Unexpected source subject membership")
    if len(set(source["event_id"].tolist())) != len(source["subject"]):
        raise ValueError("Source events overlap")
    return source


def load_bridge(path, source):
    with np.load(path, allow_pickle=False) as cache:
        for name in SHARED_FIELDS:
            np.testing.assert_array_equal(cache[name], source[name], err_msg=name)
        test = {name: cache[name] for name in (*EVENT_FIELDS, "room")}
    if set(test["subject"].tolist()) != {TEST_SUBJECT}:
        raise ValueError("Bridge recordings must all come from user3")
    if set(test["session"].tolist()) != set(SESSIONS):
        raise ValueError("Unexpected bridge dates")
    if any(not np.all(test["room"][test["session"] == date] == room) for date, room in BRIDGE_ROOM.items()):
        raise ValueError("Unexpected bridge room metadata")
    return test


def matched_support(bridge, max_repetition):
    """Use identical full-link repeated conditions across the three separate sessions."""
    well_formed = bridge["valid"].all(axis=(1, 2))
    keys = list(zip(*(bridge[name].tolist() for name in KEYS)))
    valid_keys, counts = {}, {}
    for date in SESSIONS:
        rows = np.flatnonzero((bridge["session"] == date) & (bridge["repetition"] <= max_repetition))
        mapping = {keys[row]: row for row in rows if well_formed[row]}
        if len(mapping) != well_formed[rows].sum():
            raise ValueError(f"Duplicate valid recording key for {date}")
        valid_keys[date] = mapping
        counts[date] = {"file_complete_events": len(rows), "valid_events": len(mapping)}

    shared = set.intersection(*(set(mapping) for mapping in valid_keys.values()))
    grouped = {}
    for key in sorted(shared):
        grouped.setdefault(key[:3], []).append(key)
    retained = {condition: reps for condition, reps in grouped.items() if len(reps) >= 2}
    if not retained:
        raise ValueError("No condition has two complete matched repetitions")

    selected = []
    exchanged = []
    records = []
    clusters = []
    condition_coverage = {}
    for condition in sorted({key[:3] for key in keys}):
        matched = retained.get(condition, [])
        condition_coverage["-".join(map(str, condition))] = {
            date: sorted(key[-1] for key in valid_keys[date] if key[:3] == condition)
            for date in SESSIONS
        }
        condition_coverage["-".join(map(str, condition))]["paired_repetitions"] = [key[-1] for key in matched]
    for cluster, (condition, reps) in enumerate(retained.items()):
        as_columns = np.array([[valid_keys[date][key] for key in reps] for date in SESSIONS])
        selected.append(as_columns)
        exchanged.append(np.roll(as_columns, 1, axis=1))
        records.extend(reps)
        clusters.extend([cluster] * len(reps))
    return (
        np.concatenate(selected, axis=1),
        np.concatenate(exchanged, axis=1),
        np.array(clusters),
        counts,
        condition_coverage,
        records,
    )


def geometric_decomposition(directions, rms, baseline, test):
    """Separate the trace and trace-free parts of the fitted residual second moment."""
    delta = rms[test] ** 2 - baseline[test] ** 2
    trace, trace_free = [], []
    for hidden in range(6):
        others = np.delete(np.arange(6), hidden)
        seen = quadratic_rows(directions[:, others])
        gram = seen.swapaxes(1, 2) @ seen
        inverse = np.linalg.solve(gram + STABILITY * np.eye(3), seen.swapaxes(1, 2))
        xx, xy, yy = np.moveaxis(inverse @ delta[:, others], 1, 0)
        trace_half = (xx + yy) / 2
        hidden_direction = quadratic_rows(directions[:, hidden])
        q_trace_free = np.stack((xx - trace_half, xy, yy - trace_half), axis=1)
        trace.append(trace_half * (hidden_direction[:, 0] + hidden_direction[:, 2])[:, None])
        trace_free.append(np.einsum("nq,nqt->nt", hidden_direction, q_trace_free))
    return np.stack(trace, axis=1), np.stack(trace_free, axis=1)


def resampled_mean(values, clusters, draws):
    weights = np.bincount(clusters)
    cluster_counts = np.bincount(clusters, weights=values, minlength=len(weights))
    return cluster_counts[draws].sum(axis=1) / weights[draws].sum(axis=1)


def difference(values, clusters, draws):
    return {
        "gain_hz2": float(values.mean()),
        "ci95_hz2": np.quantile(resampled_mean(values, clusters, draws), [0.025, 0.975]).tolist(),
    }


def compare_sessions(gains, clusters, draws):
    names = (
        ("same_room_later_minus_earlier", 1, 0),
        ("new_room_minus_earlier", 2, 0),
        ("new_room_minus_recent_same_room", 2, 1),
    )
    result = {name: difference(gains[test] - gains[base], clusters, draws) for name, test, base in names}
    cross = gains[2] - gains[0]
    within = gains[1] - gains[0]
    absolute_difference = np.abs(resampled_mean(cross, clusters, draws)) - np.abs(
        resampled_mean(within, clusters, draws)
    )
    result["cross_room_minus_same_room_absolute_change"] = {
        "gain_hz2": float(abs(cross.mean()) - abs(within.mean())),
        "ci95_hz2": np.quantile(absolute_difference, [0.025, 0.975]).tolist(),
    }
    return result


def grouped_predictions(source, bridge, support, max_hz):
    selected, exchanged, clusters, _, _, _ = support
    selected_flat = selected.ravel()
    if len(set(selected_flat.tolist())) != len(selected_flat):
        raise ValueError("Actual observations are shared across sessions")
    train = np.arange(len(source["subject"]))
    test = np.arange(len(train), len(train) + len(selected_flat))
    data = {
        name: np.concatenate((source[name], bridge[name][selected_flat]))
        for name in EVENT_FIELDS
    } | {name: source[name] for name in SHARED_FIELDS}
    row_by_source = {i: j for i, j in zip(selected_flat, test)}
    exchange = np.zeros(len(data["subject"]), dtype=int)
    exchange[test] = [row_by_source[i] for i in exchanged.ravel()]
    if not np.all(data["session"][test] == data["session"][exchange[test]]):
        raise ValueError("Exchange crosses separate dates")
    if np.any(test == exchange[test]):
        raise ValueError("Unmatched event exchange")

    freq = data["freq_hz"].astype(np.float64)
    retained = np.abs(freq) <= max_hz
    rms = sqrt_width(normalize(data["power"][..., retained].astype(np.float64)) @ freq[retained]**2)
    dirs = geometry(data, test)
    models = components(data, rms, train, test, dirs, exchange)
    verify_unseen_receiver(data, rms, train, test, exchange, models)
    labels = np.column_stack([data[key] for key in KEYS[:-1]])
    baseline = matching_template(rms, labels, train, np.arange(len(rms)))
    projection_trace, projection_direction = geometric_decomposition(dirs, rms, baseline, test)
    reconstructed = sqrt_width(baseline[test]**2 + projection_trace + projection_direction)
    np.testing.assert_allclose(reconstructed, models["anisotropic"], atol=2e-10)
    trace_width = sqrt_width(baseline[test] ** 2 + projection_trace)
    mixes = {
        "blend": ("ridge", "anisotropic"),
        "blend_swap": ("ridge_swap", "anisotropic_swap"),
        "wrong_blend": ("ridge", "anisotropic_wrong"),
        "mean_geometry_blend": ("ridge", "isotropic"),
    }
    for name, (base, correction) in mixes.items():
        models[name] = (1 - GEOMETRY_WEIGHT) * models[base] + GEOMETRY_WEIGHT * models[correction]
    models["trace_blend"] = (1 - GEOMETRY_WEIGHT) * models["ridge"] + GEOMETRY_WEIGHT * trace_width
    loss = {name: (guess - rms[test]).reshape(len(SESSIONS), len(clusters), 6, -1) ** 2
            for name, guess in models.items()}
    shape = (len(SESSIONS), len(clusters), 6, -1)
    gain_terms = terms(dict(models, full_blend=models["blend"]), rms[test], GEOMETRY_WEIGHT)
    return loss, projection_trace.reshape(shape), projection_direction.reshape(shape), gain_terms.reshape(*shape, 3)


def summarize(source, bridge, support, max_hz):
    loss, projected_trace, projected_direction, gain_terms = grouped_predictions(source, bridge, support, max_hz)
    selected, _, clusters, _, _, _ = support
    seed = np.random.default_rng(911)
    n_groups = len(np.unique(clusters))
    draws = seed.integers(n_groups, size=(BOOTSTRAP_DRAWS, n_groups))
    output = {}
    gains = {f"{model}_vs_{reference}": (loss[reference] - loss[model]).mean(axis=(2, 3))
             for reference, model in METHOD_PAIRS}
    # This descriptive check was added after the R10 results and before bridge scoring.
    align = 2 * GEOMETRY_WEIGHT * gain_terms[..., 1].mean(axis=(2, 3))
    penalty = GEOMETRY_WEIGHT**2 * gain_terms[..., 2].mean(axis=(2, 3))
    np.testing.assert_allclose(align - penalty, gains["blend_vs_ridge"], atol=1e-10)
    for i, date in enumerate(SESSIONS):
        directional = loss["trace_blend"][i] - loss["blend"][i]
        total_gain = loss["ridge"][i] - loss["blend"][i]
        output[date] = {
            "room": BRIDGE_ROOM[date],
            "matched_events": len(selected[i]),
            "rmse_hz": {name: float(np.sqrt(scores[i].mean())) for name, scores in loss.items()},
            "comparisons": {name: difference(values[i], clusters, draws) for name, values in gains.items()},
            "trace_projection_rms_hz2_by_receiver": np.sqrt((projected_trace[i] ** 2).mean((0, 2))).tolist(),
            "trace_free_projection_rms_hz2_by_receiver": np.sqrt((projected_direction[i] ** 2).mean((0, 2))).tolist(),
            "trace_free_gain_hz2_by_receiver": directional.mean(axis=(0, 2)).tolist(),
            "blend_gain_hz2_by_receiver": total_gain.mean(axis=(0, 2)).tolist(),
            "r10_descriptive_error_decomposition": {
                "alignment": difference(align[i], clusters, draws),
                "magnitude_penalty": difference(penalty[i], clusters, draws),
            },
        }
    return {
        "sessions": output,
        "gain_displacement": {
            name: compare_sessions(values, clusters, draws) for name, values in gains.items()
        },
        "r10_descriptive_error_displacement": {
            "alignment": compare_sessions(align, clusters, draws),
            "magnitude_penalty": compare_sessions(penalty, clusters, draws),
        },
    }


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs=2, default=(RESULTS / "06" / "observations.npz",
                                                               RESULTS / "07" / "confirmation.npz"))
    parser.add_argument("--bridge", type=Path, default=ROUND / "bridge.npz")
    parser.add_argument("--protocol", type=Path, default=ROUND / "protocol.md")
    parser.add_argument("--digest", type=Path, default=ROUND / "protocol.sha256")
    parser.add_argument("--out", type=Path, default=ROUND / "results.json")
    args = parser.parse_args()

    protocol_hash = locked_protocol(args.protocol, args.digest)
    source = load_source(args.train)
    bridge = load_bridge(args.bridge, source)
    result = {
        "protocol_sha256": protocol_hash,
        "code_sha256": hash_file(here / "widar_bridge.py"),
        "fixed_anisotropic_weight": GEOMETRY_WEIGHT,
        "training_events": len(source["subject"]),
        "source_counts_by_subject": {str(s): int((source["subject"] == s).sum()) for s in sorted(SOURCE_SUBJECTS)},
        "source_files": {str(path): hash_file(path) for path in args.train},
        "source_ids": source["event_id"].tolist(),
        "bridge_file_sha256": hash_file(args.bridge),
        "test_subject": TEST_SUBJECT,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "held_receiver_perturbation_verified": True,
        "nominal_geometry_only": True,
        "conditions": {},
    }
    for max_repetition in (5, 2):
        support = matched_support(bridge, max_repetition)
        selected, _, clusters, coverage, by_condition, records = support
        result["conditions"][str(max_repetition)] = {
            "support_by_session": coverage,
            "support_by_condition": by_condition,
            "common_keys": records,
            "common_groups": len(np.unique(clusters)),
            "common_events_per_session": len(clusters),
            "event_ids_by_session": {date: bridge["event_id"][selected[i]].tolist()
                                     for i, date in enumerate(SESSIONS)},
            "passbands": {str(hz): summarize(source, bridge, support, hz) for hz in (60, 45)},
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Bridge evaluated on {result['training_events']} source events and "
          f"{result['conditions']['5']['common_events_per_session']} shared events/session")


if __name__ == "__main__":
    main()
