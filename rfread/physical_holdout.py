"""Score a CSI-derived visual state against held-out MM-Fi radar measurements."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .common import CACHE, ENVS, NWIN, RUNS, STARTS, W, fold_test_subjects, window_table
else:
    from common import CACHE, ENVS, NWIN, RUNS, STARTS, W, fold_test_subjects, window_table


ROOT = Path(__file__).resolve().parents[1]
BLOCKS = 4
LAMBDA = 0.01
BOOTSTRAP_DRAWS = 10000
N_PHASES = 9


def load_observations(cache, prep_path, table):
    """Build radar labels and an independent ordered CSI activity baseline."""
    with np.load(prep_path) as prep:
        for key in ("subject", "label", "seq", "start"):
            if not np.array_equal(prep[key], table[key]):
                raise ValueError(f"P0' window ordering mismatch: {key}")
        names = [f"vr_traj{i}" for i in range(BLOCKS)]
        state = prep["Y"][:, [prep["names"].tolist().index(name) for name in names]]
        phase = prep["phase_bin"]
        doppler = prep["D"].astype(np.float64)

    count_by_recording = []
    activity_by_recording = []
    for env in ENVS:
        folder = cache / env
        count_by_recording.append(np.load(folder / "mm_cnt.npy", mmap_mode="r"))
        amp = np.load(folder / "csi_amp.npy", mmap_mode="r")
        for record in amp:
            # Standard deviation across the ten packets, averaged over subcarriers.
            activity_by_recording.append(record.std(axis=-1, dtype=np.float32).mean(axis=-1))

    frames = STARTS[:, None] + np.arange(W)
    count_by_recording = np.concatenate(count_by_recording)
    window_counts = count_by_recording[:, frames].reshape(-1, BLOCKS, W // BLOCKS)
    valid_frames = window_counts > 0
    n_frames = valid_frames.sum(axis=-1)
    block_sum = (doppler.reshape(valid_frames.shape) * valid_frames).sum(axis=-1)
    radar = np.divide(block_sum, n_frames, out=np.zeros_like(block_sum), where=n_frames > 0)
    radar_valid = (n_frames > 0).all(axis=1)

    activity = np.stack(activity_by_recording)[:, frames]
    activity = activity.reshape(-1, BLOCKS, W // BLOCKS, 3).mean(axis=2).reshape(-1, 12)
    if not all(np.isfinite(x).all() for x in (state, radar, activity)):
        raise ValueError("Nonfinite inputs in paired MM-Fi observations")

    coverage = {
        "total_frames": count_by_recording.size,
        "empty_frames": int((count_by_recording == 0).sum()),
        "frames_over_point_cap": int((count_by_recording > 96).sum()),
        "empty_blocks": int((n_frames == 0).sum()),
        "total_windows": len(radar),
        "scored_windows": int(radar_valid.sum()),
    }
    return state, phase, radar, radar_valid, activity, coverage


def grouped_means(y, key, n_groups, train):
    sums = np.zeros((n_groups, y.shape[1]))
    np.add.at(sums, key[train], y[train])
    counts = np.bincount(key[train], minlength=n_groups)
    return sums / np.maximum(counts[:, None], 1), counts


def template(y, labels, phase, train, mode):
    if mode == "global":
        return np.broadcast_to(y[train].mean(axis=0), y.shape)
    class_means, _ = grouped_means(y, labels, 27, train)
    if mode == "C":
        return class_means[labels]
    key = labels * N_PHASES + phase
    phase_means, counts = grouped_means(y, key, 27 * N_PHASES, train)
    phase_means = np.where(counts[:, None] >= 20, phase_means, np.repeat(class_means, N_PHASES, axis=0))
    return phase_means[key]


def ridge(x, y, train):
    """Fit with mean squared loss and fixed L2 penalty on standardized inputs."""
    x_train = x[train]
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0)
    columns = sd > 1e-8
    mu = mu[columns]
    sd = sd[columns]
    x_train = (x_train[:, columns] - mu) / sd
    y_train = y[train]
    y_mean = y_train.mean(axis=0)
    covariance = x_train.T @ x_train
    covariance.flat[::covariance.shape[0] + 1] += len(x_train) * LAMBDA
    weights = np.linalg.solve(covariance, x_train.T @ (y_train - y_mean))

    def predict(new_x):
        return ((new_x[:, columns] - mu) / sd) @ weights + y_mean

    return predict


def swap_indices(table, test):
    swapped = test.copy()
    for env in np.unique(table["env"]):
        in_env = table["env"][test] == env
        subjects = table["subject"][test[in_env]]
        pair = np.unique(subjects)
        if len(pair) != 2:
            raise ValueError("Same-environment swap requires exactly two test subjects")
        other = pair.sum() - subjects
        swapped[in_env] += (other - subjects) * (27 * NWIN)
    for key in ("env", "label", "start"):
        if not np.array_equal(table[key][test], table[key][swapped]):
            raise ValueError(f"Event swap changed {key}")
    return swapped


def ce_features(runs, fold, n):
    run = runs / f"csi_ce_f{fold}_s0"
    metadata = json.loads((run / "log.json").read_text(encoding="utf-8"))["args"]
    expected = {"mod": "csi", "obj": "ce", "seed": 0, "fold": fold}
    if any(metadata.get(key) != value for key, value in expected.items()) or metadata.get("lag", 0):
        raise ValueError(f"Unexpected checkpoint settings in {run}")
    with np.load(run / "features.npz") as archive:
        features = archive["h"].astype(np.float64)
    if features.shape != (n, 128) or not np.isfinite(features).all():
        raise ValueError(f"Invalid cached h export in {run}")
    return features


def cross_validate(
    runs, table, state, phase, radar, radar_valid, activity, extra_feature_names=(), extra_features=None,
):
    with np.load(runs / "csi_simple" / "features.npz") as archive:
        hand = archive["h"].astype(np.float64)
    if hand.shape != (len(state), 21) or not np.isfinite(hand).all():
        raise ValueError("Invalid cached CSI hand feature export")

    feature_names = ("ce_h", "hand_pooled", "hand_blocks", *extra_feature_names)
    if len(set(feature_names)) != len(feature_names):
        raise ValueError("Duplicate CSI feature names")
    if bool(extra_feature_names) != (extra_features is not None):
        raise ValueError("Extra CSI feature names and their loader must be provided together")
    radar_names = ["template", "visual_reference"]
    for name in feature_names:
        radar_names.extend([f"{name}_state", f"{name}_direct", f"{name}_swap"])
    radar_pred = {
        mode: {name: np.full_like(radar, np.nan) for name in radar_names}
        for mode in ("C", "CP", "global")
    }
    state_pred = {
        mode: {name: np.full_like(state, np.nan) for name in ("template", *feature_names)}
        for mode in radar_pred
    }
    labels = table["label"]
    folds = []
    for fold in range(5):
        subjects = fold_test_subjects(fold)
        is_test = np.isin(table["subject"], subjects)
        train = np.flatnonzero(~is_test)
        train_radar = np.flatnonzero(~is_test & radar_valid)
        test = np.flatnonzero(is_test)
        swapped = swap_indices(table, test)
        feature_sets = {
            "ce_h": ce_features(runs, fold, len(state)),
            "hand_pooled": hand,
            "hand_blocks": activity,
        }
        if extra_features is not None:
            for name, features in extra_features(fold).items():
                if name not in extra_feature_names:
                    raise ValueError(f"Unexpected extra CSI feature set: {name}")
                if features.ndim != 2 or len(features) != len(state) or not np.isfinite(features).all():
                    raise ValueError(f"Invalid extra CSI feature set: {name}")
                feature_sets[name] = features
            if set(feature_sets) != set(feature_names):
                raise ValueError(f"Missing extra CSI feature sets in fold {fold}")
        folds.append({
            "fold": fold,
            "test_subjects": subjects.tolist(),
            "train_windows": len(train),
            "train_windows_with_radar": len(train_radar),
            "test_windows": len(test),
            "test_windows_with_radar": int(radar_valid[test].sum()),
        })
        for mode in radar_pred:
            state_base = template(state, labels, phase, train, mode)
            radar_base = template(radar, labels, phase, train_radar, mode)
            state_residual = state - state_base
            radar_residual = radar - radar_base
            radar_readout = ridge(state_residual, radar_residual, train_radar)

            state_pred[mode]["template"][test] = state_base[test]
            radar_pred[mode]["template"][test] = radar_base[test]
            radar_pred[mode]["visual_reference"][test] = radar_base[test] + radar_readout(state_residual[test])
            for name, x in feature_sets.items():
                state_readout = ridge(x, state_residual, train)
                submitted_state = state_readout(x[test])
                state_pred[mode][name][test] = state_base[test] + submitted_state
                radar_pred[mode][f"{name}_state"][test] = radar_base[test] + radar_readout(submitted_state)
                radar_pred[mode][f"{name}_swap"][test] = radar_base[test] + radar_readout(state_readout(x[swapped]))
                direct = ridge(x, radar_residual, train_radar)
                radar_pred[mode][f"{name}_direct"][test] = radar_base[test] + direct(x[test])
        print(f"fold={fold} predictions complete", flush=True)
    return radar_pred, state_pred, folds


def subject_bootstrap():
    rng = np.random.default_rng(731)
    grouped = rng.integers(0, 10, size=(BOOTSTRAP_DRAWS, 4, 10))
    grouped += np.arange(4)[None, :, None] * 10
    return grouped.reshape(BOOTSTRAP_DRAWS, 40)


def subject_totals(values, subject):
    return np.bincount(subject - 1, weights=values, minlength=40)


def interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def evaluate(predictions, target, valid, subject, samples):
    subject = subject[valid]
    target = target[valid]
    totals = {}
    for name, result in predictions.items():
        if not np.isfinite(result).all():
            raise ValueError(f"Nonfinite held-out predictions: {name}")
        residual = result[valid] - target
        squared = residual ** 2
        totals[name] = (
            subject_totals(squared.sum(axis=1), subject),
            subject_totals(np.abs(residual).sum(axis=1), subject),
            np.sqrt(squared.mean(axis=0)).tolist(),
        )

    base_sse = totals["template"][0]
    boot_base = base_sse[samples].sum(axis=1)
    counts = np.bincount(subject - 1, minlength=40) * target.shape[1]
    metrics = {}
    for name, (sse, sae, block_rmse) in totals.items():
        metrics[name] = {
            "rmse_mps": float(np.sqrt(sse.sum() / counts.sum())),
            "mae_mps": float(sae.sum() / counts.sum()),
            "block_rmse_mps": block_rmse,
            "r2_vs_template": float(1 - sse.sum() / base_sse.sum()),
            "r2_vs_template_ci95": interval(1 - sse[samples].sum(axis=1) / boot_base),
            "subject_sse": sse.tolist(),
            "subject_sae": sae.tolist(),
        }
    return metrics, counts.tolist()


def radar_contrasts(metrics, samples):
    baseline = np.array(metrics["template"]["subject_sse"])
    contrasts = {}
    for name in (key.removesuffix("_state") for key in metrics if key.endswith("_state")):
        state = np.array(metrics[f"{name}_state"]["subject_sse"])
        for alternative in ("direct", "swap"):
            other = np.array(metrics[f"{name}_{alternative}"]["subject_sse"])
            delta = other - state
            contrasts[f"{name}_state_vs_{alternative}"] = {
                "delta_r2": float(delta.sum() / baseline.sum()),
                "delta_r2_ci95": interval(delta[samples].sum(axis=1) / baseline[samples].sum(axis=1)),
            }
    return contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--prep", type=Path, default=ROOT / "results" / "p0prime" / "prep.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "physical_cycles" / "04" / "results.json")
    args = parser.parse_args()

    table = window_table()
    state, phase, radar, valid, activity, coverage = load_observations(args.cache, args.prep, table)
    print(f"coverage={coverage}", flush=True)
    radar_pred, state_pred, folds = cross_validate(args.runs, table, state, phase, radar, valid, activity)
    samples = subject_bootstrap()
    results = {
        "setup": {
            "primary": "C, csi_ce seed 0, zero lag",
            "ridge_mean_loss_l2": LAMBDA,
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "bootstrap_strata": "environment",
            "radar_point_cap": 96,
            "cache": str(args.cache),
            "checkpoints": str(args.runs),
            "visual_and_radar_frame_summary": str(args.prep),
        },
        "coverage": coverage,
        "folds": folds,
        "conditions": {},
    }
    for mode, predictions in radar_pred.items():
        radar_metrics, counts = evaluate(predictions, radar, valid, table["subject"], samples)
        state_metrics, _ = evaluate(state_pred[mode], state, valid, table["subject"], samples)
        results["conditions"][mode] = {
            "radar": radar_metrics,
            "visual_state": state_metrics,
            "radar_contrasts": radar_contrasts(radar_metrics, samples),
            "subject_scored_blocks": counts,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
