"""Recompute the MM-Fi review numbers without rerunning encoders."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CYCLES = HERE.parent
ROOT = CYCLES.parents[1]
ARCHIVE = HERE / "archive" / "results"
sys.path.insert(0, str(ROOT))
from rfread.physical_cycle_metrics import load_score, paired  # noqa: E402


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archive_checks():
    records = load_json(HERE / "archive_manifest.json")["files"]
    for record in records:
        contents = (HERE / record["path"]).read_bytes()
        if len(contents) != record["bytes"] or hashlib.sha256(contents).hexdigest() != record["sha256"]:
            raise ValueError(f"Archive hash mismatch for {record['path']}")
    return {"files": len(records), "bytes": sum(record["bytes"] for record in records)}


def contrast(summary, left, right):
    scores = summary["results"]
    return paired(load_score(scores, left), load_score(scores, right),
                  [summary["targets"].index("vr_change")])


def audit_ablation():
    clean = load_json(CYCLES / "01" / "summary_ce_s0.json")["results"]["clean"]
    hand = load_json(ARCHIVE / "handcrafted_summary.json")["results"]
    handcrafted = {
        f"{name}/{kind}": rows[f"{name}/{kind}"]["r2_conditional"][0]
        for name, rows in hand.items() for kind in ("C", "CP")
    }
    encoder_vs_hand = {
        f"{layer}/{kind}": paired(hand["D20_A20"][f"D20_A20/{kind}"]["subjects"],
                                  clean[f"{layer}/{kind}"]["subjects"], [0])
        for kind in ("C", "CP") for layer in ("g4", "t4", "h")
    }
    ce = {}
    for seed in range(3):
        summary = load_json(ARCHIVE / "01" / f"summary_ce_s{seed}.json")
        ce[str(seed)] = {
            f"{condition}/{layer}/{kind}": contrast(summary, f"clean::{layer}/{kind}",
                                                      f"{condition}::{layer}/{kind}")
            for condition in ("no_xyz", "xyz_centroid", "xyz_centered", "no_doppler", "unsigned_doppler")
            for kind in ("C", "CP") for layer in ("g4", "t4")
        }
    supcon = {}
    for seed, prefix in ((0, CYCLES), (1, ARCHIVE)):
        summary = load_json(prefix / "01" / f"summary_supcon_s{seed}.json")
        supcon[str(seed)] = {
            f"{layer}/{kind}": contrast(summary, f"clean::{layer}/{kind}", f"no_xyz::{layer}/{kind}")
            for kind in ("C", "CP") for layer in ("g4", "t4")
        }
    return {"handcrafted": handcrafted, "encoder_vs_40d_handcrafted": encoder_vs_hand,
            "ce_interventions_vs_clean": ce, "supcon_no_xyz_vs_clean": supcon}


def audit_permutation():
    results = {}
    for seed in range(3):
        prefix = CYCLES if seed == 0 else ARCHIVE
        summary = load_json(prefix / "02" / f"summary_ce_s{seed}_p11.json")
        results[str(seed)] = {
            f"{condition}/{layer}": contrast(summary, f"clean::{layer}/CP", f"{condition}::{layer}/CP")
            for condition in ("shuffle_doppler", "shuffle_xyz", "shuffle_all_points")
            for layer in ("g4", "t4")
        }
    return results


def audit_targets():
    results = {}
    with np.load(CYCLES / "visual_reference.npz") as targets:
        for method in ("raw", "sg5", "sg9"):
            displacement = targets[f"displacement_{method}"].astype(np.float64)
            speed = targets[f"speed_{method}"].astype(np.float64)
            magnitude = np.linalg.norm(displacement, axis=-1)
            results[method] = {
                "zero_displacement_rmse_m_left_right": np.sqrt((magnitude ** 2).mean(0)).tolist(),
                "mean_speed_mps_both_wrists": float(speed.mean()),
                "fraction_wrist_windows_below_1mm": float((magnitude < 0.001).mean()),
            }
    summary = load_json(CYCLES / "03" / "summary_ce_s0_sg5.json")["results"]
    cp = {}
    for name in ("h", "t_contrast", "g_blocks"):
        rows = summary[f"{name}/CP"]["subjects"].values()
        n = sum(row["n"] for row in rows)
        for key in ("base_sse", "sse"):
            axis_sse = np.sum([row[key][:6] for row in rows], axis=0)
            cp[f"{name}/{key}"] = np.sqrt(axis_sse.reshape(2, 3).sum(1) / n).tolist()
    return {"reference": results, "ce_s0_sg5_cp_displacement_rmse_m_left_right": cp}


def audit_holdout():
    output = {}
    for number in ("04", "05"):
        run = load_json(CYCLES / number / "results.json")
        groups = {}
        for condition, scores in run["conditions"].items():
            b = scores["radar"]["template"]["rmse_mps"]
            model_scores = {}
            for name, model in scores["radar"].items():
                p = model["rmse_mps"]
                np.testing.assert_allclose(1 - (p / b) ** 2, model["r2_vs_template"], atol=1e-10)
                model_scores[name] = {key: model[key] for key in
                                      ("rmse_mps", "r2_vs_template", "r2_vs_template_ci95")}
            groups[condition] = model_scores
        output[number] = {"setup": run["setup"], "coverage": run["coverage"], "radar": groups}
    return output


def audit_cache(cache):
    motion_counts = np.zeros((27, 2), dtype=np.int64)
    differences = defaultdict(lambda: [0.0, 0])
    for env in ("E01", "E02", "E03", "E04"):
        skeleton = np.load(cache / env / "gt.npy", mmap_mode="r")
        max_wrist_step = np.linalg.norm(np.diff(skeleton[:, :, [13, 16]], axis=1), axis=-1).max(1)
        motion_counts += (max_wrist_step.reshape(10, 27, 2) < 1e-6).sum(0)
        csi = np.load(cache / env / "csi_amp.npy", mmap_mode="r")
        for start in range(0, len(csi), 6):
            values = csi[start:start + 6].astype(np.float32)
            for name, delta in (
                ("adjacent_within_frame", np.diff(values, axis=-1)),
                ("adjacent_across_frame", values[:, 1:, ..., 0] - values[:, :-1, ..., -1]),
                ("nine_apart_within_frame", values[..., -1] - values[..., 0]),
            ):
                differences[name][0] += np.abs(delta).sum(dtype=np.float64)
                differences[name][1] += delta.size
    mean_abs = {name: total / n for name, (total, n) in differences.items()}
    prior = load_json(ROOT / "results" / "targets_report.json")["active_wrists"]
    for i, flags in enumerate(motion_counts < 20, start=1):
        np.testing.assert_array_equal(flags, prior[f"A{i:02d}"])
    return {
        "wrist_freeze_counts_by_action_left_right": motion_counts.tolist(),
        "wrist_freeze_max_step_threshold_m": 1e-6,
        "legacy_active_rule_matches_published_target_report": True,
        "mean_absolute_csi_amplitude_difference_db": mean_abs,
        "csi_boundary_to_within_ratio": mean_abs["adjacent_across_frame"] / mean_abs["adjacent_within_frame"],
        "csi_difference_count": {name: n for name, (_, n) in differences.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Optionally audit local MM-Fi CSI and visual caches.")
    parser.add_argument("--out", type=Path, default=HERE / "numerical_review.json")
    args = parser.parse_args()
    output = {"archive": archive_checks(), "round_01": audit_ablation(), "round_02": audit_permutation(),
              "round_03": audit_targets(), "rounds_04_05": audit_holdout()}
    if args.cache is not None:
        output["local_cache"] = audit_cache(args.cache)
    args.out.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
