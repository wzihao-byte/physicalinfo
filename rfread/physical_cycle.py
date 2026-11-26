"""Controlled MM-Fi readout experiments on existing frozen mmWave checkpoints."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .common import NF, STARTS, W, window_table
from .data import GPUData
from .models import Model
from .physical_probe import FoldReadout, aggregate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "physical_cycles"
RUNS = Path(r"D:\datasets\mmfi\readout_runs")
OCCLUSIONS = ("clean", "no_doppler", "no_xyz", "only_intensity_count", "unsigned_doppler")
PAIRING_CHECKS = ("clean", "no_xyz", "shuffle_doppler", "shuffle_xyz", "shuffle_all_points")


def intervene(x, condition, valid=None, rng=None):
    if condition == "clean":
        return x
    if condition.startswith("shuffle_"):
        # Only valid points take part; keep each frame's padding at the end.
        keys = torch.rand(valid.shape, dtype=torch.float32, device=x.device, generator=rng)
        index = keys.masked_fill(~valid, 2).argsort(dim=-1, stable=True)
        permuted = x.gather(-2, index[..., None].expand_as(x))
        if condition == "shuffle_all_points":
            return permuted
        if condition == "shuffle_doppler":
            return torch.cat((x[..., :4], permuted[..., 4:]), dim=-1)
        return torch.cat((permuted[..., :3], x[..., 3:]), dim=-1)
    masked = x.clone()
    if condition in ("no_doppler", "only_intensity_count"):
        masked[..., 4] = 0
    if condition in ("no_xyz", "only_intensity_count"):
        masked[..., :3] = 0
    if condition == "unsigned_doppler":
        masked[..., 4].abs_()
    return masked


def block_features(frames):
    return frames.float().reshape(len(frames), 4, W // 4, -1).mean(2).flatten(1)


@torch.inference_mode()
def extract(data, encoder, condition, device, permutation_seed):
    """PointNet sees each released frame independently, then convolution sees 20-frame windows."""
    frame_count = data.x.shape[0] * NF
    points = data.x.flatten(0, 1)
    valid = data.m.flatten(0, 1)
    on_cuda = torch.device(device).type == "cuda"
    g = torch.empty((frame_count, 128), dtype=torch.float16 if on_cuda else torch.float32, device=device)
    sizes = {"g4": 512, "t4": 512, "h": 128}
    table = window_table()
    window_count = len(table["seq"])
    features = {name: np.empty((window_count, width), dtype=np.float32)
                for name, width in sizes.items()}
    rng = torch.Generator(device=device).manual_seed(permutation_seed)
    with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16, enabled=on_cuda):
        for lo in range(0, frame_count, 8192):
            sl = slice(lo, lo + 8192)
            m = valid[sl, None]
            x = intervene(points[sl, None], condition, m, rng)
            g[sl] = encoder.frame_features(x, m)[:, 0]
        offset = torch.arange(W, device=device)
        starts = torch.as_tensor(table["seq"] * NF + table["start"], device=device)
        for lo in range(0, window_count, 2048):
            sl = slice(lo, lo + 2048)
            f = g[starts[sl, None] + offset]
            t = encoder.temporal(f.transpose(1, 2))
            features["g4"][sl] = block_features(f).cpu().numpy()
            features["t4"][sl] = block_features(t.transpose(1, 2)).cpu().numpy()
            features["h"][sl] = t.mean(-1).float().cpu().numpy()
    return features


def summarize(rows):
    summary = {}
    for run in rows:
        for feature, values in run["scores"].items():
            for template, record in values.items():
                name = feature + "/" + template
                subjects = summary.setdefault(name, {})
                if subjects.keys() & record["subjects"].keys():
                    raise ValueError(f"Repeated test subjects for {name}; summarize each seed separately.")
                subjects.update(record["subjects"])
    return {name: {**aggregate(subjects.values()), "subjects": subjects}
            for name, subjects in summary.items()}


def run_ablation(args):
    with np.load(ROOT / "results" / "p0prime" / "prep.npz") as array:
        prep = dict(array)
    for field, values in window_table().items():
        if field in prep:
            np.testing.assert_array_equal(prep[field], values)
    if len(STARTS) != 56 or W != 20:
        raise ValueError("The experiment requires the original 20-frame MM-Fi windows.")
    names = ["vr_change", "vr_mean", "speed"]
    y = prep["Y"][:, [list(prep["names"]).index(name) for name in names]]
    conditions = OCCLUSIONS if args.round == 1 else PAIRING_CHECKS
    out = RESULTS / f"{args.round:02d}"
    out.mkdir(parents=True, exist_ok=True)
    data = GPUData("mm", args.device)
    all_results = []
    for fold in args.folds:
        started = time.monotonic()
        reader = FoldReadout(prep, y, fold, ("C", "CP"), args.device)
        run = f"mm_{args.objective}_f{fold}_s{args.seed}"
        model = Model("mm").to(args.device).eval()
        model.load_state_dict(torch.load(RUNS / run / "model.pt", map_location=args.device,
                                         weights_only=True))
        with np.load(RUNS / run / "features.npz") as saved:
            clean_h = saved["h"]
        results = []
        for condition in conditions:
            suffix = f"_p{args.permutation_seed}" if condition.startswith("shuffle_") else ""
            path = out / f"{run}_{condition}{suffix}.json"
            if path.exists() and not args.recompute:
                record = json.loads(path.read_text(encoding="utf-8"))
            else:
                features = extract(data, model.enc, condition, args.device, args.permutation_seed)
                record = {"fold": fold, "run": run, "condition": condition, "scores": {}}
                if condition in ("clean", "shuffle_all_points"):
                    h = features["h"]
                    delta = float(np.sqrt(np.mean((h - clean_h) ** 2) / np.mean(clean_h ** 2)))
                    if delta > 0.001:
                        raise ValueError(f"{condition} h differs from the saved h ({delta:.5g}).")
                    record["check_relative_rms_h"] = delta
                for name, feature in features.items():
                    record["scores"][name] = reader.evaluate(feature)
                path.write_text(json.dumps(record, indent=2), encoding="utf-8")
            print(f"{run} {condition}  {time.monotonic() - started:.1f}s", flush=True)
            results.append(record)
        all_results.extend(results)
    result = {"targets": names, "units": ["m/s"] * len(names),
              "folds": args.folds, "objective": args.objective, "seed": args.seed,
              "results": {c: summarize([r for r in all_results if r["condition"] == c])
                          for c in conditions}}
    if args.round == 2:
        result["permutation_seed"] = args.permutation_seed
    suffix = f"_p{args.permutation_seed}" if args.round == 2 else ""
    (out / f"summary_{args.objective}_s{args.seed}{suffix}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")


def pooling_sets(blocks, prefix, partition):
    ordered = blocks[:, 2:].mean(1) - blocks[:, :2].mean(1)
    features = {prefix + "_mean": blocks.mean(1),
                prefix + "_contrast": ordered,
                prefix + "_blocks": blocks.reshape(len(blocks), -1)}
    if prefix == "t":
        reordered = blocks[np.arange(len(blocks))[:, None], partition]
        features["t_shuffled_contrast"] = reordered[:, 2:].mean(1) - reordered[:, :2].mean(1)
        features["t_mean_contrast"] = np.concatenate((features["t_mean"], ordered), axis=1)
    return features


def run_pooling(args):
    with np.load(ROOT / "results" / "p0prime" / "prep.npz") as array:
        prep = dict(array)
    with np.load(RESULTS / "visual_reference.npz") as visual:
        for field, values in window_table().items():
            np.testing.assert_array_equal(visual[field], values)
        displacements = visual[f"displacement_{args.smoother}"].reshape(-1, 6)
        speed = visual[f"speed_{args.smoother}"]
    y = np.column_stack((displacements, speed, prep["Y"][:, 2]))
    names = ["left_dx", "left_dy", "left_dz", "right_dx", "right_dy", "right_dz",
             "left_speed", "right_speed", "vr_change"]
    out = RESULTS / "03"
    out.mkdir(parents=True, exist_ok=True)
    partition = np.random.default_rng(13).random((len(y), 4)).argsort(axis=1)
    all_results = []
    for fold in args.folds:
        started = time.monotonic()
        run = f"mm_{args.objective}_f{fold}_s{args.seed}"
        path = out / f"{run}_{args.smoother}.json"
        if path.exists() and not args.recompute:
            record = json.loads(path.read_text(encoding="utf-8"))
        else:
            reader = FoldReadout(prep, y, fold, ("C", "CP"), args.device)
            features = {"hand_D4": prep["D"].reshape(-1, 4, 5).mean(2)}
            prepool = RUNS.parent / "readout_prepool" / run
            for prefix in ("g", "t"):
                frames = np.load(prepool / f"{prefix}.npy", mmap_mode="r")
                blocks = frames.reshape(len(y), 4, W // 4, -1).mean(2, dtype=np.float32)
                features.update(pooling_sets(blocks, prefix, partition))
            with np.load(RUNS / run / "features.npz") as saved:
                np.testing.assert_allclose(features["t_mean"], saved["h"], atol=0.003, rtol=0.001)
                features["h"] = saved["h"]
            del features["t_mean"]
            record = {"fold": fold, "run": run,
                      "scores": {name: reader.evaluate(feature) for name, feature in features.items()}}
            path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        all_results.append(record)
        print(f"{run} {args.smoother}  {time.monotonic() - started:.1f}s", flush=True)
    result = {"targets": names, "units": ["m"] * 6 + ["m/s"] * 3,
              "folds": args.folds, "objective": args.objective, "seed": args.seed,
              "smoother": args.smoother, "results": summarize(all_results)}
    (out / f"summary_{args.objective}_s{args.seed}_{args.smoother}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--folds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    parser.add_argument("--objective", choices=("ce", "supcon", "random"), default="ce")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--permutation-seed", type=int, default=11)
    parser.add_argument("--smoother", choices=("raw", "sg5", "sg9"), default="sg5")
    parser.add_argument("--recompute", action="store_true", help="Refit even when fold results exist.")
    args = parser.parse_args()
    runner = run_pooling if args.round == 3 else run_ablation
    runner(args)


if __name__ == "__main__":
    main()
