"""Retest the held-out radar task with ordered and complex CSI features."""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .common import CACHE, ENVS, PKT, RUNS, STARTS, STRIDE, window_table
from .physical_holdout import (BOOTSTRAP_DRAWS, LAMBDA, cross_validate, evaluate,
                               load_observations, radar_contrasts, subject_bootstrap)

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ("ce_ordered", "ce_contrast", "phase_unsigned", "phase_signed")


def complex_band_features(db, phase):
    """Aggregate positive and negative temporal power for the three antenna pairs."""
    import torch

    first, second = (0, 0, 1), (1, 2, 2)
    magnitude = torch.exp((db[..., first, :, :] + db[..., second, :, :] - 80) * (np.log(10) / 20))
    relative_phase = phase[..., first, :, :] - phase[..., second, :, :]
    values = torch.polar(magnitude, relative_phase)
    values -= values.mean(-1, keepdim=True)
    taper = torch.hann_window(values.shape[-1], periodic=False, device=values.device)
    power = torch.fft.fft(values * taper, dim=-1).abs().square().mean(-2)
    power /= power.sum(-1, keepdim=True).clamp_min(1e-10)
    boundaries = ((1, 5), (5, 11), (11, 21))
    positive = torch.stack([power[..., lo:hi].sum(-1) for lo, hi in boundaries], -1)
    negative = torch.stack([power.flip(-1)[..., lo - 1:hi - 1].sum(-1)
                            for lo, hi in boundaries], -1)
    return positive + negative, positive - negative


def spectra(device):
    import torch

    size = STRIDE * PKT
    count = STARTS[-1] // STRIDE + 4
    powers, contrasts = [], []
    for env in ENVS:
        amp = np.load(CACHE / env / "csi_amp.npy", mmap_mode="r")
        phase = np.load(CACHE / env / "csi_phase.npy", mmap_mode="r")
        for lo in range(0, len(amp), 12):
            inputs = []
            for values in (amp, phase):
                clip = np.array(values[lo:lo + 12, :count * STRIDE], dtype=np.float32)
                clip = clip.reshape(len(clip), count, STRIDE, 3, 114, PKT)
                inputs.append(torch.from_numpy(clip).to(device).permute(0, 1, 3, 4, 2, 5)
                              .reshape(len(clip), count, 3, 114, size))
            unsigned, signed = complex_band_features(*inputs)
            powers.append(unsigned.cpu().numpy())
            contrasts.append(signed.cpu().numpy())
    blocks = STARTS[:, None] // STRIDE + np.arange(4)
    unsigned, signed = [np.concatenate(a)[:, blocks].reshape(-1, 36)
                        for a in (powers, contrasts)]
    if not np.isfinite(unsigned).all() or not np.isfinite(signed).all():
        raise ValueError("Nonfinite CSI band power")
    return {"phase_unsigned": unsigned, "phase_signed": np.concatenate((unsigned, signed), axis=1)}


def ordered_embeddings(data, table, fold, device):
    import torch

    from .models import Model

    run = RUNS / f"csi_ce_f{fold}_s0"
    log = json.loads((run / "log.json").read_text(encoding="utf-8"))
    if log["args"].get("lag", 0) != 0:
        raise ValueError("Round 5 uses the original zero-lag windows.")
    data.scale = log["csi_scale"]
    model = Model("csi").to(device).eval()
    model.load_state_dict(torch.load(run / "model.pt", map_location=device, weights_only=True))
    ordered, difference, match = [], [], []
    with torch.autocast("cuda", dtype=torch.float16):
        for lo in range(0, len(table["seq"]), 512):
            sl = slice(lo, lo + 512)
            t = model.enc.net(data.batch(table["seq"][sl], table["start"][sl]))
            if t.shape[-1] != 25:
                raise ValueError("Expected 25 unpooled CSI encoder steps.")
            match.append(t.mean(-1).float().cpu().numpy())
            t = t.float()
            ordered.append(torch.stack([b.mean(-1) for b in t.split((6, 6, 6, 7), dim=-1)],
                                       dim=1).flatten(1).cpu().numpy())
            difference.append((t[..., 13:].mean(-1) - t[..., :12].mean(-1)).cpu().numpy())
    with np.load(run / "features.npz") as saved:
        np.testing.assert_allclose(np.concatenate(match), saved["h"], atol=0.004, rtol=0.001)
    return {"ce_ordered": np.concatenate(ordered), "ce_contrast": np.concatenate(difference)}


def export(path, table):
    """Run CUDA extraction separately from the NumPy BLAS fits on Windows."""
    import torch

    from .data import GPUData

    started = time.monotonic()
    with torch.inference_mode():
        np.savez(path / "spectral.npz", **spectra("cuda"))
        print(f"CSI band extraction complete at {time.monotonic() - started:.1f}s", flush=True)
        data = GPUData("csi", "cuda")
        for fold in range(5):
            np.savez(path / f"fold_{fold}.npz", **ordered_embeddings(data, table, fold, "cuda"))
            print(f"fold={fold} CSI embedding extraction complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "physical_cycles" / "05" / "results.json")
    parser.add_argument("--export", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    started = time.monotonic()
    table = window_table()
    if args.export:
        export(args.export, table)
        return
    prep = ROOT / "results" / "p0prime" / "prep.npz"
    state, phase, radar, valid, activity, coverage = load_observations(CACHE, prep, table)
    with tempfile.TemporaryDirectory(prefix="physical-csi-") as temp:
        path = Path(temp)
        subprocess.run([sys.executable, "-B", "-m", "rfread.physical_holdout_temporal",
                        "--export", str(path)], cwd=ROOT, check=True)
        with np.load(path / "spectral.npz") as data:
            spectral = dict(data)

        def features(fold):
            with np.load(path / f"fold_{fold}.npz") as data:
                return {**dict(data), **spectral}

        radar_preds, state_preds, folds = cross_validate(
            RUNS, table, state, phase, radar, valid, activity,
            extra_feature_names=FEATURES, extra_features=features)
    samples = subject_bootstrap()
    result = {"setup": {"checkpoint": "csi_ce seed 0, folds 0-4, zero lag",
                        "new_features": FEATURES, "bootstrap_draws": BOOTSTRAP_DRAWS,
                        "ridge_mean_loss_l2": LAMBDA,
                        "bands_hz": ["2–8", "10–20", "22–40"], "fft_packets": 50},
              "coverage": coverage, "folds": folds, "conditions": {}}
    for mode, prediction in radar_preds.items():
        radar_scores, counts = evaluate(prediction, radar, valid, table["subject"], samples)
        state_scores, _ = evaluate(state_preds[mode], state, valid, table["subject"], samples)
        result["conditions"][mode] = {"radar": radar_scores, "visual_state": state_scores,
                                      "radar_contrasts": radar_contrasts(radar_scores, samples),
                                      "subject_scored_blocks": counts}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Results written at {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
