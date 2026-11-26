"""Independent checks on round 1, written to the scratchpad (project results untouched).

usage: python verify_round1.py <objective> <seed> [extra]
  extra = also run two new XYZ interventions:
    xyz_centroid : every valid point's XYZ replaced by its frame's valid-point centroid
                   (keeps where the body is per frame, removes within-frame shape)
    xyz_centered : frame centroid subtracted from XYZ (keeps shape, removes per-frame position)
"""
import sys
from argparse import Namespace
from pathlib import Path

import torch

sys.path.insert(0, r"C:\Users\howie\Desktop\physicalinfo")
import rfread.physical_cycle as pc  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
pc.RESULTS = OUT
_orig = pc.intervene


def intervene(x, condition, valid=None, rng=None):
    if condition in ("xyz_centroid", "xyz_centered"):
        m = valid[..., None].to(x.dtype)
        centroid = (x[..., :3] * m).sum(-2, keepdim=True) / m.sum(-2, keepdim=True).clamp(min=1)
        out = x.clone()
        if condition == "xyz_centroid":
            out[..., :3] = centroid.expand_as(out[..., :3])
        else:
            out[..., :3] = x[..., :3] - centroid
        return out
    return _orig(x, condition, valid, rng)


pc.intervene = intervene

objective, seed = sys.argv[1], int(sys.argv[2])
mode = sys.argv[3] if len(sys.argv) > 3 else ""
conds = list(pc.OCCLUSIONS)
if mode == "extra":
    conds += ["xyz_centroid", "xyz_centered"]
pc.OCCLUSIONS = tuple(conds)
args = Namespace(round=2 if mode == "round2" else 1, device="cuda", folds=list(range(5)),
                 objective=objective, seed=seed,
                 permutation_seed=11, smoother="sg5", recompute=False)
torch.backends.cuda.matmul.allow_tf32 = False
pc.run_ablation(args)
