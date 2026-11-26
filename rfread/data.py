"""In-GPU-memory window sampler over the MM-Fi cache.

Sequence order everywhere: subject S01..S40 (env = (n-1)//10+1) x action A01..A27 -> seq = (n-1)*27 + a.
Windows: W = 20 frames (2 s), starts 0,5,...,275 -> 56 per sequence -> window id = seq*56 + k.
"""
from pathlib import Path

import numpy as np
import torch

CACHE = Path(r"D:\datasets\mmfi\readout_cache")
ENVS = ["E01", "E02", "E03", "E04"]
W, STRIDE, NF, PKT = 20, 5, 297, 10
STARTS = np.arange(0, NF - W + 1, STRIDE)
NWIN = len(STARTS)  # 56
NSEQ = 1080


def window_table():
    seq = np.repeat(np.arange(NSEQ), NWIN)
    start = np.tile(STARTS, NSEQ)
    subject = seq // 27 + 1
    label = seq % 27
    env = (subject - 1) // 10 + 1
    return {"seq": seq, "start": start, "subject": subject, "label": label, "env": env}


def fold_test_subjects(fold):
    """5 folds, 2 held-out subjects per environment. Fold 4 = official cross_subject_split (S05,S10,..,S40)."""
    return np.array([n for n in range(1, 41) if (n - 1) % 5 == fold])


class GPUData:
    def __init__(self, mod, device="cuda"):
        self.mod, self.dev = mod, device
        if mod == "csi":
            amp = np.concatenate([np.load(CACHE / e / "csi_amp.npy", mmap_mode="r") for e in ENVS])  # (1080,297,3,114,10)
            amp = np.ascontiguousarray(np.transpose(amp, (0, 1, 4, 2, 3))).reshape(NSEQ, NF * PKT, 342)
            self.x = torch.from_numpy(amp).to(device)  # float16, (1080, 2970, 342)
            self.tidx = torch.arange(W * PKT, device=device)
            self.scale = None
        elif mod == "mm":
            pts = np.concatenate([np.load(CACHE / e / "mm_pts.npy") for e in ENVS])  # (1080,297,96,5)
            cnt = np.concatenate([np.load(CACHE / e / "mm_cnt.npy") for e in ENVS]).astype(np.int64)
            # real column order (audit): x(range-ish), y, z, intensity(SNR-like), doppler
            mu = np.array([3.0, 0.0, 0.0, 16.0, 0.0], np.float32)
            sd = np.array([1.0, 1.0, 1.0, 5.0, 2.4], np.float32)
            valid = np.arange(pts.shape[2])[None, None, :] < np.minimum(cnt, pts.shape[2])[..., None]
            pts = np.where(valid[..., None], (pts - mu) / sd, 0.0).astype(np.float32)
            self.x = torch.from_numpy(pts).to(device)
            self.m = torch.from_numpy(valid).to(device)
            self.fidx = torch.arange(W, device=device)
        else:
            raise ValueError(mod)

    def set_scale(self, seq, start, n=4096, seed=0):
        """Global scalar for CSI after per-window demeaning, estimated on training windows only."""
        if self.mod != "csi":
            return
        rng = np.random.default_rng(seed)
        i = rng.choice(len(seq), size=min(n, len(seq)), replace=False)
        xb = self._csi_raw(seq[i], start[i])
        self.scale = float(xb.float().std())

    lag = 0  # CSI frame offset (sensitivity analysis: CSI lags the skeleton by ~4 frames, align.py)

    def _csi_raw(self, seq, start):
        s = torch.as_tensor(seq, device=self.dev)
        st = np.minimum(np.asarray(start) + self.lag, NF - W)
        t = torch.as_tensor(st, device=self.dev)[:, None] * PKT + self.tidx[None]
        xb = self.x[s[:, None], t]  # (B, 200, 342)
        xb = xb - xb.float().mean(1, keepdim=True).half()
        return xb

    def batch(self, seq, start):
        if self.mod == "csi":
            xb = self._csi_raw(seq, start).float() / self.scale
            return xb.transpose(1, 2).contiguous()  # (B, 342, 200)
        s = torch.as_tensor(seq, device=self.dev)
        f = torch.as_tensor(start, device=self.dev)[:, None] + self.fidx[None]
        return self.x[s[:, None], f], self.m[s[:, None], f]  # (B,20,96,5), (B,20,96)
