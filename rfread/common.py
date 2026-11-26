"""Torch-free constants and split helpers (importing torch together with sklearn/matplotlib on this
machine loads two OpenMP runtimes and aborts, so analysis scripts import only this module).

Sequence order everywhere: subject S01..S40 (env = (n-1)//10+1) x action A01..A27 -> seq = (n-1)*27 + a.
Windows: W = 20 frames (2 s), starts 0,5,...,275 -> 56 per sequence -> window id = seq*56 + k.
"""
from pathlib import Path

import numpy as np

CACHE = Path(r"D:\datasets\mmfi\readout_cache")
RUNS = Path(r"D:\datasets\mmfi\readout_runs")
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
