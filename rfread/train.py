"""Train one encoder (or build a random one) and export features for every window.

Objectives (identical data, backbone, optimiser, epochs, no augmentation):
  ce      : cross-entropy on a linear head over h
  supcon  : ce + LAM * SupCon on the projection z (LAM fixed before any result = 1.0, tau = 0.1)
  random  : untrained encoder, BatchNorm statistics recalibrated on training windows
Exports h (encoder output), z (projection output, supcon only) and logits for all 60480 windows.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import GPUData, fold_test_subjects, window_table
from models import Model, supcon_loss

RUNS = Path(r"D:\datasets\mmfi\readout_runs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod", required=True, choices=["csi", "mm"])
    ap.add_argument("--obj", required=True, choices=["ce", "supcon", "random"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--lag", type=int, default=0, help="CSI frame offset (sensitivity analysis)")
    a = ap.parse_args()
    tag = a.mod if a.lag == 0 else f"{a.mod}L{a.lag}"
    out = RUNS / f"{tag}_{a.obj}_f{a.fold}_s{a.seed}"
    if (out / "features.npz").exists():
        print("exists", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "running.lock"
    try:  # another driver may be training this run right now
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError:
        print("locked (running elsewhere)", out)
        return
    try:
        _train(a, out)
    finally:
        lock.unlink(missing_ok=True)


def _train(a, out):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda"
    T = window_table()
    test = np.isin(T["subject"], fold_test_subjects(a.fold))
    tr = np.where(~test)[0]
    data = GPUData(a.mod, dev)
    data.lag = a.lag
    data.set_scale(T["seq"][tr], T["start"][tr], seed=a.seed)
    model = Model(a.mod).to(dev)
    labels = torch.as_tensor(T["label"], device=dev)
    log = {"args": vars(a), "csi_scale": data.scale if a.mod == "csi" else None, "epochs": []}
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    if a.obj == "random":
        model.train()
        with torch.no_grad():
            for _ in range(100):
                i = rng.choice(tr, a.bs, replace=False)
                model(data.batch(T["seq"][i], T["start"][i]))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        steps = a.epochs * (len(tr) // a.bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
        scaler = torch.amp.GradScaler()
        for ep in range(a.epochs):
            model.train()
            perm = rng.permutation(tr)
            tot = {"ce": 0.0, "sc": 0.0, "acc": 0.0, "n": 0}
            for b in range(len(tr) // a.bs):
                i = perm[b * a.bs:(b + 1) * a.bs]
                y = labels[i]
                with torch.autocast("cuda", dtype=torch.float16):
                    h, logit, z = model(data.batch(T["seq"][i], T["start"][i]))
                    ce = F.cross_entropy(logit.float(), y)
                    loss = ce
                    sc = torch.zeros((), device=dev)
                    if a.obj == "supcon":
                        sc = supcon_loss(z, y, a.tau)
                        loss = ce + a.lam * sc
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot["ce"] += ce.item()
                tot["sc"] += sc.item()
                tot["acc"] += (logit.argmax(1) == y).float().mean().item()
                tot["n"] += 1
            log["epochs"].append({k: tot[k] / tot["n"] for k in ["ce", "sc", "acc"]})
            print(f"ep{ep} ce={log['epochs'][-1]['ce']:.3f} sc={log['epochs'][-1]['sc']:.3f} "
                  f"acc={log['epochs'][-1]['acc']:.3f} t={time.time() - t0:.0f}s", flush=True)
    model.eval()
    H, Z, L = [], [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for b in range(0, len(T["seq"]), 1024):
            sl = slice(b, b + 1024)
            h, logit, z = model(data.batch(T["seq"][sl], T["start"][sl]))
            H.append(h.float().cpu())
            Z.append(z.float().cpu())
            L.append(logit.float().cpu())
    H, Z, L = (torch.cat(v).numpy() for v in (H, Z, L))
    acc = float((L[test].argmax(1) == T["label"][test]).mean())
    log["test_acc_head"] = acc
    log["train_time_s"] = time.time() - t0
    save = {"h": H.astype(np.float32), "logits": L.astype(np.float32)}
    if a.obj == "supcon":
        save["z"] = Z.astype(np.float32)
    np.savez(out / "features.npz", **save)
    (out / "log.json").write_text(json.dumps(log, indent=1))
    torch.save(model.state_dict(), out / "model.pt")
    print("done", out.name, "test_acc", round(acc, 4), "time", round(time.time() - t0))


if __name__ == "__main__":
    main()
