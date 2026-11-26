"""P0' step 3: aggregate raw/*.json -> summary.json + summary.md (numpy only).

R2 per (objective, seed, feature set, target, template) is pooled over the 5 subject folds (40 held-out
subjects): 1 - sum(pred err) / sum(template err). vr_traj sums its 4 block columns.
Seeds: mean and [min, max] over 3 seeds; CI = 2000 subject-bootstrap resamples of the seed-mean.
Sign accuracy (from D:\\datasets\\mmfi\\readout_prepool\\<run>\\preds_std_drop.npz): share of held-out windows whose
total prediction (template + ridge) has the sign of the target, among windows with |target| above the
median |target|; reported next to the template-only sign accuracy.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
PRE = Path(r"D:\datasets\mmfi\readout_prepool")
OBJS = ["random", "ce", "supcon"]
SEEDS = [0, 1, 2]
FSETS = ["g_full", "g_blk4", "g_mean", "t_full", "t_blk4", "h"]
HAND = ["hand_DA40", "hand_D20", "hand_A20", "hand_Dshuf20", "hand_Dsort20", "hand_Dblk4", "hand_Dmean1"]
TARGETS = {"speed": [0], "vr_mean": [1], "vr_change": [2], "vr_traj": [3, 4, 5, 6]}
TEMPL = {"C": 0, "CP": 7}
NB = 2000

P = np.load(HERE / "prep.npz")
SUBJ, LAB, PH, Y = P["subject"], P["label"], P["phase_bin"], P["Y"].astype(np.float64)


def subj_matrix(per_fold):
    """per_fold: {fold: {"subjects", "eb", "ep"}} -> eb, ep arrays (40, 14) indexed by subject-1."""
    eb, ep = np.zeros((40, 14)), np.zeros((40, 14))
    for d in per_fold.values():
        for s, b, p in zip(d["subjects"], d["eb"], d["ep"]):
            eb[s - 1], ep[s - 1] = b, p
    return eb, ep


def r2(eb, ep, cols, idx=None):
    idx = slice(None) if idx is None else idx
    return 1 - ep[idx][:, cols].sum() / eb[idx][:, cols].sum()


def load_runs():
    M = {}  # (obj, seed, fs) -> (eb, ep)
    alpha_edge = []
    for obj in OBJS:
        for seed in SEEDS:
            folds = {}
            for fold in range(5):
                p = RAW / f"mm_{obj}_f{fold}_s{seed}.json"
                if p.exists():
                    folds[fold] = json.loads(p.read_text())
            if len(folds) < 5:
                continue
            for fs in FSETS:
                M[(obj, seed, fs)] = subj_matrix({f: folds[f][fs] for f in folds})
                for f in folds:
                    alpha_edge += [(fs, a) for a in folds[f][fs]["alpha_idx"]]
    return M, alpha_edge


def summarize(mats, rng):
    """mats: list of (eb, ep) over seeds -> per target/template: mean, min, max, CI."""
    out = {}
    boot = rng.integers(0, 40, (NB, 40))
    for tn, cols in TARGETS.items():
        for tp, off in TEMPL.items():
            c = [k + off for k in cols]
            vals = [r2(eb, ep, c) for eb, ep in mats]
            bs = np.mean([[1 - ep[i][:, c].sum() / eb[i][:, c].sum() for i in boot] for eb, ep in mats], 0)
            out[f"{tn}|{tp}"] = {"mean": round(float(np.mean(vals)), 3), "min": round(float(min(vals)), 3),
                                 "max": round(float(max(vals)), 3),
                                 "ci": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]}
    return out


def residual_true(fold):
    tr = (SUBJ - 1) % 5 != fold
    bC = np.stack([Y[tr & (LAB == c)].mean(0) for c in range(27)])
    bCP = np.repeat(bC[:, None], 9, 1).copy()
    for c in range(27):
        for p in range(9):
            m = tr & (LAB == c) & (PH == p)
            if m.sum() >= 20:
                bCP[c, p] = Y[m].mean(0)
    return np.concatenate([Y - bC[LAB], Y - bCP[LAB, PH]], 1)


def sign_acc():
    """vr_mean (col 1) and vr_change (col 2): sign accuracy of template-only and template+ridge."""
    R = {f: residual_true(f) for f in range(5)}
    res = {}
    for obj in OBJS:
        for fs in ["g_full", "t_full", "h"]:
            acc = {}
            for seed in SEEDS:
                hit = {}
                for fold in range(5):
                    p = PRE / f"mm_{obj}_f{fold}_s{seed}" / "preds_std_drop.npz"
                    if not p.exists():
                        break
                    d = np.load(p)
                    te, pr = d["te_idx"], d[fs]
                    for col, tn in [(1, "vr_mean"), (2, "vr_change")]:
                        y = Y[te, col]
                        big = np.abs(y) > np.median(np.abs(Y[:, col]))
                        for tp, off in TEMPL.items():
                            base = y - R[fold][te, col + off]
                            tot = base + pr[:, col + off]
                            hit.setdefault(f"{tn}|{tp}|template", []).append(np.sign(base[big]) == np.sign(y[big]))
                            hit.setdefault(f"{tn}|{tp}|+ridge", []).append(np.sign(tot[big]) == np.sign(y[big]))
                else:
                    for k, v in hit.items():
                        acc.setdefault(k, []).append(float(np.concatenate(v).mean()))
            res[f"{obj}|{fs}"] = {k: round(float(np.mean(v)), 3) for k, v in acc.items()}
    return res


def fmt(d, key):
    v = d[key]
    return f"{v['mean']:.3f} [{v['min']:.3f}, {v['max']:.3f}]"


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    rng = np.random.default_rng(0)
    M, alpha_edge = load_runs()
    summ = {"runs": {}, "hand": {}, "template": {}, "notes": __doc__}
    for obj in OBJS:
        for fs in FSETS:
            mats = [M[(obj, s, fs)] for s in SEEDS if (obj, s, fs) in M]
            if mats:
                summ["runs"][f"{obj}|{fs}"] = dict(summarize(mats, rng), n_seeds=len(mats))
    hand = json.loads((RAW / "hand.json").read_text())
    for fs in HAND:
        summ["hand"][fs] = summarize([subj_matrix(hand[fs])], rng)
    eb, _ = subj_matrix(hand["hand_D20"])
    for tn, cols in TARGETS.items():
        summ["template"][tn] = round(float(1 - eb[:, [c + 7 for c in cols]].sum() / eb[:, cols].sum()), 3)
    ae = {}
    for fs, a in alpha_edge:
        ae.setdefault(fs, []).append(a)
    summ["alpha_at_upper_edge"] = {fs: round(float(np.mean(np.array(v) == 14)), 3) for fs, v in ae.items()}
    summ["alpha_at_lower_edge"] = {fs: round(float(np.mean(np.array(v) == 0)), 3) for fs, v in ae.items()}
    summ["sign_accuracy"] = sign_acc()
    RM = HERE / "raw_mlp"
    if RM.exists():
        summ["mlp"] = {}
        for obj in OBJS:
            for fs in ["h", "t_blk4", "t_full"]:
                mats = []
                for seed in SEEDS:
                    ps = [RM / f"mm_{obj}_f{f}_s{seed}.json" for f in range(5)]
                    if all(p.exists() for p in ps):
                        mats.append(subj_matrix({f: json.loads(p.read_text())[fs] for f, p in enumerate(ps)}))
                if mats:
                    summ["mlp"][f"{obj}|{fs}"] = dict(summarize(mats, rng), n_seeds=len(mats))
        if (RM / "hand.json").exists():
            summ["mlp"]["hand|D20"] = summarize([subj_matrix(json.loads((RM / "hand.json").read_text())["hand_D20"])], rng)
    (HERE / "summary.json").write_text(json.dumps(summ, indent=1))

    L = ["# P0′ 结果汇总（自动生成，p0_report.py）", "",
         "R² 在 5 个受试者折上合并（40 名留出受试者）；编码器一栏为 3 个种子的均值 [最小, 最大]。",
         "C = 类别模板；CP = 类别 × 重复阶段（8 档）模板。", ""]
    for tp, title in [("C", "模板 C（与论文和诊断 C 相同）"), ("CP", "模板 CP（类别 × 重复阶段）")]:
        L += [f"## 编码器各层，{title}", "", "| 目标 | 层 | 随机 | CE | SupCon |", "|---|---|---|---|---|"]
        for tn in TARGETS:
            for fs in FSETS:
                row = [fmt(summ["runs"][f"{o}|{fs}"], f"{tn}|{tp}") if f"{o}|{fs}" in summ["runs"] else "—" for o in OBJS]
                L.append(f"| {tn} | {fs} | " + " | ".join(row) + " |")
        L.append("")
    L += ["## 手工 Doppler 控制", "", "| 特征 | " + " | ".join(f"{t}·C" for t in TARGETS) + " | " +
          " | ".join(f"{t}·CP" for t in TARGETS) + " |", "|---" * (1 + 2 * len(TARGETS)) + "|"]
    for fs in HAND:
        d = summ["hand"][fs]
        L.append(f"| {fs} | " + " | ".join(f"{d[f'{t}|C']['mean']:.3f}" for t in TARGETS) + " | " +
                 " | ".join(f"{d[f'{t}|CP']['mean']:.3f}" for t in TARGETS) + " |")
    L += ["", "## CP 模板相对 C 模板解释掉的残差方差", "",
          "| 目标 | R² |", "|---|---|"] + [f"| {t} | {v:.3f} |" for t, v in summ["template"].items()]
    L += ["", "## 符号准确率（|目标| 高于中位数的窗口）", "",
          "| 编码器·层 | " + " | ".join(k for k in next(iter(summ["sign_accuracy"].values()))) + " |",
          "|---" * (1 + len(next(iter(summ["sign_accuracy"].values())))) + "|"]
    for k, v in summ["sign_accuracy"].items():
        L.append(f"| {k} | " + " | ".join(f"{x:.3f}" for x in v.values()) + " |")
    if summ.get("mlp"):
        L += ["", "## MLP 读出（64 隐单元，多输出）", "",
              "| 编码器·层 | " + " | ".join(f"{t}·{tp}" for tp in TEMPL for t in TARGETS) + " |",
              "|---" * (1 + 2 * len(TARGETS)) + "|"]
        for k, d in summ["mlp"].items():
            L.append(f"| {k} | " + " | ".join(f"{d[f'{t}|{tp}']['mean']:.3f}" for tp in TEMPL for t in TARGETS) + " |")
    L += ["", f"alpha 落在上界的比例：{summ['alpha_at_upper_edge']}", "",
          f"alpha 落在下界的比例：{summ['alpha_at_lower_edge']}", ""]
    (HERE / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
