"""Round 2 analysis: step 0 (raw inference vs released predictions), path A (model-free readout) and
path B (network input interventions). Decision rules are those frozen in protocol_r2.md.

usage: python -I r2_analyze.py <runs_dir> <out_json>
Reads from runs_dir: flat_{time,subject}.npz (released), r2_infer_{split}_{set}.npz, r2_phys_{set}_{bg}.npz
"""
import os
import sys
import json
import numpy as np

RUNS, OUT = sys.argv[1], sys.argv[2]
ACT = ['Sitting', 'Squatting', 'Standing', 'Punching', 'Kicking', 'Bending', 'Waving', 'Walking']
DYN = [3, 4, 6, 7]; STAT = [0, 1, 2]
BIN2 = 0.0234375                     # two-way metres per range bin
ARR = np.array([0.0, 0.0, 1.2])
rng = np.random.default_rng(0)


def boot(fn, groups, B=1000):
    """trial-cluster bootstrap of a statistic fn(idx) -> float; returns [lo, hi] 95%."""
    ug = np.unique(groups); members = [np.where(groups == g)[0] for g in ug]
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([members[i] for i in pick])
        vals.append(fn(idx))
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def stat(x, groups, fn=np.median):
    x = np.asarray(x, float)
    return dict(value=float(fn(x)), ci=boot(lambda i: fn(x[i]), groups), n=int(len(x)))


def slope(x, y):
    x = x - x.mean(); return float((x * (y - y.mean())).sum() / (x * x).sum())


def slope_stat(x, y, groups):
    return dict(value=slope(x, y), ci=boot(lambda i: slope(x[i], y[i]), groups), n=int(len(x)))


def load(name):
    p = os.path.join(RUNS, name)
    return dict(np.load(p, allow_pickle=True)) if os.path.exists(p) else None


def gt_key(k):
    return np.round(k.astype(np.float64), 5).tobytes()


def step0(split, R):
    Fz = np.load(os.path.join(RUNS, f'flat_{split}.npz'))
    F = {k: Fz[k] for k in ['gt_ngt', 'gt_gt_kpts', 'gt_npred', 'gt_matched', 'gt_pred_kpts']}   # read once
    one = F['gt_ngt'] == 1
    idx = {gt_key(k): i for i, k in zip(np.where(one)[0], F['gt_gt_kpts'][one])}
    n = R['orig__n']; K = R['orig__k']
    found = same = 0; dk = []
    for w in range(len(n)):
        if not np.isfinite(R['gt'][w, 0, 0]):
            continue
        i = idx.get(gt_key(R['gt'][w]))
        if i is None:
            continue
        found += 1; same += int(n[w] == F['gt_npred'][i])
        if F['gt_matched'][i] and n[w] > 0:
            e = np.linalg.norm(K[w, :n[w]] - F['gt_pred_kpts'][i][None], axis=2).mean(1)
            dk.append(e.min() * 1000)
    dk = np.array(dk)
    return dict(windows=int(len(n)), paired=found, same_count_frac=same / max(found, 1),
                kpt_diff_mm_median=float(np.median(dk)) if len(dk) else None,
                kpt_diff_mm_p99=float(np.percentile(dk, 99)) if len(dk) else None, compared=int(len(dk)))


def centroid(R, cond):
    n = R[cond + '__n']; c = np.nanmean(R[cond + '__k'][:, 0], axis=1)   # top detection centroid
    return n, c


def top_action(R, cond):
    return np.nanargmax(np.nan_to_num(R[cond + '__p'][:, 0], nan=-1), axis=1)


def net_vs_gt(R):
    n, c = centroid(R, 'orig'); g = np.nanmean(R['gt'], 1); grp = R['file_idx']
    ok = (n >= 1) & np.isfinite(g[:, 0])
    return dict(detect_rate=float((n[np.isfinite(g[:, 0])] >= 1).mean()),
                abs_dx=stat(np.abs(c[ok, 0] - g[ok, 0]), grp[ok]),
                abs_dy=stat(np.abs(c[ok, 1] - g[ok, 1]), grp[ok]),
                bias_dx=float(np.median(c[ok, 0] - g[ok, 0])), bias_dy=float(np.median(c[ok, 1] - g[ok, 1])),
                action_acc=float((top_action(R, 'orig')[ok] == R['gt_action'][ok]).mean()))


def interventions(R):
    out = {}
    grp = R['file_idx']; g = np.nanmean(R['gt'], 1)
    n0, c0 = centroid(R, 'orig'); a0 = top_action(R, 'orig')
    base = np.isfinite(g[:, 0])
    for cond in [str(c) for c in R['conds'] if c != 'orig']:
        n1, c1 = centroid(R, cond); a1 = top_action(R, cond)
        both = base & (n0 == 1) & (n1 == 1)
        r = dict(detect_rate_orig=float((n0[base] >= 1).mean()), detect_rate=float((n1[base] >= 1).mean()),
                 n_both_single=int(both.sum()),
                 action_agree=float((a0[both] == a1[both]).mean()) if both.any() else None)
        b = both
        if cond in ('mirror', 'randperm', 'fgmirror'):
            r['slope_x_on_orig_x'] = slope_stat(c0[b, 0], c1[b, 0], grp[b])
            r['corr_x_gt'] = float(np.corrcoef(c1[b, 0], g[b, 0])[0, 1])
            r['corr_x_orig'] = float(np.corrcoef(c1[b, 0], c0[b, 0])[0, 1])
            r['abs_dy_change'] = stat(np.abs(c1[b, 1] - c0[b, 1]), grp[b])
            if cond in ('mirror', 'fgmirror'):
                r['abs_dx_vs_mirrored_gt'] = stat(np.abs(c1[b, 0] + g[b, 0]), grp[b])
                r['abs_dx_orig_vs_gt'] = stat(np.abs(c0[b, 0] - g[b, 0]), grp[b])
                # post hoc: persons far from the axis, where "flip" and "stay" are far apart
                far = b & (np.abs(g[:, 0]) > 1.0)
                if far.sum() > 20:
                    r['posthoc_far_abs_x_change'] = stat(np.abs(c1[far, 0] - c0[far, 0]), grp[far])
                    r['posthoc_far_abs_x_vs_flip'] = stat(np.abs(c1[far, 0] + c0[far, 0]), grp[far])
        if cond == 'freeze':
            r['centroid_shift_m'] = stat(np.linalg.norm(c1[b] - c0[b], axis=1), grp[b])
            acc = {}
            for k in range(8):
                s = base & (R['gt_action'] == k) & (n0 >= 1) & (n1 >= 1)
                acc[ACT[k]] = dict(orig=float((a0[s] == k).mean()), freeze=float((a1[s] == k).mean()), n=int(s.sum()))
            r['action_acc'] = acc
            for nm, ks in [('dynamic', DYN), ('static', STAT)]:
                s = base & np.isin(R['gt_action'], ks) & (n0 >= 1) & (n1 >= 1)
                r[f'acc_{nm}'] = dict(orig=float((a0[s] == R['gt_action'][s]).mean()),
                                      freeze=float((a1[s] == R['gt_action'][s]).mean()), n=int(s.sum()))
        out[cond] = r
    # azimuth steer (post hoc): expected dx = du * horizontal range of the original prediction
    xs, ys, gs = [], [], []
    for cond in [str(c) for c in R['conds'] if str(c).startswith('fgsteer')]:
        du = float(cond[7:]); n1, c1 = centroid(R, cond)
        b = base & (n0 == 1) & (n1 == 1)
        exp_dx = du * np.hypot(c0[b, 0], c0[b, 1])
        xs.append(exp_dx); ys.append(c1[b, 0] - c0[b, 0]); gs.append(grp[b])
        out[cond]['median_dx'] = float(np.median(c1[b, 0] - c0[b, 0])); out[cond]['median_expected_dx'] = float(np.median(exp_dx))
    if xs:
        x = np.concatenate(xs); y = np.concatenate(ys); gg = np.concatenate(gs)
        out['fgsteer_pooled'] = dict(slope_dx_on_expected=slope_stat(x, y, gg),
                                     median_ratio=stat(y / x, gg))
    # pooled range-shift slopes
    for pre in ['shift', 'fgshift']:
        xs, ys, yr, gs = [], [], [], []
        for cond in [str(c) for c in R['conds'] if str(c).startswith(pre) and str(c)[len(pre)] in '+-']:
            k = int(cond[len(pre):]); n1, c1 = centroid(R, cond)
            b = base & (n0 == 1) & (n1 == 1)
            d = k * BIN2 / 2
            xs.append(np.full(b.sum(), d)); ys.append(c1[b, 1] - c0[b, 1])
            yr.append(np.linalg.norm(c1[b] - ARR, axis=1) - np.linalg.norm(c0[b] - ARR, axis=1)); gs.append(grp[b])
            out[cond]['median_dy'] = float(np.median(c1[b, 1] - c0[b, 1])); out[cond]['applied_oneway_m'] = d
        if xs:
            x = np.concatenate(xs); gg = np.concatenate(gs); y = np.concatenate(ys)
            ds = np.unique(x)

            def med_slope(i):   # supplement, robust to outliers: slope through the per-shift medians
                return slope(ds, np.array([np.median(y[i][x[i] == d]) for d in ds]))
            out[f'{pre}_pooled'] = dict(slope_dy=slope_stat(x, y, gg),
                                        slope_dR=slope_stat(x, np.concatenate(yr), gg),
                                        median_slope_dy=dict(value=med_slope(np.arange(len(x))), ci=boot(med_slope, gg)))
    return out


def physics(P_cal, P_eval, R_nets):
    """P_cal: physics records used to pick phase sign / biases (train files); P_eval: evaluated (test files)."""
    okc = np.isfinite(P_cal['C'][:, 0])
    sign = 'neg' if np.median(P_cal['c_neg'][okc]) > np.median(P_cal['c_pos'][okc]) else 'pos'
    d_bias = float(np.median(P_cal['d_peak'][okc] - P_cal['d_gt'][okc]))
    pc = P_cal['pk_' + sign][okc]; Cc = P_cal['C'][okc]
    xb = float(np.median(pc[:, 0] - Cc[:, 0])); yb = float(np.median(pc[:, 1] - Cc[:, 1]))
    ok = np.isfinite(P_eval['C'][:, 0]); grp = P_eval['file_idx'][ok]
    C = P_eval['C'][ok]; p = P_eval['pk_' + sign][ok]
    res = dict(sign=sign, focus_pos=float(np.median(P_cal['c_pos'][okc])), focus_neg=float(np.median(P_cal['c_neg'][okc])),
               cal_bias=dict(d_two_way=d_bias, x=xb, y=yb),
               A1_range_oneway_abs_err=stat(np.abs(P_eval['d_peak'][ok] - P_eval['d_gt'][ok] - d_bias) / 2, grp),
               A2_abs_dx=stat(np.abs(p[:, 0] - xb - C[:, 0]), grp),
               A2_abs_dy=stat(np.abs(p[:, 1] - yb - C[:, 1]), grp),
               A2_abs_dx_p90=float(np.percentile(np.abs(p[:, 0] - xb - C[:, 0]), 90)),
               A2_corr_x=float(np.corrcoef(p[:, 0], C[:, 0])[0, 1]))
    # same frames for the networks
    key = {(int(f), int(t)): i for i, (f, t) in enumerate(zip(P_eval['file_idx'], P_eval['frame']))}
    for name, R in R_nets.items():
        n, c = centroid(R, 'orig')
        pairs = [(w, key.get((int(f), int(t)))) for w, (f, t) in enumerate(zip(R['file_idx'], R['frame']))]
        pairs = [(w, i) for w, i in pairs if i is not None and n[w] >= 1 and np.isfinite(P_eval['C'][i, 0])]
        w_, i_ = np.array(pairs).T
        Cn = P_eval['C'][i_]; pn = P_eval['pk_' + sign][i_]; gg = P_eval['file_idx'][i_]
        dnx = np.abs(c[w_, 0] - Cn[:, 0]); dpx = np.abs(pn[:, 0] - xb - Cn[:, 0])
        dny = np.abs(c[w_, 1] - Cn[:, 1]); dpy = np.abs(pn[:, 1] - yb - Cn[:, 1])
        res[f'same_frames_{name}'] = dict(
            n=int(len(w_)), net_abs_dx=stat(dnx, gg), phys_abs_dx=stat(dpx, gg),
            net_minus_phys_abs_dx=stat(dnx - dpx, gg), net_abs_dy=stat(dny, gg), phys_abs_dy=stat(dpy, gg),
            net_minus_phys_abs_dy=stat(dny - dpy, gg))
    return res


def main():
    out = {}
    nets = {}
    for split in ['time', 'subject']:
        for st in ['test', 'train']:
            R = load(f'r2_infer_{split}_{st}.npz')
            if R is None:
                continue
            for extra_name in ['fg', 'steer']:                 # conditions run separately on the same windows
                Rf = load(f'r2_infer_{split}_{st}_{extra_name}.npz')
                if Rf is None:
                    continue
                assert (Rf['frame'] == R['frame']).all() and (Rf['file_idx'] == R['file_idx']).all()
                same = np.isclose(np.nan_to_num(Rf['orig__k']), np.nan_to_num(R['orig__k']), atol=1e-4).all(axis=(1, 2, 3))
                print(f'{split} {st}: orig identical across the two runs in {same.mean():.4f} of windows')
                extra = [str(c) for c in Rf['conds'] if str(c) not in [str(x) for x in R['conds']]]
                for c in extra:
                    for s in ['n', 'k', 's', 'p']:
                        R[f'{c}__{s}'] = Rf[f'{c}__{s}']
                R['conds'] = np.array([str(x) for x in R['conds']] + extra)
            nets[f'{split}_{st}'] = R
            out[f'net_{split}_{st}'] = dict(step0=step0(split, R), vs_gt=net_vs_gt(R), interventions=interventions(R))
            print(split, st, json.dumps(out[f'net_{split}_{st}']['step0']), flush=True)
    for bg in ['bg', 'mean']:
        Pt = load(f'r2_phys_test_{bg}.npz'); Ptr = load(f'r2_phys_train_{bg}.npz')
        if Pt is None:
            continue
        cal = Ptr if Ptr is not None else Pt
        out[f'phys_test_{bg}'] = physics(cal, Pt, {k: v for k, v in nets.items() if k.endswith('_test')})
        out[f'phys_test_{bg}']['calibrated_on'] = 'train files' if Ptr is not None else 'test files (train not yet available)'
        if Ptr is not None:
            out[f'phys_train_{bg}'] = physics(Pt, Ptr, {k: v for k, v in nets.items() if k.endswith('_train')})
            out[f'phys_train_{bg}']['calibrated_on'] = 'test files'
    # control: the geometry-based beamformer on the same foreground interventions the networks received
    P0 = load('r2_phys_test_bg.npz')
    if P0 is not None:
        ok = np.isfinite(P0['C'][:, 0]); g = P0['file_idx'][ok]
        sgn = out.get('phys_test_bg', {}).get('sign', 'neg'); p0 = P0['pk_' + sgn][ok]; C = P0['C'][ok]
        ctl = {}
        for T in ['fgmirror', 'fgshift-40', 'fgshift+40']:
            P1 = load(f'r2_phys_test_bg_{T}.npz')
            if P1 is None:
                continue
            p1 = P1['pk_' + sgn][ok]
            ctl[T] = dict(slope_x_on_orig_x=slope_stat(p0[:, 0], p1[:, 0], g),
                          corr_x_gt=float(np.corrcoef(p1[:, 0], C[:, 0])[0, 1]),
                          median_dy=float(np.median(p1[:, 1] - p0[:, 1])),
                          median_two_way_peak_change=float(np.median(P1['d_peak'][ok] - P0['d_peak'][ok])))
        xs, ys, gs = [], [], []
        for T in ['fgsteer-0.1', 'fgsteer+0.1']:
            P1 = load(f'r2_phys_test_bg_{T}.npz')
            if P1 is None:
                continue
            p1 = P1['pk_' + sgn][ok]; du = float(T[7:])
            xs.append(du * np.hypot(p0[:, 0], p0[:, 1])); ys.append(p1[:, 0] - p0[:, 0]); gs.append(g)
            ctl[T] = dict(median_dx=float(np.median(p1[:, 0] - p0[:, 0])),
                          focus_ratio=float(np.median(P1['c_' + sgn][ok] / P0['c_' + sgn][ok])))
        if xs:
            ctl['fgsteer_pooled'] = dict(slope_dx_on_expected=slope_stat(np.concatenate(xs), np.concatenate(ys),
                                                                         np.concatenate(gs)))
        out['beamformer_intervention_control'] = ctl
    json.dump(out, open(OUT, 'w'), indent=1)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
