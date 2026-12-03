"""E4: what explains person misses and centroid errors in multi-person windows?

Added after diagnose.py/diagnose2.py showed (i) misses concentrate at rarely visited floor positions and
(ii) in the time split the person *in front* of another one is missed more often than the one behind,
the opposite of the shadowing prediction D4. Rare positions are mostly walking crossings, so the three
candidate explanations are entangled. This script separates them with a cell table and a logistic
regression (miss ~ shadowed + in_front + rare position + walking + slant range + N=3 + |azimuth|), with a
trial-cluster bootstrap for the coefficients.

Usage: python -I diagnose3.py <runs_dir> <out_dir>
"""
import os
import sys
import json
import numpy as np
import statsmodels.api as sm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diagnose as D  # noqa: E402
import diagnose2 as D2  # noqa: E402


def relations(F, C, split):
    s = F['gt_sample']; az = C[split + '_az_g'] if (split + '_az_g') in C else None
    cg = C[split + '_cg']
    az = np.degrees(np.arctan2(cg[:, 0], cg[:, 1])); R = C[split + '_R']
    multi = F['gt_ngt'] > 1
    rows = np.where(multi)[0]
    order = rows[np.argsort(s[rows], kind='stable')]
    groups = np.split(order, np.flatnonzero(np.diff(s[order])) + 1)
    daz = np.full(len(s), np.nan); dR = np.full(len(s), np.nan)
    for g in groups:
        for i in g:
            o = g[g != i]
            d = np.abs(az[o] - az[i]); k = o[np.argmin(d)]
            daz[i] = d.min(); dR[i] = R[i] - R[k]
    return daz, dR


def main(runs, out_dir):
    Ft, St = D.load(runs, 'time'); Fs, Ss = D.load(runs, 'subject')
    C = dict(np.load(f'{runs}/errors_cache.npz'))
    out = {}
    for split, F, S in [('time', Ft, St), ('subject', Fs, Ss)]:
        daz, dR = relations(F, C, split)
        # density from training-position proxy (same as diagnose2.e3_familiarity)
        cg_t = Ft['gt_gt_kpts'].mean(1)
        if split == 'time':
            src = np.ones(len(cg_t), bool)
        else:
            has = np.zeros(St['seg_N'].shape[0], bool)
            np.logical_or.at(has, St['seg_of_row'], St['row_is_h1'])
            src = ~has[St['seg_of_row']]
        look = D2.density_map(cg_t[src][:, :2])
        dens = look(C[split + '_cg'][:, :2])
        q25 = np.quantile(dens, 0.25)
        multi = F['gt_ngt'] > 1
        m = C[split + '_matched']
        behind = (daz < 10) & (dR > 0.3)
        front = (daz < 10) & (dR < -0.3)
        rare = dens <= q25
        walk = F['gt_gt_action'] == 7
        R = C[split + '_R']
        seg = S['seg_of_row']
        cells = []
        for rn, rv in [('common', ~rare), ('rare', rare)]:
            for wn, wv in [('static/other', ~walk), ('walking', walk)]:
                for reln, relv in [('behind<10deg', behind), ('front<10deg', front), ('clear', ~behind & ~front)]:
                    sel = multi & rv & wv & relv
                    if sel.sum() >= 200:
                        cells.append(dict(position=rn, action=wn, relation=reln, n=int(sel.sum()),
                                          n_trials=int(len(np.unique(seg[sel]))),
                                          miss=float(100 * (1 - m[sel].mean())),
                                          root=float(C[split + '_root'][sel & m].mean())))
        sel = np.where(multi)[0]
        cg = C[split + '_cg']
        abs_az = np.abs(np.degrees(np.arctan2(cg[:, 0], cg[:, 1])))
        # |azimuth|/10 deg: rare positions may sit at the beam edge, which is a physical (not memory) cause
        X = np.column_stack([behind[sel], front[sel], rare[sel], walk[sel], R[sel] - 5.0,
                             (F['gt_ngt'][sel] == 3), abs_az[sel] / 10.0]).astype(float)
        names = ['behind<10deg', 'front<10deg', 'rare_position', 'walking', 'range_minus_5m', 'N3',
                 'abs_azimuth_per_10deg']
        y = (~m[sel]).astype(float)
        Xc = sm.add_constant(X)
        fit = sm.Logit(y, Xc).fit(disp=0)
        coef = dict(zip(['const'] + names, fit.params.tolist()))
        # trial-cluster bootstrap
        rng = np.random.default_rng(0)
        g = seg[sel]; ug, inv = np.unique(g, return_inverse=True)
        idx_by = np.split(np.argsort(inv, kind='stable'), np.cumsum(np.bincount(inv))[:-1])
        bs = []
        for _ in range(200):
            pick = np.concatenate([idx_by[p] for p in rng.integers(0, len(ug), len(ug))])
            try:
                bs.append(sm.Logit(y[pick], Xc[pick]).fit(disp=0, maxiter=100).params)
            except Exception:
                pass
        bs = np.array(bs)
        ci = {n: [float(np.percentile(bs[:, i], 2.5)), float(np.percentile(bs[:, i], 97.5))]
              for i, n in enumerate(['const'] + names)}
        out[split] = dict(cells=cells, logit_coef=coef, logit_coef_ci=ci,
                          odds_ratio={k: float(np.exp(v)) for k, v in coef.items() if k != 'const'},
                          n_rows=int(len(sel)), n_trials=int(len(ug)), n_boot=int(len(bs)))
        print(split, json.dumps({k: (round(v, 2), [round(x, 2) for x in ci[k]]) for k, v in coef.items()}))
        for c in cells:
            print('  ', c)
    json.dump(out, open(f'{out_dir}/diagnose3.json', 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
