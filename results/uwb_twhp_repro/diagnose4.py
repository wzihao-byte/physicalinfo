"""E5: are predicted floor positions pulled toward positions that are frequent in training?

For each matched person, compare the training-position density at the predicted centroid with the
density at a null prediction that has the same horizontal error magnitude in a random direction
(GT + rotated error). If the model reads position from RF with direction-agnostic noise, the observed
log density should match the rotated null. A pull toward familiar floor positions makes the observed
log density higher than the null.

Usage: python -I diagnose4.py <runs_dir> <out_dir>
"""
import os
import sys
import json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diagnose as D  # noqa: E402
import diagnose2 as D2  # noqa: E402


def main(runs, out_dir):
    Ft, St = D.load(runs, 'time'); Fs, Ss = D.load(runs, 'subject')
    C = dict(np.load(f'{runs}/errors_cache.npz'))
    cg_t = Ft['gt_gt_kpts'].mean(1)
    out = {}
    rng = np.random.default_rng(0)
    for split, F, S in [('time', Ft, St), ('subject', Fs, Ss)]:
        if split == 'time':
            src = np.ones(len(cg_t), bool)
        else:
            has = np.zeros(St['seg_N'].shape[0], bool)
            np.logical_or.at(has, St['seg_of_row'], St['row_is_h1'])
            src = ~has[St['seg_of_row']]
        look = D2.density_map(cg_t[src][:, :2], sigma=1.0)
        m = C[split + '_matched']; cg = C[split + '_cg']; cp = C[split + '_cp']
        seg = S['seg_of_row']
        e = (cp - cg)[:, :2]
        th = rng.uniform(0, 2 * np.pi, len(e))
        rot = np.stack([e[:, 0] * np.cos(th) - e[:, 1] * np.sin(th), e[:, 0] * np.sin(th) + e[:, 1] * np.cos(th)], 1)
        eps = 1e-3
        ld_obs = np.log(look(cp[:, :2]) + eps); ld_null = np.log(look(cg[:, :2] + rot) + eps)
        ld_gt = np.log(look(cg[:, :2]) + eps)
        res = {}
        for name, sel in [('all', m), ('N1', m & (F['gt_ngt'] == 1)),
                          ('N1_static', m & (F['gt_ngt'] == 1) & np.isin(F['gt_gt_action'], [0, 1, 2])),
                          ('multi', m & (F['gt_ngt'] > 1)),
                          ('rare_gt_position', m & (ld_gt <= np.quantile(ld_gt[m], 0.25)))]:
            d = ld_obs[sel] - ld_null[sel]
            res[name] = dict(n=int(sel.sum()), mean_logdens_obs_minus_null=float(d.mean()),
                             ci=D.boot_ci(d, seg[sel]), frac_obs_gt_null=float((d > 0).mean()),
                             mean_logdens_gt=float(ld_gt[sel].mean()), mean_logdens_obs=float(ld_obs[sel].mean()),
                             mean_logdens_null=float(ld_null[sel].mean()),
                             median_horizontal_err_mm=float(np.median(np.linalg.norm(e[sel], axis=1)) * 1000))
        out[split] = res
        print(split, json.dumps({k: (round(v['mean_logdens_obs_minus_null'], 3), [round(x, 3) for x in v['ci']],
                                     round(v['frac_obs_gt_null'], 3)) for k, v in res.items()}))
    json.dump(out, open(f'{out_dir}/diagnose4.json', 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
