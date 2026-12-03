"""Follow-up checks added after the first diagnose.py pass (see report.md, "协议之外的追加检验").

  E1 person vs recording: difference-in-differences on identical frames. For every person in the 211
     H1 trials, the last-20% frames are scored by both released checkpoints (time-split model saw the
     first 80% of these recordings; subject-split model saw none of them). If being an unseen *person*
     matters, the subject-minus-time error increase should be larger for H1 than for the co-present
     subjects (H0, H2, H8, H14), who appear in other training recordings.
  E2 range dependence restricted to single-person windows (removes the multi-person layout confound).
  E3 position familiarity: miss rate and centroid error vs the density of training-set positions,
     stratified by slant range. RF-limited errors should follow range and shadowing; memorized-layout
     errors should follow how often the training set visited that floor position.

Usage: python -I diagnose2.py <runs_dir> <out_dir>
"""
import os
import sys
import json
import numpy as np
from scipy.ndimage import gaussian_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # -I drops the script dir
import diagnose as D  # noqa: E402


def key_rows(K):
    return [hash(k.tobytes()) for k in np.round(K.astype(np.float32), 5)]


def e1_did(Ft, St, Fs, Ss, Ct, Cs):
    # subject-split rows whose GT frame also exists in the time split (last 20% of each trial)
    ids_t = dict(zip(key_rows(Ft['gt_gt_kpts']), range(len(Ft['gt_sample']))))
    ks = key_rows(Fs['gt_gt_kpts'])
    pair = np.array([(i, ids_t.get(k, -1)) for i, k in enumerate(ks)])
    pair = pair[pair[:, 1] >= 0]
    a_s, a_t = pair[:, 0], pair[:, 1]
    both = Cs['subject_matched'][a_s] & Ct['time_matched'][a_t]
    h1 = Ss['row_is_h1'][a_s]
    seg = Ss['seg_of_row'][a_s]
    N = Fs['gt_ngt'][a_s]
    out = dict(n_pairs=int(len(pair)))
    for metric in ['mpjpe', 'root', 'ra']:
        es = Cs['subject_' + metric][a_s]; et = Ct['time_' + metric][a_t]
        d = es - et
        r = {}
        for name, sel in [('H1_all', h1), ('H1_multi', h1 & (N > 1)), ('cosubject_multi', ~h1 & (N > 1)),
                          ('H1_N1', h1 & (N == 1))]:
            s = sel & both
            r[name] = dict(n=int(s.sum()), time=float(et[s].mean()), subject=float(es[s].mean()),
                           delta=float(d[s].mean()), delta_ci=D.boot_ci(d[s], seg[s]))
        # within-trial contrast: per multi-person trial, delta(H1) - mean delta(co-subjects)
        dd = []
        for g in np.unique(seg[(N > 1) & both]):
            sg = (seg == g) & both
            if (sg & h1).sum() > 20 and (sg & ~h1).sum() > 20:
                dd.append(d[sg & h1].mean() - d[sg & ~h1].mean())
        dd = np.array(dd)
        rng = np.random.default_rng(0)
        bs = [rng.choice(dd, len(dd)).mean() for _ in range(2000)]
        r['within_trial_H1_minus_cosubject'] = dict(n_trials=int(len(dd)), mean=float(dd.mean()),
                                                     ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                                     frac_trials_H1_worse=float((dd > 0).mean()))
        out[metric] = r
    for name, sel in [('H1', h1), ('cosubject', ~h1)]:
        out['miss_' + name] = dict(time=float(100 * (1 - Ct['time_matched'][a_t][sel].mean())),
                                   subject=float(100 * (1 - Cs['subject_matched'][a_s][sel].mean())))
    return out


def e2_range_n1(F, S, C, split):
    m = C[split + '_matched']; N1 = F['gt_ngt'] == 1
    sel = m & N1
    R = C[split + '_R']; dc = C[split + '_dc']
    seg = S['seg_of_row']
    out = {}
    for name, acts in [('all_actions', range(8)), ('static', [0, 1, 2])]:
        s = sel & np.isin(F['gt_gt_action'], list(acts))
        X = R[s]; r = dict(n=int(s.sum()), R_pct=np.percentile(X, [5, 50, 95]).tolist())
        for ax, i in [('dx', 0), ('dy', 1), ('dz', 2)]:
            v = np.abs(dc[s, i])
            r['slope_' + ax] = dict(slope=float(np.polyfit(X, v, 1)[0]),
                                    ci=D.boot_ci(np.arange(s.sum()), seg[s],
                                                 fn=lambda idx: np.polyfit(X[idx], v[idx], 1)[0], B=300))
        bins = [1.5, 3.5, 4.5, 5.5, 6.5, 9]
        r['bins'] = [dict(R=[lo, hi], n=int(((X >= lo) & (X < hi)).sum()),
                          abs_dx=float(np.median(np.abs(dc[s, 0])[(X >= lo) & (X < hi)])),
                          abs_dy=float(np.median(np.abs(dc[s, 1])[(X >= lo) & (X < hi)])),
                          abs_dz=float(np.median(np.abs(dc[s, 2])[(X >= lo) & (X < hi)])))
                     for lo, hi in zip(bins[:-1], bins[1:]) if ((X >= lo) & (X < hi)).sum() > 200]
        out[name] = r
    return out


def density_map(xy, lo=(-3.0, 1.2), hi=(2.6, 8.8), step=0.1, sigma=1.5):
    nx = int(round((hi[0] - lo[0]) / step)); ny = int(round((hi[1] - lo[1]) / step))
    H, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=[nx, ny], range=[[lo[0], hi[0]], [lo[1], hi[1]]])
    H = gaussian_filter(H, sigma)
    H = H / H.sum() / (step * step)   # probability density per m^2

    def lookup(p):
        ix = np.clip(((p[:, 0] - lo[0]) / step).astype(int), 0, nx - 1)
        iy = np.clip(((p[:, 1] - lo[1]) / step).astype(int), 0, ny - 1)
        return H[ix, iy]
    return lookup


def e3_familiarity(Ft, St, F, S, C, split):
    # training-position proxy: time-split GT centroids (last 20% of each training recording).
    # subject split: drop every segment that contains H1 (those recordings are the test set).
    cg_t = Ft['gt_gt_kpts'].mean(1)
    if split == 'time':
        src = np.ones(len(cg_t), bool)
    else:
        seg_has_h1 = np.zeros(St['seg_N'].shape[0], bool)
        np.logical_or.at(seg_has_h1, St['seg_of_row'], St['row_is_h1'])
        src = ~seg_has_h1[St['seg_of_row']]
    look = density_map(cg_t[src][:, :2])
    cg = C[split + '_cg']; m = C[split + '_matched']; R = C[split + '_R']
    dens = look(cg[:, :2])
    seg = S['seg_of_row']
    q = np.quantile(dens, [0.1, 0.25, 0.5, 0.75])
    edges = np.r_[-np.inf, q, np.inf]
    names = ['<10%', '10-25%', '25-50%', '50-75%', '>75%']
    out = dict(density_quantiles=q.tolist())
    rows = []
    for k in range(5):
        sel = (dens > edges[k]) & (dens <= edges[k + 1])
        s = sel & m
        rows.append(dict(bin=names[k], n=int(sel.sum()), mean_R=float(R[sel].mean()),
                         miss=float(100 * (1 - m[sel].mean())), miss_ci=D.boot_ci((~m[sel]) * 100.0, seg[sel]),
                         root=float(C[split + '_root'][s].mean()), ra=float(C[split + '_ra'][s].mean()),
                         frac_multi=float((F['gt_ngt'][sel] > 1).mean()),
                         frac_walking=float((F['gt_gt_action'][sel] == 7).mean())))
    out['by_density'] = rows
    # stratified: within range bins, rare (bottom 25%) vs common (top 50%) positions
    strat = []
    for lo, hi in [(1.5, 4.0), (4.0, 5.0), (5.0, 6.0), (6.0, 9.0)]:
        rb = (R >= lo) & (R < hi)
        rare = rb & (dens <= q[1]); common = rb & (dens > q[2])
        if rare.sum() > 200 and common.sum() > 200:
            strat.append(dict(R=[lo, hi], n_rare=int(rare.sum()), n_common=int(common.sum()),
                              miss_rare=float(100 * (1 - m[rare].mean())), miss_common=float(100 * (1 - m[common].mean())),
                              root_rare=float(C[split + '_root'][rare & m].mean()),
                              root_common=float(C[split + '_root'][common & m].mean())))
    out['stratified_by_range'] = strat
    # same, restricted to single-person non-walking windows (no occlusion, mostly marked spots)
    s1 = (F['gt_ngt'] == 1)
    for nm, extra in [('N1', s1), ('N1_walking', s1 & (F['gt_gt_action'] == 7)),
                      ('multi', F['gt_ngt'] > 1)]:
        rare = extra & (dens <= q[1]); common = extra & (dens > q[2])
        out['rare_vs_common_' + nm] = dict(n_rare=int(rare.sum()), n_common=int(common.sum()),
                                           miss_rare=float(100 * (1 - m[rare].mean())) if rare.sum() else None,
                                           miss_common=float(100 * (1 - m[common].mean())) if common.sum() else None,
                                           root_rare=float(C[split + '_root'][rare & m].mean()) if (rare & m).sum() else None,
                                           root_common=float(C[split + '_root'][common & m].mean()) if (common & m).sum() else None,
                                           mean_R_rare=float(R[rare].mean()) if rare.sum() else None,
                                           mean_R_common=float(R[common].mean()) if common.sum() else None)
    return out


def main(runs, out_dir):
    Ft, St = D.load(runs, 'time'); Fs, Ss = D.load(runs, 'subject')
    C = dict(np.load(f'{runs}/errors_cache.npz'))
    R = {}
    R['E1_person_vs_recording'] = e1_did(Ft, St, Fs, Ss, C, C); print('E1 done', flush=True)
    for split, F, S in [('time', Ft, St), ('subject', Fs, Ss)]:
        R[split] = dict(E2_range_N1=e2_range_n1(F, S, C, split),
                        E3_familiarity=e3_familiarity(Ft, St, F, S, C, split))
        print(split, 'E2/E3 done', flush=True)
    json.dump(R, open(f'{out_dir}/diagnose2.json', 'w'), indent=1)
    print(json.dumps(R, indent=1)[:12000])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
