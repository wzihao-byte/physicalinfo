"""Failure diagnosis of the released UWB-TWHP baseline predictions.

Questions (pre-stated in report.md before running):
  D1 held-out person: does the error rise only for H1, or also for seen co-present subjects in unseen trials?
  D2 position vs pose: how much of MPJPE is skeleton-centroid error, and along which axis
     (x azimuth, y range, z height)?
  D3 range dependence: array aperture 0.686 m in x and z at 2.5 GHz gives ~10 deg angular resolution
     versus 0.15 m range resolution, so if the model reads position from the array, the x error should
     grow with range while the y error should not.
  D4 inter-person shadowing: a person behind another one (smaller angle separation, larger range) should be
     missed or mislocated more often than the person in front, if failures follow propagation.
  D5 prior vs tracking: is the root-relative pose better than an action-conditioned mean pose, and does it
     follow within-trial limb motion (correlation, amplitude, lag)?
  D6 reliability: do objectness, action probability, or label-free temporal instability rank errors?

Usage: python -I diagnose.py <runs_dir> <out_dir>
"""
import sys
import json
import numpy as np
from scipy.stats import spearmanr, rankdata

ACTIONS = ['Sitting', 'Squatting', 'Standing', 'Punching', 'Kicking', 'Bending', 'Waving', 'Walking']
JOINTS = ['Head', 'Neck', 'Spine', 'Spine3', 'LArm', 'LForeArm', 'LHand', 'RArm', 'RForeArm', 'RHand',
          'LUpLeg', 'LLeg', 'LFoot', 'RUpLeg', 'RLeg', 'RFoot']
ARRAY_C = np.array([0.0, 0.0, 1.2])


def auroc(score, label):
    """P(score of positive > score of negative), ties counted half."""
    score = np.asarray(score, float); label = np.asarray(label, bool)
    n1, n0 = float(label.sum()), float((~label).sum())   # float: int32 overflow on Windows numpy
    if n1 == 0 or n0 == 0:
        return float('nan')
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_ci(x, groups, fn=np.mean, B=500, seed=0):
    """Cluster bootstrap over trial segments."""
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    idx_by = np.split(np.argsort(inv, kind='stable'), np.cumsum(np.bincount(inv))[:-1])
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(ug), len(ug))
        sel = np.concatenate([idx_by[p] for p in pick])
        out.append(fn(x[sel]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def procrustes_err(P, G):
    """Similarity Procrustes per row. P, G: [n,16,3]. Returns mean joint error after alignment."""
    mp, mg = P.mean(1, keepdims=True), G.mean(1, keepdims=True)
    X, Y = P - mp, G - mg
    H = np.einsum('nji,njk->nik', X, Y)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum('nij,njk->nik', U, Vt)))
    D = np.ones((len(P), 3)); D[:, 2] = d
    R = np.einsum('nij,nj,njk->nik', U, D, Vt)
    s = (S * D).sum(1) / (X ** 2).sum((1, 2))
    Xa = s[:, None, None] * np.einsum('nji,nik->njk', X, R)
    return np.linalg.norm(Xa - Y, axis=-1).mean(1)


def load(runs, split):
    F = dict(np.load(f'{runs}/flat_{split}.npz'))
    S = dict(np.load(f'{runs}/segments_{split}.npz'))
    return F, S


def per_row_errors(F):
    m = F['gt_matched']
    G = F['gt_gt_kpts'].astype(np.float64); P = F['gt_pred_kpts'].astype(np.float64)
    cg = G.mean(1); cp = P.mean(1)
    E = dict(matched=m, cg=cg, cp=cp)
    E['mpjpe'] = np.linalg.norm(P - G, axis=-1).mean(1) * 1000
    E['joint_ra'] = np.linalg.norm((P - cp[:, None]) - (G - cg[:, None]), axis=-1) * 1000
    E['ra'] = E['joint_ra'].mean(1)
    E['dc'] = (cp - cg) * 1000                       # centroid error vector, mm
    E['root'] = np.linalg.norm(E['dc'], axis=1)
    pa = np.full(len(m), np.nan); pa[m] = procrustes_err(P[m], G[m]) * 1000
    E['pa'] = pa
    rg = np.linalg.norm(cg - ARRAY_C, axis=1)       # slant range from array centre
    E['R'] = rg
    E['az_g'] = np.degrees(np.arctan2(cg[:, 0], cg[:, 1]))
    E['az_p'] = np.degrees(np.arctan2(cp[:, 0], cp[:, 1]))
    E['el_g'] = np.degrees(np.arctan2(cg[:, 2] - 1.2, np.hypot(cg[:, 0], cg[:, 1])))
    E['el_p'] = np.degrees(np.arctan2(cp[:, 2] - 1.2, np.hypot(cp[:, 0], cp[:, 1])))
    E['R_p'] = np.linalg.norm(cp - ARRAY_C, axis=1)
    return E


def summ(E, sel, groups):
    s = sel & E['matched']
    out = dict(n_gt=int(sel.sum()), miss=float(100 * (1 - E['matched'][sel].mean())),
               mpjpe=float(E['mpjpe'][s].mean()), root=float(E['root'][s].mean()),
               ra=float(E['ra'][s].mean()), pa=float(np.nanmean(E['pa'][s])),
               abs_dx=float(np.abs(E['dc'][s, 0]).mean()), abs_dy=float(np.abs(E['dc'][s, 1]).mean()),
               abs_dz=float(np.abs(E['dc'][s, 2]).mean()),
               bias_dx=float(E['dc'][s, 0].mean()), bias_dy=float(E['dc'][s, 1].mean()),
               bias_dz=float(E['dc'][s, 2].mean()))
    if s.sum() > 0:
        out['mpjpe_ci'] = boot_ci(E['mpjpe'][s], groups[s])
        out['root_ci'] = boot_ci(E['root'][s], groups[s])
        out['ra_ci'] = boot_ci(E['ra'][s], groups[s])
    return out


def d1_d2(F, S, E, split):
    res = {}
    seg = S['seg_of_row']; h1 = S['row_is_h1']
    res['all'] = summ(E, np.ones(len(seg), bool), seg)
    for N in [1, 2, 3]:
        res[f'N{N}'] = summ(E, F['gt_ngt'] == N, seg)
        if N > 1:
            res[f'N{N}_H1'] = summ(E, (F['gt_ngt'] == N) & h1, seg)
            res[f'N{N}_other'] = summ(E, (F['gt_ngt'] == N) & ~h1, seg)
    res['H1'] = summ(E, h1, seg)
    res['notH1'] = summ(E, ~h1, seg)
    if split == 'subject':
        # exclude the 16 H1-8-14 segments where the H1 slot was chosen with a small margin
        amb = np.isin(S['slot_cluster'][seg, 0], [46, 47]) | np.isin(S['slot_cluster'][seg, 1], [46, 47]) | \
            np.isin(S['slot_cluster'][seg, 2], [46, 47])
        res['multi_H1_excl_H1-8-14'] = summ(E, (F['gt_ngt'] > 1) & h1 & ~amb, seg)
        res['multi_other_excl_H1-8-14'] = summ(E, (F['gt_ngt'] > 1) & ~h1 & ~amb, seg)
    for c in range(8):
        res[f'A{c}_{ACTIONS[c]}'] = summ(E, F['gt_gt_action'] == c, seg)
    m = E['matched']
    res['per_joint_ra'] = {JOINTS[j]: float(E['joint_ra'][m, j].mean()) for j in range(16)}
    res['per_joint_abs'] = {JOINTS[j]: float(np.linalg.norm(F['gt_pred_kpts'][m, j] - F['gt_gt_kpts'][m, j],
                                                            axis=-1).mean() * 1000) for j in range(16)}
    # share of squared error explained by the centroid: MPJPE^2 ~ |dc|^2 + RA^2 (exact for mean squared error)
    P = F['gt_pred_kpts'][m].astype(float); G = F['gt_gt_kpts'][m].astype(float)
    mse = (np.linalg.norm(P - G, axis=-1) ** 2).mean(1)
    res['sq_err_share_centroid'] = float((np.linalg.norm(E['dc'][m] / 1000, axis=1) ** 2).sum() / mse.sum())
    return res


def d3_range(F, S, E):
    m = E['matched']
    bins = [1.5, 3, 4, 5, 6, 7, 9]
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (E['R'] >= lo) & (E['R'] < hi)
        s = sel & m
        if sel.sum() < 100:
            continue
        out.append(dict(R=[lo, hi], n=int(sel.sum()), miss=float(100 * (1 - m[sel].mean())),
                        abs_dx=float(np.median(np.abs(E['dc'][s, 0]))),
                        abs_dy=float(np.median(np.abs(E['dc'][s, 1]))),
                        abs_dz=float(np.median(np.abs(E['dc'][s, 2]))),
                        abs_daz_deg=float(np.median(np.abs(E['az_p'][s] - E['az_g'][s]))),
                        abs_del_deg=float(np.median(np.abs(E['el_p'][s] - E['el_g'][s]))),
                        abs_dR=float(np.median(np.abs(E['R_p'][s] - E['R'][s])) * 1000),
                        ra=float(E['ra'][s].mean()), mpjpe=float(E['mpjpe'][s].mean())))
    # slopes of |error| on range (OLS on matched rows, mm per m), with segment bootstrap
    seg = S['seg_of_row']
    X = E['R'][m]; res = dict(bins=out)
    for key, v in [('dx', np.abs(E['dc'][m, 0])), ('dy', np.abs(E['dc'][m, 1])), ('dz', np.abs(E['dc'][m, 2])),
                   ('dR', np.abs(E['R_p'][m] - E['R'][m]) * 1000), ('daz', np.abs(E['az_p'][m] - E['az_g'][m]))]:
        slope = np.polyfit(X, v, 1)[0]
        ci = boot_ci(np.arange(m.sum()), seg[m], fn=lambda idx: np.polyfit(X[idx], v[idx], 1)[0], B=200)
        res[f'slope_{key}'] = dict(slope=float(slope), ci=ci)
    return res


def d4_shadow(F, S, E):
    """For persons in multi-person windows: relation to the nearest other person in azimuth."""
    s = F['gt_sample']; m = E['matched']
    multi = F['gt_ngt'] > 1
    rows = np.where(multi)[0]
    first = {}
    order = rows[np.argsort(s[rows], kind='stable')]
    # group rows by sample
    samp = s[order]
    bounds = np.flatnonzero(np.diff(samp)) + 1
    groups = np.split(order, bounds)
    rel = np.full(len(s), np.nan); daz = np.full(len(s), np.nan); dR = np.full(len(s), np.nan)
    for g in groups:
        for i in g:
            others = g[g != i]
            d_az = np.abs(E['az_g'][others] - E['az_g'][i])
            k = others[np.argmin(d_az)]
            daz[i] = d_az.min(); dR[i] = E['R'][i] - E['R'][k]   # >0: i is behind k
    out = {}
    cats = {
        'behind, |daz|<10deg': (daz < 10) & (dR > 0.3),
        'front, |daz|<10deg': (daz < 10) & (dR < -0.3),
        'side-by-side range, |daz|<10deg, |dR|<=0.3': (daz < 10) & (np.abs(dR) <= 0.3),
        'behind, 10-20deg': (daz >= 10) & (daz < 20) & (dR > 0.3),
        'front, 10-20deg': (daz >= 10) & (daz < 20) & (dR < -0.3),
        'separated >=20deg': daz >= 20,
    }
    seg = S['seg_of_row']
    for k, c in cats.items():
        sel = multi & c
        if sel.sum() < 50:
            out[k] = dict(n=int(sel.sum())); continue
        ss = sel & m
        out[k] = dict(n=int(sel.sum()), n_segments=int(len(np.unique(seg[sel]))),
                      miss=float(100 * (1 - m[sel].mean())),
                      miss_ci=boot_ci((~m[sel]).astype(float) * 100, seg[sel]),
                      mpjpe=float(E['mpjpe'][ss].mean()), root=float(E['root'][ss].mean()),
                      ra=float(E['ra'][ss].mean()), mean_R=float(E['R'][sel].mean()))
    return out


def action_templates(Ft, St):
    """Action-conditioned mean root-relative pose from time-split GT of subjects other than H1."""
    G = Ft['gt_gt_kpts'].astype(float); c = G.mean(1, keepdims=True)
    rel = G - c
    T = np.zeros((8, 16, 3))
    keep = ~St['row_is_h1']
    for a in range(8):
        T[a] = rel[keep & (Ft['gt_gt_action'] == a)].mean(0)
    return T


def d5_prior(F, S, E, T):
    m = E['matched']
    G = F['gt_gt_kpts'][m].astype(float); P = F['gt_pred_kpts'][m].astype(float)
    rg = G - G.mean(1, keepdims=True); rp = P - P.mean(1, keepdims=True)
    ga = F['gt_gt_action'][m]; pa = F['gt_pred_action'][m]
    out = dict(model_ra=float(np.linalg.norm(rp - rg, axis=-1).mean()) * 1000,
               template_gt_action_ra=float(np.linalg.norm(T[ga] - rg, axis=-1).mean()) * 1000,
               template_pred_action_ra=float(np.linalg.norm(T[pa] - rg, axis=-1).mean()) * 1000)
    # within-segment tracking of limb motion for dynamic actions, single-person segments
    seg = S['seg_of_row'][m]
    N = F['gt_ngt'][m]
    track = {}
    joints = {'Punching': [6, 9], 'Waving': [6, 9], 'Kicking': [12, 15], 'Bending': [0, 1],
              'Squatting': [0, 1], 'Walking': [6, 9, 12, 15]}
    for aname, js in joints.items():
        a = ACTIONS.index(aname)
        cors, amps, lags = [], [], []
        for g in np.unique(seg[(ga == a) & (N == 1)]):
            idx = np.where(seg == g)[0]
            if len(idx) < 60:
                continue
            for j in js:
                for ax in range(3):
                    y = rg[idx, j, ax]; x = rp[idx, j, ax]
                    if y.std() < 0.02:     # require >=2 cm GT motion on this axis
                        continue
                    cors.append(np.corrcoef(x, y)[0, 1]); amps.append(x.std() / y.std())
                    # lag (frames) maximizing correlation; positive = prediction lags GT
                    best, bl = -2, 0
                    for L in range(-8, 13):
                        if L >= 0:
                            cc = np.corrcoef(x[L:], y[:len(y) - L])[0, 1]
                        else:
                            cc = np.corrcoef(x[:L], y[-L:])[0, 1]
                        if cc > best:
                            best, bl = cc, L
                    lags.append(bl)
        if cors:
            track[aname] = dict(n_series=len(cors), corr_median=float(np.median(cors)),
                                corr_iqr=[float(np.percentile(cors, 25)), float(np.percentile(cors, 75))],
                                amp_ratio_median=float(np.median(amps)), lag_median=float(np.median(lags)),
                                lag_iqr=[float(np.percentile(lags, 25)), float(np.percentile(lags, 75))])
    out['tracking'] = track
    # centroid lag during walking (single person)
    a = ACTIONS.index('Walking')
    lag_err = {}
    cg = E['cg'][m]; cp = E['cp'][m]
    for L in range(-6, 13):
        errs = []
        for g in np.unique(seg[(ga == a) & (N == 1)]):
            idx = np.where(seg == g)[0]
            if len(idx) < 40:
                continue
            if L >= 0:
                errs.append(np.linalg.norm(cp[idx][L:] - cg[idx][:len(idx) - L], axis=1))
            else:
                errs.append(np.linalg.norm(cp[idx][:L] - cg[idx][-L:], axis=1))
        lag_err[L] = float(np.concatenate(errs).mean() * 1000)
    out['walking_centroid_err_vs_lag'] = lag_err
    # walking: centroid error vs GT speed
    sp = np.full(m.sum(), np.nan)
    for g in np.unique(seg[(ga == a) & (N == 1)]):
        idx = np.where(seg == g)[0]
        if len(idx) < 3:
            continue
        v = np.gradient(cg[idx], axis=0) * 26.0
        sp[idx] = np.linalg.norm(v[:, :2], axis=1)
    ok = ~np.isnan(sp)
    rt = np.linalg.norm(cp - cg, axis=1) * 1000
    bins = [0, 0.3, 0.6, 0.9, 1.2, 1.6, 3]
    out['walking_err_vs_speed'] = [dict(speed=[lo, hi], n=int(((sp >= lo) & (sp < hi)).sum()),
                                        root=float(rt[ok & (sp >= lo) & (sp < hi)].mean()))
                                   for lo, hi in zip(bins[:-1], bins[1:]) if ((sp >= lo) & (sp < hi)).sum() > 100]
    return out


def d6_reliability(F, S, E):
    m = E['matched']
    out = {}
    tp_s = F['gt_pred_score'][m]; fp_s = F['fp_pred_score']
    out['objectness_auroc_tp_vs_fp'] = auroc(np.r_[tp_s, fp_s], np.r_[np.ones(len(tp_s)), np.zeros(len(fp_s))])
    out['objectness_quantiles_tp'] = np.percentile(tp_s, [5, 25, 50]).tolist()
    out['objectness_quantiles_fp'] = np.percentile(fp_s, [5, 25, 50]).tolist() if len(fp_s) else []
    big = E['mpjpe'][m] > 150
    out['frac_matched_mpjpe_gt150'] = float(big.mean())
    out['objectness_auroc_err_gt150'] = auroc(-tp_s, big)
    out['objectness_spearman_err'] = float(spearmanr(tp_s, E['mpjpe'][m]).correlation)
    probs = F['gt_pred_probs'][m]; conf = probs.max(1)
    corr = F['gt_pred_action'][m] == F['gt_gt_action'][m]
    out['action_acc_matched'] = float(corr.mean())
    out['action_maxprob_auroc_correct'] = auroc(conf, corr)
    bins = np.linspace(0, 1, 11); ece = 0; rel = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        b = (conf > lo) & (conf <= hi)
        if b.sum():
            ece += b.sum() / len(conf) * abs(corr[b].mean() - conf[b].mean())
            rel.append(dict(bin=[float(lo), float(hi)], n=int(b.sum()), acc=float(corr[b].mean()),
                            conf=float(conf[b].mean())))
    out['action_ece'] = float(ece); out['action_reliability'] = rel
    q = np.quantile(conf, 0.5)
    out['action_acc_top50pct_conf'] = float(corr[conf >= q].mean())
    out['action_acc_bottom50pct_conf'] = float(corr[conf < q].mean())
    # label-free temporal instability (single-person segments): deviation of prediction from its
    # own +-5-window median, centroid and root-relative pose
    seg = S['seg_of_row']; N1 = (F['gt_ngt'] == 1)
    inst = np.full(len(seg), np.nan)
    P = F['gt_pred_kpts'].astype(float)
    for g in np.unique(seg[N1]):
        idx = np.where((seg == g) & N1)[0]
        Pi = P[idx]
        ok = ~np.isnan(Pi[:, 0, 0])
        if ok.sum() < 11:
            continue
        ii = idx[ok]; Q = Pi[ok]
        med = np.stack([np.median(Q[max(0, t - 5):t + 6], 0) for t in range(len(Q))])
        inst[ii] = np.linalg.norm(Q - med, axis=-1).mean(1) * 1000
    s = m & N1 & ~np.isnan(inst)
    out['instability_spearman_err_N1'] = float(spearmanr(inst[s], E['mpjpe'][s]).correlation)
    out['instability_auroc_err_gt150_N1'] = auroc(inst[s], E['mpjpe'][s] > 150)
    out['objectness_auroc_err_gt150_N1'] = auroc(-F['gt_pred_score'][s], E['mpjpe'][s] > 150)
    out['frac_err_gt150_N1'] = float((E['mpjpe'][s] > 150).mean())
    # trial-level: does mean instability rank trial mean error?
    segs = np.unique(seg[s])
    ti = np.array([inst[s & (seg == g)].mean() for g in segs])
    te = np.array([E['mpjpe'][s & (seg == g)].mean() for g in segs])
    out['trial_instability_spearman_err_N1'] = float(spearmanr(ti, te).correlation)
    out['n_trials_N1'] = int(len(segs))
    return out


def paired_h1(runs, Et, Es, Ft, Fs, St, Ss):
    """Same H1 frames (last 20% of each H1 trial) scored by both checkpoints."""
    def key(K):
        return [hash(k.tobytes()) for k in np.round(K.astype(np.float32), 5)]
    selt = St['row_is_h1']; sels = Ss['row_is_h1']
    kt = key(Ft['gt_gt_kpts'][selt]); ks = key(Fs['gt_gt_kpts'][sels])
    ids = dict(zip(ks, np.where(sels)[0]))
    pairs = [(i, ids.get(k)) for i, k in zip(np.where(selt)[0], kt)]
    pairs = np.array([(a, b) for a, b in pairs if b is not None])
    both = Et['matched'][pairs[:, 0]] & Es['matched'][pairs[:, 1]]
    a, b = pairs[both, 0], pairs[both, 1]
    out = dict(n_h1_rows_time=int(selt.sum()), n_paired=int(len(pairs)), n_both_matched=int(both.sum()))
    for k in ['mpjpe', 'root', 'ra']:
        out[k] = dict(time_model=float(Et[k][a].mean()), subject_model=float(Es[k][b].mean()))
    for ax, i in zip(['dx', 'dy', 'dz'], range(3)):
        out['abs_' + ax] = dict(time_model=float(np.abs(Et['dc'][a, i]).mean()),
                                subject_model=float(np.abs(Es['dc'][b, i]).mean()))
    out['miss_time_model'] = float(100 * (1 - Et['matched'][pairs[:, 0]].mean()))
    out['miss_subject_model'] = float(100 * (1 - Es['matched'][pairs[:, 1]].mean()))
    for N in [1, 2, 3]:
        sel = Ft['gt_ngt'][a] == N
        out[f'N{N}'] = dict(n=int(sel.sum()), time_mpjpe=float(Et['mpjpe'][a[sel]].mean()),
                            subject_mpjpe=float(Es['mpjpe'][b[sel]].mean()),
                            time_root=float(Et['root'][a[sel]].mean()), subject_root=float(Es['root'][b[sel]].mean()),
                            time_ra=float(Et['ra'][a[sel]].mean()), subject_ra=float(Es['ra'][b[sel]].mean()))
    return out


def main(runs, out_dir):
    Ft, St = load(runs, 'time'); Fs, Ss = load(runs, 'subject')
    Et = per_row_errors(Ft); Es = per_row_errors(Fs)
    T = action_templates(Ft, St)
    R = {}
    for split, F, S, E in [('time', Ft, St, Et), ('subject', Fs, Ss, Es)]:
        r = {}
        r['D1_D2'] = d1_d2(F, S, E, split); print(split, 'D1/D2 done', flush=True)
        r['D3_range'] = d3_range(F, S, E); print(split, 'D3 done', flush=True)
        r['D4_shadow'] = d4_shadow(F, S, E); print(split, 'D4 done', flush=True)
        r['D5_prior'] = d5_prior(F, S, E, T); print(split, 'D5 done', flush=True)
        r['D6_reliability'] = d6_reliability(F, S, E); print(split, 'D6 done', flush=True)
        R[split] = r
    R['paired_H1_frames'] = paired_h1(runs, Et, Es, Ft, Fs, St, Ss)
    json.dump(R, open(f'{out_dir}/diagnose.json', 'w'), indent=1)
    np.savez_compressed(f'{runs}/errors_cache.npz', **{f'{s}_{k}': v for s, E in [('time', Et), ('subject', Es)]
                                                     for k, v in E.items() if k != 'joint_ra'})
    print(json.dumps(R['paired_H1_frames'], indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
