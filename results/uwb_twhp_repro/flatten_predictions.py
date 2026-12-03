"""Flatten the released UWB-TWHP baseline predictions into per-person tables.

Input: results_under_the_{time,subject}-based_split/inference_predictions.mat from
https://github.com/Toby154/UWB-TWHP_baseline (branch `action`, commit 68eff3c).
Each .mat holds N x 1 cell arrays, one cell per 26-frame radar window.

Output (one npz per split):
  gt_*   : one row per valid GT person (sample index, slot order inside the window,
           keypoints, action, matched prediction keypoints/score/action/probs or NaN)
  fp_*   : one row per unmatched prediction (false alarm)
Slot order follows the person order in the source .mat file (test.py keeps it).

Usage: python -I flatten_predictions.py <baseline_repo_dir> <out_dir>
"""
import sys
import os
import numpy as np
import scipy.io as sio


def cell(d, k):
    return d[k].ravel()


def as2(a, cols):
    a = np.asarray(a)
    if a.size == 0:
        return np.zeros((0, cols), np.float32)
    return a.reshape(-1, cols)


def flatten(split_dir, out_path):
    d = sio.loadmat(os.path.join(split_dir, 'inference_predictions.mat'))
    s = sio.loadmat(os.path.join(split_dir, 'inference_summary.mat'))
    n = len(cell(d, 'gt_kpts_all'))
    rows = dict(sample=[], slot=[], ngt=[], npred=[], gt_kpts=[], gt_action=[],
                matched=[], pred_kpts=[], pred_score=[], pred_action=[], pred_probs=[],
                pred_rank=[])
    fps = dict(sample=[], ngt=[], npred=[], pred_kpts=[], pred_score=[], pred_action=[],
               pred_probs=[], pred_rank=[])
    G = cell(d, 'gt_kpts_all'); P = cell(d, 'pred_kpts_all'); PS = cell(d, 'pred_scores_all')
    GA = cell(d, 'gt_actions_all'); PA = cell(d, 'pred_actions_all'); PP = cell(d, 'pred_action_probs_all')
    PM = cell(d, 'pred_match_idx_all'); GM = cell(d, 'gt_match_idx_all')
    for i in range(n):
        g = as2(G[i], 48).reshape(-1, 16, 3)
        p = as2(P[i], 48).reshape(-1, 16, 3)
        ps = np.asarray(PS[i], np.float32).ravel()
        ga = np.asarray(GA[i]).ravel().astype(np.int32)
        pa = np.asarray(PA[i]).ravel().astype(np.int32)
        pp = as2(PP[i], 8)
        pm = np.asarray(PM[i]).ravel().astype(np.int64)
        gm = np.asarray(GM[i]).ravel().astype(np.int64)
        ng, npd = len(g), len(p)
        assert len(ps) == npd and len(pa) == npd and len(pp) == npd and len(ga) == ng
        g2p = {int(b): int(a) for a, b in zip(pm, gm)}
        for j in range(ng):
            rows['sample'].append(i); rows['slot'].append(j); rows['ngt'].append(ng); rows['npred'].append(npd)
            rows['gt_kpts'].append(g[j]); rows['gt_action'].append(ga[j])
            if j in g2p:
                k = g2p[j]
                rows['matched'].append(True); rows['pred_kpts'].append(p[k]); rows['pred_score'].append(ps[k])
                rows['pred_action'].append(pa[k]); rows['pred_probs'].append(pp[k]); rows['pred_rank'].append(k)
            else:
                rows['matched'].append(False); rows['pred_kpts'].append(np.full((16, 3), np.nan, np.float32))
                rows['pred_score'].append(np.nan); rows['pred_action'].append(-1)
                rows['pred_probs'].append(np.full(8, np.nan, np.float32)); rows['pred_rank'].append(-1)
        matched_p = set(int(a) for a in pm)
        for k in range(npd):
            if k in matched_p:
                continue
            fps['sample'].append(i); fps['ngt'].append(ng); fps['npred'].append(npd)
            fps['pred_kpts'].append(p[k]); fps['pred_score'].append(ps[k]); fps['pred_action'].append(pa[k])
            fps['pred_probs'].append(pp[k]); fps['pred_rank'].append(k)
    out = {('gt_' + k): np.asarray(v) for k, v in rows.items()}
    out.update({('fp_' + k): np.asarray(v) for k, v in fps.items()})
    for k in ['mpjpe_all', 'pred_count_all', 'gt_count_all', 'matched_count_all', 'fp_count_all',
              'fn_count_all', 'n_list_all']:
        out['sum_' + k] = s[k].ravel()
    out['n_samples'] = np.int64(n)
    np.savez_compressed(out_path, **out)
    print(out_path, 'samples', n, 'gt persons', len(rows['sample']), 'unmatched preds', len(fps['sample']))


if __name__ == '__main__':
    repo, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    for split in ['time', 'subject']:
        flatten(os.path.join(repo, f'results_under_the_{split}-based_split'),
                os.path.join(out_dir, f'flat_{split}.npz'))
