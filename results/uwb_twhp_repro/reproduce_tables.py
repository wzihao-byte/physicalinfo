"""Recompute the UWB-TWHP baseline tables from the released predictions.

Protocol from the dataset page (Evaluation Protocol):
  * pose: threshold 0.9 + 3D NMS already applied in the saved predictions; Hungarian matching on
    16-joint MPJPE, pairs > 500 mm rejected (saved match indices); MPJPE pooled over matched persons.
  * person detection: miss = FN/GT, false alarm = FP/Pred, F1 from recall/precision.
  * action detection: per class, predictions whose arg-max action is that class are ranked by
    objectness x action probability and greedily assigned to the nearest unmatched GT person of that
    class with MPJPE <= 500 mm. Counts pooled over classes.

Usage: python -I reproduce_tables.py <runs_dir> <out_json>
"""
import sys
import json
import numpy as np

ACTIONS = ['Sitting', 'Squatting', 'Standing', 'Punching', 'Kicking', 'Bending', 'Waving', 'Walking']

PUBLISHED = {
    'time': dict(mpjpe=61.682, miss=1.2819, fa=3.0202, a_miss=1.6125, a_fa=3.3449, a_f1=97.514,
                 byN={1: 59.04, 2: 67.576, 3: 57.267},
                 byA=[25.791, 31.509, 27.469, 53.849, 58.86, 71.285, 56.743, 123.52],
                 aF1=[99.709, 99.902, 99.135, 99.412, 98.912, 98.833, 99.01, 91.353]),
    'subject': dict(mpjpe=130.51, miss=4.3624, fa=4.4854, a_miss=32.671, a_fa=32.757, a_f1=67.286,
                    byN={1: 113.32, 2: 135.06, 3: 131.25},
                    byA=[130.12, 169.24, 77.591, 139.12, 102.07, 137.36, 132.74, 152.89],
                    aF1=[85.984, 89.554, 39.836, 47.061, 56.896, 55.99, 52.674, 84.936]),
}


def mpjpe(a, b):
    return np.linalg.norm(a - b, axis=-1).mean(-1)


def action_detection(F):
    """Class-wise greedy action detection. Returns per-class TP, #pred, #gt."""
    gs, ps = F['gt_sample'], F['fp_sample']
    # all predictions per sample = matched ones (in gt table) + unmatched ones (fp table)
    m = F['gt_matched']
    pred_sample = np.concatenate([gs[m], ps])
    pred_kpts = np.concatenate([F['gt_pred_kpts'][m], F['fp_pred_kpts']])
    pred_act = np.concatenate([F['gt_pred_action'][m], F['fp_pred_action']])
    pred_prob = np.concatenate([F['gt_pred_probs'][m], F['fp_pred_probs']])
    pred_score = np.concatenate([F['gt_pred_score'][m], F['fp_pred_score']])
    gt_act = F['gt_gt_action']
    tp = np.zeros(8, np.int64); npred = np.bincount(pred_act, minlength=8); ngt = np.bincount(gt_act, minlength=8)
    order_p = np.argsort(pred_sample, kind='stable'); order_g = np.argsort(gs, kind='stable')
    p_bounds = np.searchsorted(pred_sample[order_p], np.arange(F['n_samples'] + 1))
    g_bounds = np.searchsorted(gs[order_g], np.arange(F['n_samples'] + 1))
    for i in range(int(F['n_samples'])):
        pi = order_p[p_bounds[i]:p_bounds[i + 1]]; gi = order_g[g_bounds[i]:g_bounds[i + 1]]
        if len(pi) == 0 or len(gi) == 0:
            continue
        for c in np.intersect1d(pred_act[pi], gt_act[gi]):
            pc = pi[pred_act[pi] == c]; gc = gi[gt_act[gi] == c]
            conf = pred_score[pc] * pred_prob[pc, c]
            pc = pc[np.argsort(-conf, kind='stable')]
            used = np.zeros(len(gc), bool)
            for p in pc:
                e = mpjpe(pred_kpts[p][None], F['gt_gt_kpts'][gc])
                e[used] = np.inf
                k = int(np.argmin(e))
                if e[k] <= 0.5:
                    used[k] = True; tp[c] += 1
    return tp, npred, ngt


def prf(tp, npred, ngt):
    r = tp / ngt; p = tp / npred
    return dict(recall=100 * r, precision=100 * p, f1=100 * 2 * p * r / (p + r), miss=100 * (1 - r), fa=100 * (1 - p))


def main(runs, out_json):
    res = {}
    for split in ['time', 'subject']:
        F = dict(np.load(f'{runs}/flat_{split}.npz'))
        m = F['gt_matched']
        e = mpjpe(F['gt_pred_kpts'][m], F['gt_gt_kpts'][m]) * 1000
        n_gt = len(m); n_pred = int(m.sum() + len(F['fp_sample']))
        r = dict(n_windows=int(F['n_samples']), n_gt=n_gt, n_pred=n_pred,
                 mpjpe_pooled=float(e.mean()),
                 mpjpe_sample_mean_released=float(np.nanmean(F['sum_mpjpe_all']) * 1000),
                 person=prf(int(m.sum()), n_pred, n_gt))
        r['byN'] = {}
        for N in [1, 2, 3]:
            gsel = F['gt_ngt'] == N
            fsel = F['fp_ngt'] == N
            em = e[(F['gt_ngt'][m] == N)]
            tp = int((m & gsel).sum()); npd = tp + int(fsel.sum())
            r['byN'][N] = dict(mpjpe=float(em.mean()), **prf(tp, npd, int(gsel.sum())))
        tp, npd, ngt = action_detection(F)
        r['action'] = prf(tp.sum(), npd.sum(), ngt.sum())
        r['byA'] = {}
        for c in range(8):
            em = e[F['gt_gt_action'][m] == c]
            r['byA'][ACTIONS[c]] = dict(mpjpe=float(em.mean()), **prf(tp[c], npd[c], ngt[c]))
        res[split] = r
        P = PUBLISHED[split]
        print(f'== {split}: windows {r["n_windows"]}, GT persons {n_gt}, predictions {n_pred}')
        print(f'  MPJPE pooled {r["mpjpe_pooled"]:.3f} (pub {P["mpjpe"]}); released sample-mean {r["mpjpe_sample_mean_released"]:.3f}')
        print(f'  person miss {r["person"]["miss"]:.4f} (pub {P["miss"]})  FA {r["person"]["fa"]:.4f} (pub {P["fa"]})')
        print(f'  action miss {r["action"]["miss"]:.4f} (pub {P["a_miss"]})  FA {r["action"]["fa"]:.4f} (pub {P["a_fa"]})  F1 {r["action"]["f1"]:.3f} (pub {P["a_f1"]})')
        for N in [1, 2, 3]:
            print(f'  N{N}: MPJPE {r["byN"][N]["mpjpe"]:.3f} (pub {P["byN"][N]})  miss {r["byN"][N]["miss"]:.4f} FA {r["byN"][N]["fa"]:.4f}')
        for c in range(8):
            a = r['byA'][ACTIONS[c]]
            print(f'  A{c} {ACTIONS[c]:9s}: MPJPE {a["mpjpe"]:.3f} (pub {P["byA"][c]})  F1 {a["f1"]:.3f} (pub {P["aF1"][c]})')
    json.dump(res, open(out_json, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
