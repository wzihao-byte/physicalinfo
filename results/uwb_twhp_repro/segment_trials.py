"""Recover trial segments and the held-out subject (H1) from the released GT skeletons.

The released predictions are stored per window with no file name. The test loader walks the files in
`os.listdir` order with stride-1 windows and `shuffle=False`, so each trial is a contiguous run of
windows. The NOKOV skeleton keeps rigid bone lengths fixed within a recording (consecutive windows
differ by <0.2 mm at the median), so a bone-length vector tags a person within one calibration.

Segment boundary between window i and i+1: person count changes, any slot's action changes, any slot's
rigid bone-length vector changes by >3 mm, or any slot's root moves >0.25 m.

Calibrations: rigid bone vectors of all (segment, slot) pairs of both splits are clustered (single
linkage, Chebyshev 2 mm). The mocap skeleton is re-calibrated between sessions, so one subject can own
several clusters. Slot order follows the mocap body order (dataset_build.m reorders actions to it), not
necessarily the subject order in the file name.

H1: every subject-split test trial contains H1 exactly once. In each subject-split segment the slot
whose bone vector is closest to H1's single-person signature is taken as H1. The choice is verified
against the official inventory: the multiset of (person count, H1 action, other actions) must equal the
one implied by file_range_lookup.csv for trials containing H1. Time-split rows are tagged H1 when their
calibration cluster is one of the H1 clusters found in the subject split.

Usage: python -I segment_trials.py <runs_dir> <file_range_lookup.csv>
Writes <runs_dir>/segments_{split}.npz
"""
import sys
import re
import csv
import collections
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

# rigid segments only; spine3-spine flexes by several mm within a trial and is excluded
BONES = [(4, 5), (5, 6), (10, 11), (11, 12), (10, 13), (0, 1), (1, 3)]


def bone_vec(K):
    return np.stack([np.linalg.norm(K[:, a] - K[:, b], axis=-1) for a, b in BONES], 1) * 1000


def segment(F):
    s, sl, K, A = F['gt_sample'], F['gt_slot'], F['gt_gt_kpts'], F['gt_gt_action']
    n = int(F['n_samples'])
    assert np.all(np.diff(s) >= 0)
    bl = bone_vec(K)
    root = K[:, [2, 3, 10, 13]].mean(1)
    first = np.searchsorted(s, np.arange(n))
    cnt = np.bincount(s, minlength=n)
    boundary = np.zeros(n, bool); boundary[0] = True
    for i in range(1, n):
        if cnt[i] != cnt[i - 1] or cnt[i] == 0:
            boundary[i] = True; continue
        a = slice(first[i - 1], first[i - 1] + cnt[i - 1]); b = slice(first[i], first[i] + cnt[i])
        if (np.any(A[a] != A[b]) or np.abs(bl[a] - bl[b]).max() > 3.0 or
                np.linalg.norm(root[a] - root[b], axis=1).max() > 0.25):
            boundary[i] = True
    seg_of_sample = np.cumsum(boundary) - 1
    seg_start = np.where(boundary)[0]
    seg_len = np.diff(np.append(seg_start, n))
    seg_rows = seg_of_sample[s]
    segs = []
    for g in range(len(seg_start)):
        rows = np.arange(first[seg_start[g]], first[seg_start[g]] + cnt[seg_start[g]] * seg_len[g])
        assert np.all(seg_rows[rows] == g)
        N = int(cnt[seg_start[g]])
        slots = []
        for j in range(N):
            r = rows[sl[rows] == j]
            slots.append(dict(bone=np.median(bl[r], 0), action=int(A[r[0]])))
        segs.append(dict(N=N, start=int(seg_start[g]), length=int(seg_len[g]), slots=slots))
    return seg_of_sample, segs


def main(runs, lookup):
    data = {}
    for split in ['time', 'subject']:
        F = dict(np.load(f'{runs}/flat_{split}.npz'))
        sos, segs = segment(F)
        data[split] = [F, sos, segs]
        print(split, 'segments', len(segs), 'by N', dict(collections.Counter(g['N'] for g in segs)))
    vecs, owners = [], []
    for split in data:
        for gi, g in enumerate(data[split][2]):
            for j, sl in enumerate(g['slots']):
                vecs.append(sl['bone']); owners.append((split, gi, j))
    vecs = np.array(vecs)
    lab = fcluster(linkage(vecs, method='single', metric='chebyshev'), t=2.0, criterion='distance') - 1
    print('calibration clusters', lab.max() + 1)
    for (sp, gi, j), c in zip(owners, lab):
        data[sp][2][gi]['slots'][j]['cluster'] = int(c)

    # H1 signature: the single-person subject-split trials are all N1_H1_*
    segs_s = data['subject'][2]
    h1_sig = np.median([g['slots'][0]['bone'] for g in segs_s if g['N'] == 1], 0)
    h1_clusters = set()
    h1_slot = []
    for g in segs_s:
        d = [np.abs(sl['bone'] - h1_sig).max() for sl in g['slots']]
        j = int(np.argmin(d)); h1_slot.append(j)
        h1_clusters.add(g['slots'][j]['cluster'])
        srt = sorted(d)
        if len(srt) > 1 and srt[1] - srt[0] < 10:
            print('  warning: ambiguous H1 slot', g['N'], [round(x, 1) for x in d])
    print('H1 clusters', sorted(h1_clusters), 'H1 signature', h1_sig.round(1))
    # verify against inventory
    inv = collections.Counter()
    for r in csv.DictReader(open(lookup)):
        m = re.match(r'N(\d)_H([\d-]+)_A([\d-]+)_C(\d+)', r['file_name'])
        hs = [int(x) for x in m.group(2).split('-')]; acts = [int(x) for x in m.group(3).split('-')]
        if 1 in hs:
            k = hs.index(1)
            inv[(len(hs), acts[k], tuple(sorted(acts[:k] + acts[k + 1:])))] += 1
    obs = collections.Counter()
    for g, j in zip(segs_s, h1_slot):
        acts = [sl['action'] for sl in g['slots']]
        obs[(g['N'], acts[j], tuple(sorted(acts[:j] + acts[j + 1:])))] += 1
    print('inventory check (subject split): match', sum((inv & obs).values()), 'of', sum(inv.values()),
          '| missing', dict(inv - obs), '| extra', dict(obs - inv))
    # time split: tag H1 rows by cluster; check the same inventory multiset
    obs_t = collections.Counter()
    for g in data['time'][2]:
        js = [j for j, sl in enumerate(g['slots']) if sl['cluster'] in h1_clusters]
        if len(js) == 1:
            j = js[0]; acts = [sl['action'] for sl in g['slots']]
            obs_t[(g['N'], acts[j], tuple(sorted(acts[:j] + acts[j + 1:])))] += 1
        elif len(js) > 1:
            print('  warning: several H1 slots in a time-split segment')
    print('inventory check (time split H1 trials): match', sum((inv & obs_t).values()), 'of', sum(inv.values()),
          '| missing', dict(inv - obs_t), '| extra', dict(obs_t - inv))

    for split in data:
        F, sos, segs = data[split]
        seg_of_row = sos[F['gt_sample']]
        slot_cluster = np.array([[sl['cluster'] for sl in g['slots']] + [-1] * (3 - g['N']) for g in segs])
        slot_is_h1 = np.isin(slot_cluster, list(h1_clusters))
        slot_bone = np.full((len(segs), 3, len(BONES)), np.nan)
        for gi, g in enumerate(segs):
            for j, sl in enumerate(g['slots']):
                slot_bone[gi, j] = sl['bone']
        np.savez_compressed(
            f'{runs}/segments_{split}.npz', seg_of_sample=sos, seg_of_row=seg_of_row,
            row_cluster=slot_cluster[seg_of_row, F['gt_slot']],
            row_is_h1=slot_is_h1[seg_of_row, F['gt_slot']],
            seg_N=np.array([g['N'] for g in segs]), seg_start=np.array([g['start'] for g in segs]),
            seg_len=np.array([g['length'] for g in segs]), slot_cluster=slot_cluster, slot_bone=slot_bone,
            seg_actions=np.array([[sl['action'] for sl in g['slots']] + [-1] * (3 - g['N']) for g in segs]))
        print(split, 'H1 rows', int(slot_is_h1[seg_of_row, F['gt_slot']].sum()), 'of', len(seg_of_row))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
