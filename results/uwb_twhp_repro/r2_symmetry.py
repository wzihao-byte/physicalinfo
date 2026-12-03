"""Post hoc check: is the real system mirror-symmetric enough for the channel-permutation mirror to look like a
real person standing at -x?  Uses only real recordings.

Per frame: foreground = profile - matched empty-room background; at the strongest range bin (+-5 bins) take the
64-channel amplitude vector (unit norm). For pairs of frames from different trials:
  same    : person at nearly the same floor position            -> ceiling of pattern similarity
  mirror  : person at nearly the mirrored position (x -> -x)    -> compare A with permuted B (mirror hypothesis)
                                                                  and with unpermuted B (no-symmetry reference)
If the mirror permutation reproduces how a real person at -x looks, corr(A, B[perm]) should approach the
same-position ceiling and exceed corr(A, B).

usage: python -I r2_symmetry.py <bg_npy> <mirror_perm.npy> <out_json> <mat dir>
"""
import os
import sys
import json
import numpy as np
import h5py

BG = np.load(sys.argv[1]); MX = np.load(sys.argv[2])[0]; OUT = sys.argv[3]; D = sys.argv[4]


def main():
    amps, pos, trial = [], [], []
    files = sorted(f for f in os.listdir(D) if f.endswith('.mat'))
    for ti, fn in enumerate(files):
        with h5py.File(os.path.join(D, fn), 'r') as f:
            s = np.asarray(f['radar_data_real'], np.float32) + 1j * np.asarray(f['radar_data_imag'], np.float32)
            joint = np.asarray(f['joint'], np.float32); conf = np.asarray(f['conf'], np.float32)
        for t in range(25, s.shape[0], 4):
            if conf[t].reshape(-1)[0] < 0.9:
                continue
            fg = s[t] - BG
            pk = int((np.abs(fg) ** 2).sum(0).argmax())
            a = np.sqrt((np.abs(fg[:, max(pk - 5, 0):pk + 6]) ** 2).sum(1))
            amps.append(a / np.linalg.norm(a))
            pos.append(joint[t, :, 0].reshape(16, 3, order='F').mean(0)); trial.append(ti)
    A = np.array(amps); P = np.array(pos); T = np.array(trial)
    rng = np.random.default_rng(0)
    res = {}
    same, mir, mir_raw = [], [], []
    idx = np.arange(len(A))
    for i in rng.choice(idx, size=min(4000, len(idx)), replace=False):
        other = T != T[i]
        d_same = np.hypot(P[:, 0] - P[i, 0], P[:, 1] - P[i, 1])
        d_mir = np.hypot(P[:, 0] + P[i, 0], P[:, 1] - P[i, 1])
        js = np.where(other & (d_same < 0.1))[0]
        if len(js):
            j = rng.choice(js); same.append(float(A[i] @ A[j]))
        if abs(P[i, 0]) > 0.4:
            jm = np.where(other & (d_mir < 0.1))[0]
            if len(jm):
                j = rng.choice(jm); mir.append(float(A[i] @ A[j][MX])); mir_raw.append(float(A[i] @ A[j]))
    for k, v in [('same_position', same), ('mirrored_position_with_perm', mir), ('mirrored_position_no_perm', mir_raw)]:
        v = np.array(v)
        res[k] = dict(n=int(len(v)), median_cos=float(np.median(v)), q25=float(np.percentile(v, 25)),
                      q75=float(np.percentile(v, 75)))
    # channel-gain symmetry: mean power of channel c vs its mirror partner over all frames
    pw = (A ** 2).mean(0); ratio_db = 10 * np.log10(pw / pw[MX])
    res['channel_power_ratio_to_mirror_partner_db'] = dict(median_abs=float(np.median(np.abs(ratio_db))),
                                                           max_abs=float(np.abs(ratio_db).max()))
    res['frames'] = int(len(A)); res['x_range'] = [float(np.percentile(P[:, 0], 5)), float(np.percentile(P[:, 0], 95))]
    json.dump(res, open(OUT, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
