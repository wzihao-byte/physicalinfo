"""Post hoc: estimate each channel's complex response h_c and build a hardware-consistent mirror.

Model: foreground of channel c for a point scatterer at P is  fg_c = h_c * A * exp(+j*2*pi*f0*d_c(P)/c0)
(the phase sign that focused in r2_physics). Mirroring the scene in x maps the ideal part of channel c to the
ideal part of channel MX[c], so a person at -x would give  fg'_c = (h_c / h_MX[c]) * fg_MX[c].
The plain permutation (r2_infer 'fgmirror') assumes h_c = h_MX[c]; r2_symmetry.py showed channel powers
differ from their mirror partners by a median 1.4 dB, so that assumption fails.

The complex h_c estimate turned out unstable (per-frame phase residual ~40 deg), so an amplitude-only
gain match is also built (gain_mirror.npy). h_c is estimated without mocap: at each frame's beamformer peak (from r2_phys_*_bg.npz), sample every channel at
its own two-way distance, remove the ideal phase, divide by the channel sum (removes A), and average over frames.
Then the amplitude-pattern test of r2_symmetry.py is repeated with the calibrated mirror.

usage: python -I r2_calmirror.py <data_info.mat> <phys_npz> <bg_npy> <mirror_perm.npy> <out_dir> <mat dir>
"""
import os
import sys
import json
import numpy as np
import h5py
import scipy.io as sio

INFO, PHYS, BGP, PERM, OUTD, D = sys.argv[1:7]
C0 = 299792458.0; D0, DD = 4.6875, 0.0234375


def main():
    info = sio.loadmat(INFO, squeeze_me=True, struct_as_record=False)['data_info']
    a = np.asarray(info.antenna_posi, np.float64); f0 = float(info.f0)
    T = a[0].T.copy(); R = a[1].T.copy(); T[:, 2] += 1.2; R[:, 2] += 1.2
    BG = np.load(BGP); MX = np.load(PERM)[0]
    Ph = np.load(PHYS)
    files = sorted(f for f in os.listdir(D) if f.endswith('.mat'))
    assert list(Ph['files']) == files
    V = []; pos = []; amps = []; trial = []
    for fi, fn in enumerate(files):
        sel = np.where(Ph['file_idx'] == fi)[0][::2]
        with h5py.File(os.path.join(D, fn), 'r') as f:
            s = np.asarray(f['radar_data_real'], np.float32) + 1j * np.asarray(f['radar_data_imag'], np.float32)
        for i in sel:
            t = int(Ph['frame'][i]); fg = s[t] - BG
            P = np.array([Ph['pk_neg'][i][0], Ph['pk_neg'][i][1], 1.0])
            d = np.linalg.norm(T - P, axis=1) + np.linalg.norm(R - P, axis=1)
            u = (d - D0) / DD; i0 = np.clip(np.floor(u).astype(int), 0, 510); w = u - i0
            val = fg[np.arange(64), i0] * (1 - w) + fg[np.arange(64), i0 + 1] * w
            v = val * np.exp(-1j * 2 * np.pi * f0 * d / C0)
            if np.abs(v.sum()) > 0:
                V.append(v / v.sum() * 64)
            pk = int((np.abs(fg) ** 2).sum(0).argmax())
            amps.append(fg[:, max(pk - 5, 0):pk + 6]); pos.append(Ph['C'][i]); trial.append(fi)
    V = np.array(V)
    h = np.median(V.real, 0) + 1j * np.median(V.imag, 0)
    # spread of the per-frame estimates: how stable is the channel response across positions
    resid_phase = np.angle(V / h[None])
    np.save(os.path.join(OUTD, 'hcal.npy'), h.astype(np.complex64))
    G = h / h[MX]                                    # fg'_c = G_c * fg_MX[c]
    # amplitude-only version: channel gain from mean foreground power near the echo peak (no phase model)
    pw = np.mean([(np.abs(x) ** 2).sum(1) / (np.abs(x) ** 2).sum() for x in amps], 0)
    Ga = np.sqrt(pw / pw[MX]); np.save(os.path.join(OUTD, 'gain_mirror.npy'), Ga.astype(np.float32))
    # amplitude-pattern test with plain and calibrated mirror
    rng = np.random.default_rng(0)
    P = np.array(pos); Tt = np.array(trial)

    def amp(x):
        a_ = np.sqrt((np.abs(x) ** 2).sum(1)); return a_ / np.linalg.norm(a_)
    A = np.array([amp(x) for x in amps])
    Acal = np.array([amp(G[:, None] * x[MX]) for x in amps])
    Again = np.array([amp(Ga[:, None] * x[MX]) for x in amps])
    same, plain, cal, raw, gain = [], [], [], [], []
    for i in rng.choice(len(A), size=min(4000, len(A)), replace=False):
        other = Tt != Tt[i]
        js = np.where(other & (np.hypot(P[:, 0] - P[i, 0], P[:, 1] - P[i, 1]) < 0.1))[0]
        if len(js):
            same.append(A[i] @ A[rng.choice(js)])
        if abs(P[i, 0]) > 0.4:
            jm = np.where(other & (np.hypot(P[:, 0] + P[i, 0], P[:, 1] - P[i, 1]) < 0.1))[0]
            if len(jm):
                j = rng.choice(jm)
                plain.append(A[i] @ A[j][MX]); cal.append(A[i] @ Acal[j]); raw.append(A[i] @ A[j])
                gain.append(A[i] @ Again[j])
    res = dict(frames_for_h=int(len(V)),
               h_abs_db_range=[float(20 * np.log10(np.abs(h).min())), float(20 * np.log10(np.abs(h).max()))],
               gain_to_partner_db_median_abs=float(np.median(np.abs(20 * np.log10(np.abs(G))))),
               phase_to_partner_deg_median_abs=float(np.median(np.abs(np.degrees(np.angle(G))))),
               per_frame_phase_resid_deg_median_abs=float(np.median(np.abs(np.degrees(resid_phase)))))
    for k, v in [('same_position', same), ('mirror_plain_perm', plain), ('mirror_calibrated', cal),
                 ('mirror_gain_matched', gain),
                 ('mirror_no_perm', raw)]:
        res[k] = dict(n=int(len(v)), median_cos=float(np.median(v)))
    json.dump(res, open(os.path.join(OUTD, 'r2_calmirror.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
