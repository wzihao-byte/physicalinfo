"""Stage-1 diagnostic on the chips can: estimated normal tilt versus true surface orientation.

mmNorm's normal (Eq. 6) is a weighted sum of voxel->antenna vectors, so it can only point inside
the cone that the aperture subtends from the voxel. Prediction: for surface orientations theta
inside the specular-visible arc the estimated tilt phi follows theta; outside it phi saturates
near the arc edge instead of following the true surface.

For voxels that stage 2 kept (finite RSDF) in the mid-length slab, theta is the angle of the
voxel about the cylinder axis (= true normal direction of the nearest surface point) and
phi = atan2(n_x, n_z) of the estimated normal (sign chosen to point upward).
Usage: normal_tilt.py <scores.json> <out.json> <ext | nlos/ext> ...
"""
import json
import sys

import numpy as np

B0 = 'D:/rf_repro/data/mmnorm_sample/sample_data/001_chips_can/robot_collected/90_90_270/exp2/{}/processed/radars/77_ghz'
scores = json.load(open(sys.argv[1]))
out = {}
gt = np.load('D:/rf_repro/runs/chips_gt_meshtop.npy')
mid = np.percentile(gt[:, 1], [20, 80])
bins = np.arange(-70, 71, 10)
for arg in sys.argv[3:]:  # '<ext>' (LOS) or 'nlos/<ext>'
    los, ext = arg.split('/') if '/' in arg else ('los', arg)
    B = B0.format(los)
    s = scores[f'chips:{los}:{ext}']
    c = s['arc']['circle']
    xc, zc, R = c['xc'], c['zc'], c['R']
    d = np.load(f'{B}/sdf/sdf{ext}.npz')
    x, y, z = d['x_locs'], d['y_locs'], d['z_locs']
    yi = np.flatnonzero((y > mid[0]) & (y < mid[1]))
    rs = d['rsdf'][:, yi, :]
    nrm = d['normals'][:, yi, :, :]
    del d
    ii, jj, kk = np.nonzero(np.isfinite(rs))
    n = nrm[ii, jj, kk]
    ok = np.isfinite(n).all(1)
    ii, kk, n = ii[ok], kk[ok], n[ok]
    n = n * np.sign(n[:, 2:3] + 1e-12)
    X, Z = x[ii] - xc, z[kk] - zc
    r = np.hypot(X, Z)
    band = np.abs(r - R) < 0.015
    theta = np.degrees(np.arctan2(X, Z))[band]
    phi = np.degrees(np.arctan2(n[band, 0], n[band, 2]))
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (theta >= lo) & (theta < hi)
        if m.sum() >= 50:
            rows.append(dict(theta_bin=[int(lo), int(hi)], n=int(m.sum()), phi_median=float(np.median(phi[m])),
                             phi_p10=float(np.percentile(phi[m], 10)),
                             phi_p90=float(np.percentile(phi[m], 90))))
    out[arg] = dict(predicted=s['arc']['predicted'], n_vox=int(band.sum()), phi_overall_p02_p98=
                    [float(np.percentile(phi, 2)), float(np.percentile(phi, 98))], bins=rows)
    print(ext, 'pred', [round(v, 1) for v in s['arc']['predicted']], 'phi p2/p98', [round(v, 1) for v in out[arg]['phi_overall_p02_p98']])
    for rr in rows:
        print('   theta', rr['theta_bin'], 'n', rr['n'], 'phi med %.1f [%.1f, %.1f]' % (rr['phi_median'], rr['phi_p10'], rr['phi_p90']))
json.dump(out, open(sys.argv[2], 'w'), indent=1)
