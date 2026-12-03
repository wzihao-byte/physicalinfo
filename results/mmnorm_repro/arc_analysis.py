"""Chips can (cylinder lying along y): which part of the circular cross-section is recovered,
and does it match the monostatic specular-visibility prediction from the aperture extent?

A surface point at angle theta from vertical (normal n = (sin t, 0, cos t)) returns energy to a
co-located TX/RX only if the radar sits on its normal line, i.e. at
    x_r = x_c + (z_r - z_c) * tan(theta).
So with TX x positions spanning [x0, x1] at height z_r, the predicted recoverable arc is
    theta in [atan((x0 - x_c)/(z_r - z_c)), atan((x1 - x_c)/(z_r - z_c))].
"""
import json
import sys

import numpy as np

LOCATION0 = np.array([0.42, -0.23, 0.23])


def fit_circle_xz(pts):
    """Algebraic circle fit in the x-z plane. Returns xc, zc, R."""
    x, z = pts[:, 0], pts[:, 2]
    A = np.stack([x, z, np.ones_like(x)], 1)
    b = x ** 2 + z ** 2
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    xc, zc = c[0] / 2, c[1] / 2
    return xc, zc, float(np.sqrt(c[2] + xc ** 2 + zc ** 2))


def predicted_arc(tx_xz, xc, zc):
    x0, x1 = tx_xz[:, 0].min(), tx_xz[:, 0].max()
    zr = float(np.median(tx_xz[:, 1]))
    h = zr - zc
    return np.degrees(np.arctan((x0 - xc) / h)), np.degrees(np.arctan((x1 - xc) / h))


def arc_stats(points, xc, zc, R, y_range, tol=0.006):
    """Angles of reconstructed points that lie near the cylinder (|r - R| < tol) in the y slab."""
    p = points[(points[:, 1] > y_range[0]) & (points[:, 1] < y_range[1])]
    if len(p) == 0:
        return dict(n=0)
    r = np.hypot(p[:, 0] - xc, p[:, 2] - zc)
    th = np.degrees(np.arctan2(p[:, 0] - xc, p[:, 2] - zc))
    on = np.abs(r - R) < tol
    out = dict(n=int(len(p)), frac_on_surface=float(on.mean()),
               radial_err_median_mm=float(np.median(np.abs(r - R)) * 1e3))
    if on.sum() > 10:
        out.update(theta_p02=float(np.percentile(th[on], 2)), theta_p98=float(np.percentile(th[on], 98)),
                   theta_hist_10deg=np.histogram(th[on], bins=np.arange(-90, 91, 10))[0].tolist())
    return out


if __name__ == '__main__':
    gt = np.load(sys.argv[1])                     # mesh-top GT points
    rec = np.load(sys.argv[2])['points']          # opt_output_optimization_result*.npz
    keep = np.load(sys.argv[3]) if len(sys.argv) > 4 else None
    corr = np.load(sys.argv[-1])                  # cached correlated poses (npz with 'poses')
    tx = corr['poses'][:, :3] - LOCATION0
    if keep is not None:
        tx = tx[keep]
    mid = np.percentile(gt[:, 1], [20, 80])
    xc, zc, R = fit_circle_xz(gt[(gt[:, 1] > mid[0]) & (gt[:, 1] < mid[1])])
    res = dict(circle=dict(xc=xc, zc=zc, R=R), predicted_arc_deg=predicted_arc(tx[:, [0, 2]], xc, zc),
               gt=arc_stats(gt, xc, zc, R, mid), rec=arc_stats(rec, xc, zc, R, mid))
    print(json.dumps(res, indent=1))
