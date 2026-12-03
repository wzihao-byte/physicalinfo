"""Score finished mmNorm runs and locate where geometry is lost.

For every run (object, LOS/NLOS, ext):
  * mmNorm final points: paper protocol (p80 vertical shift, tau 1.5 cm), absolute coordinates,
    and a strict tau of 5 mm.
  * SAR-threshold baseline from the same run's stage-1 image (0.2 x max; chosen post hoc on the
    spoon, so it is a reference, not a tuned competitor).
  * Chips can only: angular coverage of the cylinder cross-section at three stages,
      SAR     : x columns whose peak |S| (over z, mid-length y slab) exceeds 0.2 x global max
      binary  : x columns containing a voxel kept by stage 2 (Li threshold + component filter)
      final   : x columns containing a final mmNorm point
    converted to angle by theta = asin((x - x_c)/R). Horizontal position is used because SAR
    horizontal resolution is ~mm while depth is smeared over centimetres.
Usage: score_runs.py <out.json> <obj>:<los>:<ext> ...
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arc_analysis import arc_stats, fit_circle_xz, predicted_arc  # noqa: E402
from eval_recon import LOCATION0, backprojection_points, evaluate, fscore  # noqa: E402

ROOT = 'D:/rf_repro/data/mmnorm_sample/sample_data'
OBJ = {'chips': ('001_chips_can', '90_90_270'), 'spoon': ('031_spoon', '180_180_180')}
GT = {'chips': 'D:/rf_repro/runs/chips_gt_meshtop.npy', 'spoon': 'D:/rf_repro/runs/spoon_gt_meshtop.npy'}
GT_DEPTH = {'chips': 'D:/rf_repro/runs/chips_gt_depth.npy', 'spoon': 'D:/rf_repro/runs/spoon_gt_depth.npy'}


def theta_coverage(xcols_covered, xc, R, step=0.002):
    """Return covered angular interval list and total covered degrees from covered x bins."""
    xs = np.arange(xc - R, xc + R, step) + step / 2
    th = np.degrees(np.arcsin(np.clip((xs - xc) / R, -1, 1)))
    cov = np.array([xcols_covered(x0 - step / 2, x0 + step / 2) for x0 in xs])
    edges = np.degrees(np.arcsin(np.clip((np.append(xs - step / 2, xs[-1] + step / 2) - xc) / R, -1, 1)))
    width = float(np.sum(np.diff(edges)[cov]))
    lo = float(th[cov].min()) if cov.any() else None
    hi = float(th[cov].max()) if cov.any() else None
    return dict(covered_deg=width, theta_min=lo, theta_max=hi, profile=cov.astype(int).tolist())


def column_profile(p_mid, dz, xc, zc, R, step=0.002, tol=0.003):
    """Per x column: top reconstructed z (after the paper's vertical shift dz) minus the true
    circle height. Columns with |error| < tol count as correctly recovered."""
    rows = []
    for x0 in np.arange(xc - R, xc + R - step / 2, step):
        xm = x0 + step / 2
        m = (p_mid[:, 0] >= x0) & (p_mid[:, 0] < x0 + step)
        th = float(np.degrees(np.arcsin(np.clip((xm - xc) / R, -1, 1))))
        zgt = zc + np.sqrt(max(R ** 2 - (xm - xc) ** 2, 0))
        err = float(p_mid[m, 2].max() + dz - zgt) if m.any() else None  # noqa: E501
        rows.append(dict(theta=th, err_mm=None if err is None else err * 1e3))
    good = [r['theta'] for r in rows if r['err_mm'] is not None and abs(r['err_mm']) < tol * 1e3]
    return dict(rows=rows, correct_theta_min=min(good) if good else None, correct_theta_max=max(good) if good else None,
                n_correct=len(good), n_present=sum(r['err_mm'] is not None for r in rows), n_cols=len(rows))


def score(obj, los, ext):
    oid, ang = OBJ[obj]
    base = f'{ROOT}/{oid}/robot_collected/{ang}/exp2/{los}/processed/radars/77_ghz'
    gt = np.load(GT[obj])
    gt_depth = np.load(GT_DEPTH[obj])
    out = dict(obj=obj, los=los, ext=ext)
    opt_path = f'{base}/optimization/opt_output_optimization_result{ext}.npz'
    if os.path.exists(opt_path):
        opt = np.load(opt_path)
        pts = opt['points']
        out['taus'] = opt['taus'].tolist()
    else:  # stage 3 produced no output (recorded as a failure, scored as an empty reconstruction)
        pts = np.zeros((0, 3))
        out['taus'] = None
        out['stage3_failed'] = True
    out['mmnorm'] = evaluate(pts, gt)
    out['mmnorm']['strict_5mm_paper'] = fscore(pts + [0, 0, out['mmnorm'].get('signed_dz_gt_minus_rec', 0)], gt, 0.005)
    if len(pts) == 0:
        out['mmnorm']['signed_dz_gt_minus_rec'] = 0.0
    out['mmnorm_vs_depthGT'] = evaluate(pts, gt_depth)
    nd = np.load(f'{base}/normals/normal_data{ext}.npz')
    img, x, y, z = nd['sum_img'], nd['x_locs'], nd['y_locs'], nd['z_locs']
    out['n_meas'] = int(nd['channels'].shape[0])
    bp = backprojection_points(img, x, y, z, 0.2)
    out['sar_thr0.2'] = evaluate(bp, gt)
    out['sar_thr0.2']['strict_5mm_paper'] = fscore(bp + [0, 0, out['sar_thr0.2'].get('signed_dz_gt_minus_rec', 0)], gt, 0.005)
    if obj == 'chips':
        mid = np.percentile(gt[:, 1], [20, 80])
        xc, zc, R = fit_circle_xz(gt[(gt[:, 1] > mid[0]) & (gt[:, 1] < mid[1])])
        a = np.abs(img)
        ysl = (y > mid[0]) & (y < mid[1])
        col_peak = a[:, ysl, :].max(axis=(1, 2)) / a.max()
        sdf = np.load(f'{base}/sdf/sdf{ext}.npz')
        lab = sdf['component_labels']
        valid = np.isin(lab, sdf['valid_labels']) & np.isfinite(sdf['rsdf'])
        col_bin = valid[:, ysl, :].any(axis=(1, 2))
        keep_path = None
        tx = np.load(f'D:/rf_repro/runs/cache/{oid}_{los}_corr.npz')['poses'][:, :3] - LOCATION0
        kp = f'D:/rf_repro/runs/cache/{oid}_{los}_keep{ext}.npy'
        if os.path.exists(kp):
            tx = tx[np.load(kp)]
        p_mid = pts[(pts[:, 1] > mid[0]) & (pts[:, 1] < mid[1])]
        out['arc'] = dict(
            circle=dict(xc=xc, zc=zc, R=R),
            predicted=predicted_arc(tx[:, [0, 2]], xc, zc),
            sar=theta_coverage(lambda u, v: bool(np.any(col_peak[(x >= u) & (x < v)] > 0.2)), xc, R),
            binary=theta_coverage(lambda u, v: bool(np.any(col_bin[(x >= u) & (x < v)])), xc, R),
            final=theta_coverage(lambda u, v: bool(np.any((p_mid[:, 0] >= u) & (p_mid[:, 0] < v))), xc, R),
            final_on_surface=arc_stats(pts, xc, zc, R, mid),
            columns=column_profile(p_mid, out['mmnorm'].get('signed_dz_gt_minus_rec', 0.0), xc, zc, R))
        del sdf, lab, valid
    return out


if __name__ == '__main__':
    outp = sys.argv[1]
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    for spec in sys.argv[2:]:
        obj, los, ext = spec.split(':')
        r = score(obj, los, ext)
        res[spec] = r
        m = r['mmnorm']
        msg = (f"{spec}: n_meas={r['n_meas']} mmNorm paperF={m['paper']['fscore']:.3f} absF={m['absolute']['fscore']:.3f} "
               f"pos={m['position_error']*1e3:.1f}mm F5mm={m['strict_5mm_paper']['fscore']:.3f} | "
               f"SAR0.2 paperF={r['sar_thr0.2']['paper']['fscore']:.3f} F5mm={r['sar_thr0.2']['strict_5mm_paper']['fscore']:.3f}")
        if 'arc' in r:
            A = r['arc']
            msg += (f" | pred [{A['predicted'][0]:.1f},{A['predicted'][1]:.1f}] SAR [{A['sar']['theta_min']},{A['sar']['theta_max']}]"
                    f" bin [{A['binary']['theta_min']},{A['binary']['theta_max']}] final [{A['final']['theta_min']},{A['final']['theta_max']}]"
                    f" | columns present {A['columns']['n_present']}/{A['columns']['n_cols']}, within 3mm {A['columns']['n_correct']}"
                    f" theta [{A['columns']['correct_theta_min']}, {A['columns']['correct_theta_max']}]")
        print(msg, flush=True)
        json.dump(res, open(outp, 'w'), indent=1, default=float)
