"""Evaluation for mmNorm reproduction (MITO 77 GHz, exp2).

Two protocols are kept separate:
  * paper protocol (mmNorm MobiSys'25, Sec. 5): position error = |p80(z_rec) - p80(z_gt)|;
    shape F-score at tau = 1.5 cm after removing that vertical offset as one translation.
  * absolute protocol (ours): no test-time correction; F-score, precision, recall,
    horizontal centroid error and vertical offset in the radar frame.

Ground truth comes from the wrist depth camera (MITO camera_masks.pkl), transformed with the
stored camera pose into the robot frame and shifted by location0 = [0.42, -0.23, 0.23]
(the same constant mmNorm's image_processor subtracts from antenna poses). Optionally the YCB
mesh (uniform_10000.stl) is ICP-aligned to that depth and its top surface is used instead,
as the paper does for specular objects.
"""
import pickle

import numpy as np
from scipy.spatial import cKDTree

LOCATION0 = np.array([0.42, -0.23, 0.23])
TAU = 0.015


def depth_gt_radar_frame(camera_mask_pkl):
    with open(camera_mask_pkl, 'rb') as f:
        m = pickle.load(f)
    mask = m['rgbd_mask'][0].astype(bool)
    pts = m['masked_xyz'][mask]
    pts = pts[np.isfinite(pts).all(1) & (pts[:, 2] > 0)]
    T = np.asarray(m['pose']).reshape(4, 4)
    return (T[:3, :3] @ pts.T).T + T[:3, 3] - LOCATION0


def top_surface(points, cell=0.002):
    """Keep the highest point in every xy cell (what a downward-looking sensor can see)."""
    key = np.floor(points[:, :2] / cell).astype(np.int64)
    order = np.lexsort((-points[:, 2], key[:, 1], key[:, 0]))
    k = key[order]
    first = np.ones(len(k), bool)
    first[1:] = np.any(k[1:] != k[:-1], axis=1)
    return points[order[first]]


def mesh_top_gt(mesh_path, depth_pts, n_sample=200000, seed=0):
    """ICP-align the YCB mesh to the depth points; return (top-surface points, fitness, rmse, T)."""
    import open3d as o3d
    import trimesh
    mesh = trimesh.load(mesh_path)
    samp, _ = trimesh.sample.sample_surface(mesh, n_sample, seed=seed)
    samp = np.asarray(samp)
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(depth_pts))
    tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30))
    # Initialise by PCA axes (all proper sign combinations) and centroid match, then ICP on the
    # visible top surface. Choose the candidate with the best fitness / rmse.
    def pca(p):
        c = p.mean(0)
        u, s, vt = np.linalg.svd(p - c, full_matrices=False)
        return c, vt
    cm, vm = pca(samp)
    cd, vd = pca(depth_pts)
    best = None
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                S = np.diag([sx, sy, sz])
                R = vd.T @ S @ vm
                if np.linalg.det(R) < 0:
                    continue
                cand = (R @ (samp - cm).T).T + cd
                top = top_surface(cand)
                src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(top))
                reg = o3d.pipelines.registration.registration_icp(
                    src, tgt, 0.01, np.eye(4),
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200))
                T = reg.transformation
                full = (T[:3, :3] @ cand.T).T + T[:3, 3]
                top2 = top_surface(full)
                d, _ = cKDTree(depth_pts).query(top2)
                score = (np.mean(d < 0.005), -np.median(d))
                if best is None or score > best[0]:
                    Ttot = np.eye(4)
                    Ttot[:3, :3] = T[:3, :3] @ R
                    Ttot[:3, 3] = T[:3, :3] @ (cd - R @ cm) + T[:3, 3]
                    best = (score, top2, Ttot)
    return best[1], best[0][0], -best[0][1], best[2]


def fscore(rec, gt, tau=TAU):
    if len(rec) == 0:
        return dict(precision=0.0, recall=0.0, fscore=0.0)
    d_rg, _ = cKDTree(gt).query(rec)
    d_gr, _ = cKDTree(rec).query(gt)
    pr = float(np.mean(d_rg < tau))
    re = float(np.mean(d_gr < tau))
    f = 0.0 if pr + re == 0 else 2 * pr * re / (pr + re)
    return dict(precision=pr, recall=re, fscore=f,
                point_err_median=float(np.median(d_rg)), point_err_p90=float(np.percentile(d_rg, 90)))


def evaluate(rec, gt, tau=TAU, z_max=None):
    """rec, gt: (N,3) radar-frame points. z_max: drop reconstructed points above this height
    (paper footnote 16: occluder points removed above a set height in NLOS)."""
    rec = np.asarray(rec, float)
    if z_max is not None:
        rec = rec[rec[:, 2] <= z_max]
    out = dict(n_rec=int(len(rec)), n_gt=int(len(gt)))
    if len(rec) == 0:
        out.update(position_error=np.nan, paper=fscore(rec, gt, tau), absolute=fscore(rec, gt, tau))
        return out
    dz = float(np.percentile(gt[:, 2], 80) - np.percentile(rec[:, 2], 80))
    out['position_error'] = abs(dz)
    out['signed_dz_gt_minus_rec'] = dz
    shifted = rec + np.array([0.0, 0.0, dz])
    out['paper'] = fscore(shifted, gt, tau)
    out['absolute'] = fscore(rec, gt, tau)
    out['xy_centroid_err'] = float(np.linalg.norm(rec[:, :2].mean(0) - gt[:, :2].mean(0)))
    return out


def backprojection_points(sum_img, x_locs, y_locs, z_locs, rel_threshold):
    """Backprojection baseline: voxel centres with |SAR| above rel_threshold * max."""
    a = np.abs(sum_img)
    idx = np.argwhere(a > rel_threshold * a.max())
    return np.stack([x_locs[idx[:, 0]], y_locs[idx[:, 1]], z_locs[idx[:, 2]]], axis=1)
