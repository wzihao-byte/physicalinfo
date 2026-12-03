"""Run mmNorm stage 1 (SAR + surface normals) on a chosen subset of real measurements.

The official mmNorm code does everything; this driver only (a) caches the official
correlate_locs_and_meas output once per scan and (b) passes a subset of measurement rows
to ImageProcessor.generate_mmwave_surface_normals. Stages 2-3 (sdf.py,
isosurface_optimization.py) are then run unchanged with the same --ext, so every
downstream quantity (Li threshold, components, RSDF, antenna filter for the isosurface
loss) is recomputed from the subset alone.

Subset specs (positions are TX positions in the radar frame, metres):
  full
  decim:<kx>:<ky>        keep every kx-th distinct x line and ky-th distinct y line of the
                         grid (spacing grows, aperture extent kept)
  box:<x0>:<x1>:<y0>:<y1>[:<n>] keep measurements whose TX x,y lie inside the box (density
                         kept); with n, thin evenly in scan order to exactly n measurements
"""
import argparse
import os
import sys
import time

import numpy as np

MMNORM = os.environ.get('MMNORM_SRC', r'D:/rf_repro/code/mmNorm/src')  # mmNorm_fast for the float32 variant
CACHE = r'D:/rf_repro/runs/cache'
sys.path.insert(0, MMNORM)
sys.path.insert(0, MMNORM + '/data_processing')
os.chdir(MMNORM + '/data_processing')

from utils import generic_loader  # noqa: E402
from utils.object_information import ObjectInformation  # noqa: E402
from image_processor import ImageProcessor  # noqa: E402

LOCATION0 = np.array([0.42, -0.23, 0.23])


def load_or_cache(obj_id, name, is_los):
    os.makedirs(CACHE, exist_ok=True)
    path = f'{CACHE}/{obj_id}_{name}_{"los" if is_los else "nlos"}_corr.npz'
    loader = generic_loader.GenericLoader(obj_id, name, is_sim=False, is_los=is_los, exp_num='2')
    if os.path.exists(path):
        d = np.load(path, allow_pickle=False)
        exp_data = loader.load_exp_json('77_ghz')
        return loader, {'poses': d['poses'], 'radar_data': d['radar_data']}, exp_data
    robot_data, radar_data, robot_loc_data, exp_data = loader.load_all_data('77_ghz')
    data = ImageProcessor(False).correlate_locs_and_meas('77_ghz', robot_data, radar_data, exp_data,
                                                         robot_loc_data, speed='speed_8')
    poses = np.asarray(data['poses'])
    meas = np.asarray(data['radar_data'])[:, :512, :4].astype(np.complex64)
    np.savez(path, poses=poses, radar_data=meas)
    return loader, {'poses': poses, 'radar_data': meas}, exp_data


def select(poses, spec):
    if '+' in spec:  # union of sub-specs, e.g. adding a second sub-aperture to the first
        keep = np.zeros(len(poses), bool)
        for s in spec.split('+'):
            keep |= select(poses, s)
        return keep
    tx = poses[:, :3] - LOCATION0
    if spec == 'full':
        return np.ones(len(tx), bool)
    kind, *a = spec.split(':')
    if kind == 'box':
        x0, x1, y0, y1 = map(float, a[:4])
        keep = (tx[:, 0] >= x0) & (tx[:, 0] <= x1) & (tx[:, 1] >= y0) & (tx[:, 1] <= y1)
        if len(a) > 4 and keep.sum() > int(a[4]):  # equalise budget: evenly spaced in scan order
            idx = np.flatnonzero(keep)
            keep[:] = False
            keep[idx[np.round(np.linspace(0, len(idx) - 1, int(a[4]))).astype(int)]] = True
        return keep
    if kind == 'decim':
        kx, ky = map(int, a)
        # Rows of the raster: quantise the slow axis; decimate the fast axis by sample index.
        keep = np.zeros(len(tx), bool)
        # Measurements are stored row by row (one robot pass per row). The slow axis is the one
        # whose position barely changes between consecutive samples; a new row starts where it jumps.
        d = np.abs(np.diff(tx[:, :2], axis=0))
        slow = 0 if np.median(d[:, 0]) < np.median(d[:, 1]) else 1
        row_id = np.concatenate([[0], np.cumsum(d[:, slow] > 0.0005)])
        rows = np.unique(row_id)
        k_slow, k_fast = (kx, ky) if slow == 0 else (ky, kx)
        for r in rows[::k_slow]:
            idx = np.flatnonzero(row_id == r)
            idx = idx[np.argsort(tx[idx, 1 - slow])]
            keep[idx[::k_fast]] = True
        return keep
    raise ValueError(spec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--id', default='')
    ap.add_argument('--is_los', default='y')
    ap.add_argument('--subset', default='full')
    ap.add_argument('--ext', required=True)
    ap.add_argument('--cache_only', action='store_true')
    args = ap.parse_args()
    is_los = args.is_los.lower() == 'y'
    obj_id, name = ObjectInformation().fill_in_identifier_sep(args.name, args.id)
    t0 = time.time()
    loader, data, exp_data = load_or_cache(obj_id, name, is_los)
    print(f'loaded {len(data["poses"])} measurements in {time.time()-t0:.0f}s', flush=True)
    if args.cache_only:
        return
    keep = select(data['poses'], args.subset)
    sub = {'poses': data['poses'][keep].copy(), 'radar_data': data['radar_data'][keep]}
    print(f'subset {args.subset}: {keep.sum()} / {len(keep)} measurements', flush=True)
    np.save(f'{CACHE}/{obj_id}_{name}_{"los" if is_los else "nlos"}_keep{args.ext}.npy', keep)
    proc = ImageProcessor(False)
    sum_image, locs, normals, center_locs, meas = proc.generate_mmwave_surface_normals('77_ghz', sub, exp_data)
    loader.save_surface_normals('77_ghz', sum_image, *locs, angles=None, ext=args.ext,
                                antenna_locs=center_locs, channels=meas, normals=normals)
    print(f'stage1 done in {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
