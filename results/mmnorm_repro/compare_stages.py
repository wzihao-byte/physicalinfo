"""Compare a reproduced mmNorm run (--ext) with the authors' released outputs, stage by stage."""
import json
import sys

import numpy as np

sys.path.insert(0, r'C:/Users/howie/Desktop/physicalinfo/results/mmnorm_repro')
from eval_recon import fscore  # noqa: E402

base, ext, out = sys.argv[1], sys.argv[2], sys.argv[3]  # base = .../exp2/<los>/processed/radars/77_ghz
res = {}
a = np.load(f'{base}/normals/normal_data.npz')
b = np.load(f'{base}/normals/normal_data{ext}.npz')
res['antenna_locs_equal'] = bool(a['antenna_locs'].shape == b['antenna_locs'].shape and np.allclose(a['antenna_locs'], b['antenna_locs']))
res['n_meas'] = [int(a['channels'].shape[0]), int(b['channels'].shape[0])]
sa, sb = np.abs(a['sum_img']), np.abs(b['sum_img'])
res['sar_shape'] = [list(sa.shape), list(sb.shape)]
if sa.shape == sb.shape:
    res['sar_rel_max_abs_diff'] = float(np.max(np.abs(sa - sb)) / sa.max())
    res['sar_corr'] = float(np.corrcoef(sa.ravel(), sb.ravel())[0, 1])
    na, nb = a['normals'], b['normals']
    ok = np.isfinite(na).all(-1) & np.isfinite(nb).all(-1) & (np.linalg.norm(na, axis=-1) > 0)
    cos = np.abs(np.sum(na[ok] * nb[ok], -1))
    res['normals_valid'] = [int(np.isfinite(na).all(-1).sum()), int(np.isfinite(nb).all(-1).sum()), int(ok.sum())]
    res['normals_cos_p01_p50'] = [float(np.percentile(cos, 1)), float(np.median(cos))]
del a, b
try:
    a = np.load(f'{base}/sdf/sdf.npz')
    b = np.load(f'{base}/sdf/sdf{ext}.npz')
    ra, rb = a['rsdf'], b['rsdf']
    fa, fb = np.isfinite(ra), np.isfinite(rb)
    res['rsdf_finite'] = [int(fa.sum()), int(fb.sum()), int((fa & fb).sum())]
    both = fa & fb
    res['rsdf_max_abs_diff'] = float(np.max(np.abs(ra[both] - rb[both]))) if both.any() else None
    res['valid_labels'] = [a['valid_labels'].tolist(), b['valid_labels'].tolist()]
    del a, b
except FileNotFoundError as e:
    res['sdf'] = str(e)
try:
    a = np.load(f'{base}/optimization/opt_output_optimization_result.npz')
    b = np.load(f'{base}/optimization/opt_output_optimization_result{ext}.npz')
    res['taus'] = [a['taus'].tolist(), b['taus'].tolist()]
    res['n_points'] = [int(len(a['points'])), int(len(b['points']))]
    res['points_vs_author_F_1.5cm'] = fscore(b['points'], a['points'])
    res['points_vs_author_F_2mm'] = fscore(b['points'], a['points'], tau=0.002)
except FileNotFoundError as e:
    res['opt'] = str(e)
print(json.dumps(res, indent=1))
json.dump(res, open(out, 'w'), indent=1)
