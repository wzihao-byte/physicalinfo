"""Compare mmNorm's stage-1 SAR (1 mm grid) with MITO's released 77 GHz processed image of the same
raw scan (2.5 x 2.5 x 10 mm grid, produced by MITO's own imager). Usage: compare_mito_sar.py <los> <ext>"""
import json
import pickle
import sys

import numpy as np

los, ext = sys.argv[1], sys.argv[2]
B = f'D:/rf_repro/data/mito_raw_sample/001_chips_can/robot_collected/90_90_270/exp2/{los}/processed/radars/77_ghz'
m = pickle.load(open(f'{B}/processed_image.pkl', 'rb'))
n = np.load(f'{B}/normals/normal_data{ext}.npz')
img, x, y, z = n['sum_img'], n['x_locs'], n['y_locs'], n['z_locs']
mx, my, mz = m['x_locs'], m['y_locs'], m['z_locs']
sel = [(i, j, k) for k in range(len(mz)) if z[0] - 1e-6 <= mz[k] <= z[-1] + 1e-6
       for i in range(len(mx)) if x[0] <= mx[i] <= x[-1] for j in range(len(my)) if y[0] <= my[j] <= y[-1]]
sel = np.array(sel)
ii = np.clip(np.round((mx[sel[:, 0]] - x[0]) / 0.001).astype(int), 0, len(x) - 1)
jj = np.clip(np.round((my[sel[:, 1]] - y[0]) / 0.001).astype(int), 0, len(y) - 1)
kk = np.clip(np.round((mz[sel[:, 2]] - z[0]) / 0.001).astype(int), 0, len(z) - 1)
a = np.abs(img[ii, jj, kk])
b = np.abs(m['image'][sel[:, 0], sel[:, 1], sel[:, 2]])
res = dict(n_voxels=int(len(sel)), mag_corr=float(np.corrcoef(a, b)[0, 1]),
           peak_mmnorm=[float(mx[sel[a.argmax(), 0]]), float(my[sel[a.argmax(), 1]]), float(mz[sel[a.argmax(), 2]])],
           peak_mito=[float(mx[sel[b.argmax(), 0]]), float(my[sel[b.argmax(), 1]]), float(mz[sel[b.argmax(), 2]])])
print(json.dumps(res, indent=1))
json.dump(res, open(f'D:/rf_repro/runs/mito_vs_mmnorm_sar_{los}{ext}.json', 'w'), indent=1)
