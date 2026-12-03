"""Aliasing check: SAR magnitude along x through the chips can (max over z and the mid-length y
slab), normalised by the run's peak. Row decimation by 2 leaves a period of 2 rows = 2 lambda in
the virtual array; the first monostatic grating lobe is expected near sin(a) = lambda / (2 * 2 lambda),
i.e. a ~ 14.5 deg, about 0.1 m to either side of the can at this range.
Usage: sar_ghosts.py <out.json> <ext> ..."""
import json
import sys

import numpy as np

B = 'D:/rf_repro/data/mmnorm_sample/sample_data/001_chips_can/robot_collected/90_90_270/exp2/los/processed/radars/77_ghz'
gt = np.load('D:/rf_repro/runs/chips_gt_meshtop.npy')
mid = np.percentile(gt[:, 1], [20, 80])
XC = 0.1802
res = {}
for ext in sys.argv[2:]:
    d = np.load(f'{B}/normals/normal_data{ext}.npz')
    a = np.abs(d['sum_img'])
    x, y = d['x_locs'], d['y_locs']
    ysl = (y > mid[0]) & (y < mid[1])
    prof = a[:, ysl, :].max(axis=(1, 2)) / a.max()
    off = np.abs(x - XC)
    res[ext] = dict(
        max_rel_07_13cm=float(prof[(off > 0.07) & (off < 0.13)].max()),
        max_rel_beyond_5cm=float(prof[off > 0.05].max()),
        x_of_max_beyond_5cm=float(x[np.flatnonzero(off > 0.05)[np.argmax(prof[off > 0.05])]]),
        profile_every_5mm=[[float(xx), float(pp)] for xx, pp in zip(x[::5], prof[::5])])
    print(ext, {k: round(v, 3) for k, v in res[ext].items() if k != 'profile_every_5mm'})
json.dump(res, open(sys.argv[1], 'w'), indent=1)
