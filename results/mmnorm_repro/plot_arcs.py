"""Figure: chips can cross-section (x-z, mid-length slab) recovered by mmNorm for each aperture
subset, with the predicted specular-visibility arc. Usage: plot_arcs.py <scores.json> <out.png> ext..."""
import json
import sys

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = 'D:/rf_repro/data/mmnorm_sample/sample_data/001_chips_can/robot_collected/90_90_270/exp2/los/processed/radars/77_ghz'
scores = json.load(open(sys.argv[1]))
exts = sys.argv[3:]
gt = np.load('D:/rf_repro/runs/chips_gt_meshtop.npy')
mid = np.percentile(gt[:, 1], [20, 80])
fig, axes = plt.subplots(1, len(exts), figsize=(3.1 * len(exts), 3.4), sharey=True)
axes = np.atleast_1d(axes)
for ax, ext in zip(axes, exts):
    s = scores[f'chips:los:{ext}']
    c = s['arc']['circle']
    xc, zc, R = c['xc'], c['zc'], c['R']
    t = np.radians(np.linspace(-90, 90, 181))
    ax.plot((xc + R * np.sin(t)) * 100, (zc + R * np.cos(t)) * 100, color='0.75', lw=4, label='GT circle')
    lo, hi = np.radians(s['arc']['predicted'])
    tp = np.linspace(lo, hi, 60)
    ax.plot((xc + R * np.sin(tp)) * 100, (zc + R * np.cos(tp)) * 100, color='tab:green', lw=2, label='predicted arc')
    p = np.load(f'{ROOT}/optimization/opt_output_optimization_result{ext}.npz')['points']
    p = p[(p[:, 1] > mid[0]) & (p[:, 1] < mid[1])]
    ax.scatter(p[:, 0] * 100, p[:, 2] * 100, s=0.3, color='tab:red', alpha=0.4, label='mmNorm points')
    m = s['mmnorm']
    ax.set_title(f"{ext.strip('_')}  n={s['n_meas']}\nF={m['paper']['fscore']:.2f}  F5mm={m['strict_5mm_paper']['fscore']:.2f}", fontsize=8)
    ax.set_xlim((xc - 1.6 * R) * 100, (xc + 1.6 * R) * 100)
    ax.set_ylim((zc - 0.4 * R) * 100, (zc + 1.5 * R) * 100)
    ax.set_aspect('equal')
    ax.set_xlabel('x (cm)')
axes[0].set_ylabel('z (cm)')
axes[0].legend(fontsize=6, loc='lower left', markerscale=10)
plt.tight_layout()
plt.savefig(sys.argv[2], dpi=130)
