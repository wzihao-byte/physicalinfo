"""Figure: estimated normal tilt (median, 10-90%) versus true surface angle for several aperture
subsets, with each subset's predicted visible cone. Usage: plot_tilt.py <out.png> <tilt.json> ..."""
import json
import sys

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

runs = {}
for f in sys.argv[2:]:
    runs.update(json.load(open(f)))
colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
fig, ax = plt.subplots(figsize=(6.2, 4.6))
ax.plot([-70, 70], [-70, 70], color='0.8', lw=1, ls='--', label='estimate = truth')
for i, (c, (ext, r)) in enumerate(zip(colors, runs.items())):
    th = np.array([np.mean(b['theta_bin']) for b in r['bins']])
    med = np.array([b['phi_median'] for b in r['bins']])
    lo = np.array([b['phi_p10'] for b in r['bins']])
    hi = np.array([b['phi_p90'] for b in r['bins']])
    ax.plot(th, med, '-o', ms=3, color=c, label=f"{ext.strip('_')}  cone [{r['predicted'][0]:.0f}°, {r['predicted'][1]:.0f}°]")
    ax.fill_between(th, lo, hi, color=c, alpha=0.12)
    ax.axhspan(r['predicted'][0], r['predicted'][1], xmin=0.90 + 0.02 * i, xmax=0.915 + 0.02 * i, color=c, alpha=0.8)
ax.set_xlabel('true surface angle θ about the can axis (deg)')
ax.set_ylabel('estimated normal tilt φ (deg)')
ax.set_xlim(-72, 82)
ax.set_ylim(-45, 45)
ax.legend(fontsize=7, loc='upper left')
ax.set_title('chips can LOS: mmNorm normals stay inside the aperture cone (bars at right)', fontsize=9)
plt.tight_layout()
plt.savefig(sys.argv[1], dpi=130)
