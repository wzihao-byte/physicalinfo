"""Figure for report_r2.md: how the beamformer and the two checkpoints respond to the three interventions.

usage: python -I r2_figures.py <r2.json> <runs_dir> <out_png>
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

C_TIME, C_SUBJ, C_PHYS = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
                     'axes.axisbelow': True, 'figure.facecolor': SURF, 'axes.facecolor': SURF,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'font.family': ['Microsoft YaHei', 'DejaVu Sans']})
BIN2 = 0.0234375


def per_shift_medians(runs, name, pre):
    R = np.load(os.path.join(runs, name))
    conds = [str(c) for c in R['conds']]
    n0 = R['orig__n']; c0 = np.nanmean(R['orig__k'][:, 0], 1); ok = np.isfinite(R['gt'][:, 0, 0])
    xs, ys, det = [], [], []
    for k in [-40, -20, 20, 40]:
        c = f'{pre}{k:+d}'
        if c not in conds:
            continue
        n1 = R[c + '__n']; c1 = np.nanmean(R[c + '__k'][:, 0], 1); b = ok & (n0 == 1) & (n1 == 1)
        xs.append(k * BIN2 / 2); ys.append(np.median(c1[b, 1] - c0[b, 1])); det.append((n1[ok] >= 1).mean())
    return np.array(xs), np.array(ys), np.array(det)


def main(js, runs, out):
    d = json.load(open(js))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), gridspec_kw=dict(width_ratios=[1.05, 1.05, 1.15]))

    # (a) far-field azimuth steer of the person echo (channel gains untouched)
    ax = axes[0]
    xs = np.array([-0.53, 0.53])
    ax.plot(xs, xs, color=INK2, lw=1, ls='--', label='几何应有')
    phys = d['beamformer_intervention_control']
    pe = [-0.505, 0.505]; pdx = [phys['fgsteer-0.1']['median_dx'], phys['fgsteer+0.1']['median_dx']]
    ax.plot(pe, pdx, 's', color=C_PHYS, ms=7, label='延迟求和成像')
    for key, col, lab in [('net_time_test', C_TIME, '见过录制的权重'), ('net_subject_test', C_SUBJ, '新录制的权重')]:
        iv = d[key]['interventions']
        cs = ['fgsteer-0.1', 'fgsteer-0.05', 'fgsteer+0.05', 'fgsteer+0.1']
        ax.plot([iv[c]['median_expected_dx'] for c in cs], [iv[c]['median_dx'] for c in cs], '-o', color=col,
                lw=2, ms=6, label=lab)
    ax.set_xlabel('按几何应有的 x 变化（m）'); ax.set_ylabel('预测 x 变化的中位数（m）')
    ax.set_title('按阵列几何转动人体回波', color=INK, fontsize=10, loc='left')
    ax.legend(loc='upper left', fontsize=8)

    # (b) range shift of the person echo
    ax = axes[1]
    xs = np.array([-0.469, 0.469])
    ax.plot(xs, xs * 0.96, color=INK2, lw=1, ls='--', label='几何应有（y/R ≈ 0.96）')
    phys = d['beamformer_intervention_control']
    px = [-40 * BIN2 / 2, 40 * BIN2 / 2]; py = [phys['fgshift-40']['median_dy'], phys['fgshift+40']['median_dy']]
    ax.plot(px, py, 's', color=C_PHYS, ms=7, label='延迟求和成像')
    for name, col, lab in [('r2_infer_time_test_fg.npz', C_TIME, '见过录制的权重'),
                           ('r2_infer_subject_test_fg.npz', C_SUBJ, '新录制的权重')]:
        x, y, det = per_shift_medians(runs, name, 'fgshift')
        ax.plot(x, y, '-o', color=col, lw=2, ms=6, label=lab)
    ax.set_xlabel('人体回波外移的单程距离（m）'); ax.set_ylabel('预测 y 变化的中位数（m）')
    ax.set_title('只平移人体回波', color=INK, fontsize=10, loc='left')
    ax.legend(loc='upper left', fontsize=8)

    # (c) freeze: action accuracy before -> after
    ax = axes[2]
    groups = []
    for key, col, lab in [('net_time_test', C_TIME, '见过录制'), ('net_subject_test', C_SUBJ, '新录制')]:
        fz = d[key]['interventions']['freeze']
        groups += [(f'{lab}\n动态动作', fz['acc_dynamic'], col), (f'{lab}\n静态动作', fz['acc_static'], col)]
    for i, (lab, a, col) in enumerate(groups):
        ax.annotate('', xy=(i, a['freeze'] * 100), xytext=(i, a['orig'] * 100),
                    arrowprops=dict(arrowstyle='-|>', color=col, lw=2, mutation_scale=12))
        ax.plot(i, a['orig'] * 100, 'o', color=col, mfc=SURF, ms=7, mew=2)
        if abs(a['orig'] - a['freeze']) < 0.04:
            ax.text(i + 0.12, a['orig'] * 100 - 6, f"{a['orig'] * 100:.0f}% → {a['freeze'] * 100:.0f}%", va='center', color=INK, fontsize=8.5)
        else:
            ax.text(i + 0.12, a['freeze'] * 100, f"{a['freeze'] * 100:.0f}%", va='center', color=INK, fontsize=8.5)
            ax.text(i + 0.12, a['orig'] * 100, f"{a['orig'] * 100:.0f}%", va='center', color=INK2, fontsize=8)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], fontsize=8)
    ax.set_xlim(-0.4, len(groups) - 0.2); ax.set_ylim(0, 108); ax.set_ylabel('动作准确率（%）')
    ax.set_title('冻结时间（26 帧都换成末帧）', color=INK, fontsize=10, loc='left')
    ax.grid(axis='x', visible=False)

    fig.tight_layout()
    fig.savefig(out, dpi=160); plt.close(fig)


if __name__ == '__main__':
    main(*sys.argv[1:4])
