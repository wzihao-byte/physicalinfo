"""Figures for report.md. Reads diagnose*.json and the run caches.

Usage: python -I make_figures.py <runs_dir> <out_dir>
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diagnose as D  # noqa: E402
import diagnose2 as D2  # noqa: E402

# reference palette slots 1-3 (validated all-pairs in light mode, dataviz/references/palette.md)
C_TIME, C_SUBJ, C_3 = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
                     'axes.axisbelow': True, 'figure.facecolor': SURF, 'axes.facecolor': SURF,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'font.family': ['Microsoft YaHei', 'DejaVu Sans']})


def fig_person_vs_recording(R2, out):
    E = R2['E1_person_vs_recording']
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2))
    titles = {'mpjpe': 'MPJPE', 'root': '质心误差', 'ra': '去质心姿态误差'}
    for ax, k in zip(axes, ['mpjpe', 'root', 'ra']):
        groups = [('H1（未见过）', E[k]['H1_multi']), ('同场已见者', E[k]['cosubject_multi'])]
        x = np.arange(len(groups)); w = 0.32
        for j, (lab, col, key) in enumerate([('时间划分权重（见过前 80% 帧）', C_TIME, 'time'),
                                            ('受试者划分权重（未见过这些录制）', C_SUBJ, 'subject')]):
            vals = [g[key] for _, g in groups]
            ax.bar(x + (j - 0.5) * (w + 0.03), vals, w, color=col, label=lab)
            for xi, v in zip(x, vals):
                ax.text(xi + (j - 0.5) * (w + 0.03), v + 2, f'{v:.0f}', ha='center', va='bottom', color=INK, fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels([g for g, _ in groups])
        ax.set_title(titles[k] + '（mm）', color=INK, fontsize=10, loc='left')
        ax.grid(axis='x', visible=False)
        ax.set_ylim(0, max(E[k]['cosubject_multi']['subject'], E[k]['H1_multi']['subject']) * 1.18)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower left', bbox_to_anchor=(0.01, 0.0), ncol=2, fontsize=8)
    wt = E['mpjpe']['within_trial_H1_minus_cosubject']
    fig.suptitle(f'同一批多人帧（{E["mpjpe"]["H1_multi"]["n"]:,} 个 H1 人次）：换权重后两组误差同幅上升；'
                 f'试次内 H1 减同场者的增量差 {wt["mean"]:.1f} mm [{wt["ci"][0]:.1f}, {wt["ci"][1]:.1f}]',
                 color=INK, fontsize=9.5, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    fig.savefig(out, dpi=160); plt.close(fig)


def fig_familiarity(R2, R3, out):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3))
    for split, col, lab in [('time', C_TIME, '时间划分'), ('subject', C_SUBJ, '受试者划分')]:
        rows = R2[split]['E3_familiarity']['by_density']
        x = np.arange(len(rows))
        axes[0].plot(x, [r['miss'] for r in rows], '-o', color=col, lw=2, ms=6, label=lab)
        lo = [r['miss_ci'][0] for r in rows]; hi = [r['miss_ci'][1] for r in rows]
        axes[0].fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
        axes[1].plot(x, [r['root'] for r in rows], '-o', color=col, lw=2, ms=6, label=lab)
    for ax, t in zip(axes, ['漏检率（%）', '匹配者质心误差（mm）']):
        ax.set_xticks(range(5)); ax.set_xticklabels(['<10%', '10–25%', '25–50%', '50–75%', '>75%'])
        ax.set_xlabel('该地面位置在训练集中的出现密度（分位）')
        ax.set_title(t, color=INK, fontsize=10, loc='left')
        ax.grid(axis='x', visible=False)
    axes[0].legend(loc='upper right')
    o = R3['subject']['odds_ratio']
    fig.suptitle('越少见的地面位置越易漏检：受试者划分多人帧的漏检逻辑回归中，冷门位置 OR = '
                 f'{o["rare_position"]:.0f}，前后遮挡 OR = {o["behind<10deg"]:.1f} / {o["front<10deg"]:.1f}',
                 color=INK, fontsize=9.5, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=160); plt.close(fig)


def fig_map(runs, out):
    Ft, St = D.load(runs, 'time'); Fs, Ss = D.load(runs, 'subject')
    C = dict(np.load(f'{runs}/errors_cache.npz'))
    has = np.zeros(St['seg_N'].shape[0], bool)
    np.logical_or.at(has, St['seg_of_row'], St['row_is_h1'])
    src = ~has[St['seg_of_row']]
    cg_t = Ft['gt_gt_kpts'].mean(1)[src]
    fig, ax = plt.subplots(figsize=(5.2, 5.6))
    H, xe, ye = np.histogram2d(cg_t[:, 0], cg_t[:, 1], bins=[56, 76], range=[[-3.0, 2.6], [1.2, 8.8]])
    ax.imshow(np.log1p(H).T, origin='lower', extent=[xe[0], xe[-1], ye[0], ye[-1]], cmap='Greys',
              aspect='equal', alpha=0.85)
    cg = C['subject_cg']; m = C['subject_matched']
    miss = ~m
    rng = np.random.default_rng(0)
    idx = np.where(miss)[0]; idx = rng.choice(idx, min(4000, len(idx)), replace=False)
    ax.scatter(cg[idx, 0], cg[idx, 1], s=6, color=C_SUBJ, alpha=0.5, lw=0, label='受试者划分漏检的真值位置（抽样）')
    ax.scatter([0], [0], marker='^', s=60, color=INK, label='雷达阵列（墙外）')
    ax.set_xlabel('x 方位（m）'); ax.set_ylabel('y 距离（m）')
    ax.set_xlim(-3.0, 2.6); ax.set_ylim(-0.3, 8.8)
    ax.set_title('灰度：训练集（不含 H1 试次）的人体质心位置密度', color=INK, fontsize=9.5, loc='left')
    ax.legend(loc='lower left', bbox_to_anchor=(0, -0.28), fontsize=8)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(out, dpi=160); plt.close(fig)


def fig_prior(R, out):
    acts = ['Bending', 'Kicking', 'Punching', 'Waving', 'Walking']
    names = {'Bending': '弯腰', 'Kicking': '踢腿', 'Punching': '出拳', 'Waving': '挥手', 'Walking': '行走'}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), gridspec_kw=dict(width_ratios=[1.0, 1.4, 1.4]))
    ax = axes[0]
    labs = ['模型', '动作平均姿态\n（真动作）', '动作平均姿态\n（预测动作）']
    keys = ['model_ra', 'template_gt_action_ra', 'template_pred_action_ra']
    x = np.arange(3); w = 0.34
    for j, (sp, col, lab) in enumerate([('time', C_TIME, '时间划分'), ('subject', C_SUBJ, '受试者划分')]):
        v = [R[sp]['D5_prior'][k] for k in keys]
        ax.bar(x + (j - 0.5) * (w + 0.03), v, w, color=col, label=lab)
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 0.5) * (w + 0.03), vi + 2, f'{vi:.0f}', ha='center', va='bottom', fontsize=7.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7.5)
    ax.set_title('去质心姿态误差（mm）', color=INK, fontsize=10, loc='left'); ax.grid(axis='x', visible=False)
    ax.set_ylim(0, 160)
    ax.legend(loc='upper left', fontsize=8, ncol=2)
    for ax, key, t in [(axes[1], 'corr_median', '试次内肢体轨迹与真值的相关（中位数）'),
                       (axes[2], 'amp_ratio_median', '预测幅度 / 真值幅度（中位数）')]:
        y = np.arange(len(acts))
        for sp, col, lab, off in [('time', C_TIME, '时间划分', -0.12), ('subject', C_SUBJ, '受试者划分', 0.12)]:
            tr = R[sp]['D5_prior']['tracking']
            v = [tr[a][key] for a in acts]
            ax.scatter(v, y + off, s=40, color=col, label=lab, zorder=3)
            if key == 'corr_median':
                lo = [tr[a]['corr_iqr'][0] for a in acts]; hi = [tr[a]['corr_iqr'][1] for a in acts]
                ax.hlines(y + off, lo, hi, color=col, lw=2, alpha=0.5)
        ax.set_yticks(y); ax.set_yticklabels([names[a] for a in acts])
        ax.set_title(t, color=INK, fontsize=10, loc='left'); ax.grid(axis='y', visible=False)
        ax.axvline(1.0, color=INK2, lw=1)
    axes[1].set_xlim(-0.1, 1.05); axes[2].set_xlim(0, 1.2)
    fig.tight_layout()
    fig.savefig(out, dpi=160); plt.close(fig)


def fig_reliability(R, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))
    ax = axes[0]
    for sp, col, lab in [('time', C_TIME, '时间划分'), ('subject', C_SUBJ, '受试者划分')]:
        rel = [b for b in R[sp]['D6_reliability']['action_reliability'] if b['n'] >= 200]
        ax.plot([b['conf'] for b in rel], [b['acc'] for b in rel], '-o', color=col, lw=2, ms=6,
                label=f'{lab}（ECE {R[sp]["D6_reliability"]["action_ece"]:.3f}）')
    ax.plot([0, 1], [0, 1], color=INK2, lw=1)
    ax.set_xlabel('动作最大概率'); ax.set_ylabel('实际准确率'); ax.set_xlim(0.2, 1.0); ax.set_ylim(0.0, 1.02)
    ax.set_title('动作置信度校准（姿态匹配者）', color=INK, fontsize=10, loc='left'); ax.legend(loc='upper left', fontsize=8)
    ax = axes[1]
    items = [('objectness_auroc_err_gt150', '检测分数→\nMPJPE>150'),
             ('instability_auroc_err_gt150_N1', '时间不稳定度→\nMPJPE>150（单人）'),
             ('action_maxprob_auroc_correct', '动作概率→\n动作是否正确')]
    x = np.arange(len(items)); w = 0.34
    for j, (sp, col, lab) in enumerate([('time', C_TIME, '时间划分'), ('subject', C_SUBJ, '受试者划分')]):
        v = [R[sp]['D6_reliability'][k] for k, _ in items]
        ax.bar(x + (j - 0.5) * (w + 0.03), v, w, color=col, label=lab)
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 0.5) * (w + 0.03), vi + 0.01, f'{vi:.2f}', ha='center', va='bottom', fontsize=7.5, color=INK)
    ax.axhline(0.5, color=INK2, lw=1)
    ax.set_xticks(x); ax.set_xticklabels([t for _, t in items], fontsize=7.5); ax.set_ylim(0.4, 1.05)
    ax.set_title('AUROC：信号能否排出高误差样本', color=INK, fontsize=10, loc='left'); ax.grid(axis='x', visible=False)
    fig.tight_layout()
    fig.savefig(out, dpi=160); plt.close(fig)


def main(runs, out_dir):
    R = json.load(open(f'{out_dir}/diagnose.json')); R2 = json.load(open(f'{out_dir}/diagnose2.json'))
    R3 = json.load(open(f'{out_dir}/diagnose3.json'))
    fig_person_vs_recording(R2, f'{out_dir}/fig_person_vs_recording.png')
    fig_familiarity(R2, R3, f'{out_dir}/fig_familiarity.png')
    fig_map(runs, f'{out_dir}/fig_miss_map.png')
    fig_prior(R, f'{out_dir}/fig_prior_tracking.png')
    fig_reliability(R, f'{out_dir}/fig_reliability.png')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
