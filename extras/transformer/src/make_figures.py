"""Figure generation for the tiny-transformer THEORY-INIT study.

Produces (in `fig_dir`):
    fig_summary.pdf     — 4-panel: d0, d_nv, naive vs aligned barrier, identity match
    fig_curves.pdf      — barrier curves for each scheme
    fig_diagnostics.pdf — head diagnostic heatmaps
    fig_test_loss.pdf   — test loss boxplot
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)


SCHEME_LABELS = {
    'random':                 'Random',
    'identity':               'Identity-ish',
    'head_theory_strong':     r'HEAD-THEORY ($\epsilon{=}0.05$)',
    'head_theory_moderate':   r'HEAD-THEORY ($\epsilon{=}0.20$)',
    'head_theory_scrambled':  'HEAD-THEORY (scrambled)',
}
SCHEME_COLORS = {
    'random':                 '#888888',
    'identity':               '#1f77b4',
    'head_theory_strong':     '#d62728',
    'head_theory_moderate':   '#ff7f0e',
    'head_theory_scrambled':  '#2ca02c',
}


def _short(name: str) -> str:
    if name == 'random': return 'Random'
    if name == 'identity': return 'Ident.'
    if name == 'head_theory_strong': return 'HT-st.'
    if name == 'head_theory_moderate': return 'HT-mod.'
    if name == 'head_theory_scrambled': return 'HT-scr.'
    return name


def make_summary_figure(out_dir: Path, fig_dir: Path, cfg: dict):
    """4-panel summary figure: d0, d_nv, barriers, id-match rate."""
    with open(out_dir / "pair_records.json") as f:
        pairs = json.load(f)
    schemes = cfg['init_schemes']

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))

    # Panel (a): init-time distance d0
    ax = axes[0]
    data = [[r['d0'] for r in pairs if r['scheme'] == s] for s in schemes]
    bp = ax.boxplot(data, labels=[_short(s) for s in schemes], showmeans=True, widths=0.6)
    ax.set_title(r'(a) Init-time distance $d_0$')
    ax.set_ylabel(r'$\|\theta_0^A - \theta_0^B\|_F$')
    ax.tick_params(axis='x', rotation=20)

    # Panel (b): trained naive distance
    ax = axes[1]
    data = [[r['d_nv'] for r in pairs if r['scheme'] == s] for s in schemes]
    ax.boxplot(data, labels=[_short(s) for s in schemes], showmeans=True, widths=0.6)
    ax.set_title(r'(b) Trained naive distance $d_{\mathrm{nv}}$')
    ax.set_ylabel(r'$\|\theta^A - \theta^B\|_F$')
    ax.tick_params(axis='x', rotation=20)

    # Panel (c): naive vs aligned barrier (paired bars)
    ax = axes[2]
    width = 0.35
    xs = np.arange(len(schemes))
    naive_med = [np.median([r['naive_barrier'] for r in pairs if r['scheme'] == s])
                 for s in schemes]
    aligned_med = [np.median([r['aligned_barrier'] for r in pairs if r['scheme'] == s])
                   for s in schemes]
    naive_iqr = [np.subtract(*np.percentile([r['naive_barrier'] for r in pairs if r['scheme'] == s], [75, 25]))
                 for s in schemes]
    aligned_iqr = [np.subtract(*np.percentile([r['aligned_barrier'] for r in pairs if r['scheme'] == s], [75, 25]))
                   for s in schemes]
    ax.bar(xs - width / 2, naive_med, width, label='Naive', color='#bbbbbb')
    ax.bar(xs + width / 2, aligned_med, width, label='Head-aligned', color='#5b8def')
    ax.set_xticks(xs)
    ax.set_xticklabels([_short(s) for s in schemes], rotation=20)
    ax.set_title('(c) Loss barriers')
    ax.set_ylabel(r'$\mathcal{B}$ (max - mean of endpoints)')
    ax.legend(fontsize=8)

    # Panel (d): identity matching rate
    ax = axes[3]
    data = [[r['id_match_trained'] for r in pairs if r['scheme'] == s] for s in schemes]
    ax.boxplot(data, labels=[_short(s) for s in schemes], showmeans=True, widths=0.6)
    # also overlay the init-time identity match (median)
    init_meds = [np.median([r['id_match_init'] for r in pairs if r['scheme'] == s])
                 for s in schemes]
    for i, m in enumerate(init_meds):
        ax.scatter(i + 1, m, marker='x', color='red', zorder=5)
    ax.set_title('(d) Identity head-match rate')
    ax.set_ylabel('frac(perm == identity) [trained]; red x = init')
    ax.set_ylim(-0.05, 1.05)
    ax.tick_params(axis='x', rotation=20)

    plt.suptitle(f"{cfg['experiment_name']}: tiny-transformer LMC summary",
                 fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_summary.pdf", bbox_inches='tight')
    plt.savefig(fig_dir / "fig_summary.png", bbox_inches='tight', dpi=160)
    plt.close()


def make_barrier_curves(out_dir: Path, fig_dir: Path, cfg: dict):
    with open(out_dir / "pair_records.json") as f:
        pairs = json.load(f)
    schemes = cfg['init_schemes']

    fig, axes = plt.subplots(1, len(schemes), figsize=(3.4 * len(schemes), 3.0),
                             sharey=True)
    if len(schemes) == 1:
        axes = [axes]
    for ax, s in zip(axes, schemes):
        recs = [r for r in pairs if r['scheme'] == s]
        for r in recs:
            ax.plot(r['alphas'], r['naive_curve'], color='#888888', alpha=0.5,
                    linewidth=1)
            ax.plot(r['alphas'], r['aligned_curve'], color='#5b8def', alpha=0.6,
                    linewidth=1)
        # plot median
        if recs:
            naive_arr = np.array([r['naive_curve'] for r in recs])
            aligned_arr = np.array([r['aligned_curve'] for r in recs])
            alphas = recs[0]['alphas']
            ax.plot(alphas, np.median(naive_arr, axis=0), color='black',
                    linewidth=2, label='naive (median)')
            ax.plot(alphas, np.median(aligned_arr, axis=0), color='#1f77b4',
                    linewidth=2, label='head-aligned (median)')
        ax.set_title(_short(s))
        ax.set_xlabel(r'$\alpha$')
        if ax is axes[0]:
            ax.set_ylabel('CE loss')
            ax.legend(fontsize=8)
    plt.suptitle('Barrier curves (one line per pair; bold = median)', fontsize=11)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_curves.pdf", bbox_inches='tight')
    plt.savefig(fig_dir / "fig_curves.png", bbox_inches='tight', dpi=160)
    plt.close()


def make_diagnostic_figure(out_dir: Path, fig_dir: Path, cfg: dict):
    with open(out_dir / "per_scheme_summary.json") as f:
        per_scheme = json.load(f)
    schemes = cfg['init_schemes']
    diag_keys = ['prev_token', 'diagonal', 'induction', 'copy_score', 'pattern_entropy']
    titles = {'prev_token': 'Prev-token attn',
              'diagonal': 'Diagonal attn',
              'induction': 'Induction attn',
              'copy_score': 'OV copy score',
              'pattern_entropy': 'Attn entropy'}

    n_schemes = len(schemes)
    n_keys = len(diag_keys)

    fig, axes = plt.subplots(n_schemes, n_keys, figsize=(2.5 * n_keys, 2.0 * n_schemes),
                             squeeze=False)
    for si, sname in enumerate(schemes):
        sentry = next(s for s in per_scheme if s['scheme'] == sname)
        # mean over seeds
        for ki, key in enumerate(diag_keys):
            arr = np.array([sd['diag_final'][key] for sd in sentry['seeds']])
            mean_arr = arr.mean(axis=0)  # (L, H)
            ax = axes[si, ki]
            im = ax.imshow(mean_arr, aspect='auto', vmin=0, vmax=None,
                           cmap='viridis')
            ax.set_xticks(range(mean_arr.shape[1]))
            ax.set_yticks(range(mean_arr.shape[0]))
            ax.set_yticklabels([f'L{li}' for li in range(mean_arr.shape[0])])
            ax.set_xticklabels([f'H{hi}' for hi in range(mean_arr.shape[1])])
            for li in range(mean_arr.shape[0]):
                for hi in range(mean_arr.shape[1]):
                    ax.text(hi, li, f"{mean_arr[li, hi]:.2f}",
                            ha='center', va='center', fontsize=7,
                            color='white' if mean_arr[li, hi] < (mean_arr.max() / 2) else 'black')
            if si == 0:
                ax.set_title(titles[key], fontsize=10)
            if ki == 0:
                ax.set_ylabel(_short(sname), fontsize=10)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.suptitle('Per-head circuit diagnostics (mean over seeds)', fontsize=12)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_diagnostics.pdf", bbox_inches='tight')
    plt.savefig(fig_dir / "fig_diagnostics.png", bbox_inches='tight', dpi=160)
    plt.close()


def make_test_loss_figure(out_dir: Path, fig_dir: Path, cfg: dict):
    with open(out_dir / "per_scheme_summary.json") as f:
        per_scheme = json.load(f)
    schemes = cfg['init_schemes']
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.0))
    data_loss = [[s['test_loss'] for s in next(p for p in per_scheme if p['scheme'] == sn)['seeds']]
                 for sn in schemes]
    data_acc = [[s['test_acc'] for s in next(p for p in per_scheme if p['scheme'] == sn)['seeds']]
                for sn in schemes]
    ax[0].boxplot(data_loss, labels=[_short(s) for s in schemes], showmeans=True, widths=0.6)
    ax[0].set_title('Test cross-entropy')
    ax[0].set_ylabel('CE loss')
    ax[0].tick_params(axis='x', rotation=20)
    ax[1].boxplot(data_acc, labels=[_short(s) for s in schemes], showmeans=True, widths=0.6)
    ax[1].set_title('Test next-token accuracy')
    ax[1].set_ylabel('top-1 accuracy')
    ax[1].tick_params(axis='x', rotation=20)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_test_loss.pdf", bbox_inches='tight')
    plt.savefig(fig_dir / "fig_test_loss.png", bbox_inches='tight', dpi=160)
    plt.close()


def make_all_figures(out_dir: Path, fig_dir: Path, cfg: dict):
    fig_dir.mkdir(parents=True, exist_ok=True)
    try:
        make_summary_figure(out_dir, fig_dir, cfg)
    except Exception as e:
        logger.warning("summary figure failed: %s", e)
    try:
        make_barrier_curves(out_dir, fig_dir, cfg)
    except Exception as e:
        logger.warning("barrier curves figure failed: %s", e)
    try:
        make_diagnostic_figure(out_dir, fig_dir, cfg)
    except Exception as e:
        logger.warning("diagnostic figure failed: %s", e)
    try:
        make_test_loss_figure(out_dir, fig_dir, cfg)
    except Exception as e:
        logger.warning("test_loss figure failed: %s", e)
    # Role-consistency figures (depend on role_consistency.json)
    try:
        from .role_consistency_figure import (
            role_consistency_panel, init_vs_final_diagnostic)
        role_consistency_panel(out_dir, fig_dir, cfg['init_schemes'])
        init_vs_final_diagnostic(out_dir, fig_dir, cfg['init_schemes'])
    except Exception as e:
        logger.warning("role-consistency figure failed: %s", e)
    # Headline 4-panel figure (the final summary)
    try:
        from .headline_figure import make_headline
        make_headline(out_dir, fig_dir, cfg['init_schemes'],
                      title_suffix=f": {cfg['experiment_name']}")
    except Exception as e:
        logger.warning("headline figure failed: %s", e)


__all__ = [
    'make_all_figures', 'make_summary_figure', 'make_barrier_curves',
    'make_diagnostic_figure', 'make_test_loss_figure',
]
