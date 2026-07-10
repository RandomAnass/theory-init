"""Headline 4-panel figure for the tiny-transformer THEORY-INIT pilot.

Panels:
  (a) init-time and trained naive distances (boxplot, normalised)
  (b) naive vs head-aligned barriers (paired bar)
  (c) identity head-match rate (boxplot)
  (d) prev-token attention at L0 H0 across schemes (init vs final)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SCHEME_LABELS = {
    'random':                 'Random',
    'identity':               'Identity',
    'head_theory_strong':     r'HT($\epsilon$=0.05)',
    'head_theory_moderate':   r'HT($\epsilon$=0.20)',
    'head_theory_scrambled':  'Scrambled',
}
SCHEME_COLORS = {
    'random':                 '#888888',
    'identity':               '#1f77b4',
    'head_theory_strong':     '#d62728',
    'head_theory_moderate':   '#ff7f0e',
    'head_theory_scrambled':  '#2ca02c',
}


def make_headline(out_dir: Path, fig_dir: Path, schemes: list[str], title_suffix=''):
    with open(out_dir / "pair_records.json") as f:
        pairs = json.load(f)
    with open(out_dir / "role_consistency.json") as f:
        rc = json.load(f)

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    n_schemes = len(schemes)
    xs = np.arange(n_schemes)
    labels = [SCHEME_LABELS.get(s, s) for s in schemes]

    # ---- panel (a): d0 + d_nv as paired boxplots
    ax = axes[0]
    w = 0.36
    d0_data = [[r['d0'] for r in pairs if r['scheme'] == s] for s in schemes]
    dnv_data = [[r['d_nv'] for r in pairs if r['scheme'] == s] for s in schemes]
    bp1 = ax.boxplot(d0_data, positions=xs - w / 2, widths=w * 0.8,
                     patch_artist=True, showmeans=False)
    for patch in bp1['boxes']:
        patch.set_facecolor('#cccccc')
    bp2 = ax.boxplot(dnv_data, positions=xs + w / 2, widths=w * 0.8,
                     patch_artist=True, showmeans=False)
    for patch in bp2['boxes']:
        patch.set_facecolor('#5b8def')
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=20, fontsize=9)
    ax.set_title(r'(a) Init ($d_0$, gray) and trained ($d_{\mathrm{nv}}$, blue) distance')
    ax.set_ylabel(r'$\|\theta^A - \theta^B\|_F$')
    ax.grid(axis='y', alpha=0.3)

    # ---- panel (b): naive vs head-aligned barriers
    ax = axes[1]
    naive_med = [np.median([r['naive_barrier'] for r in pairs if r['scheme'] == s])
                 for s in schemes]
    aligned_med = [np.median([r['aligned_barrier'] for r in pairs if r['scheme'] == s])
                   for s in schemes]
    naive_q = [np.percentile([r['naive_barrier'] for r in pairs if r['scheme'] == s],
                             [25, 75]) for s in schemes]
    aligned_q = [np.percentile([r['aligned_barrier'] for r in pairs if r['scheme'] == s],
                               [25, 75]) for s in schemes]
    err_n = np.array([[m - q[0], q[1] - m] for m, q in zip(naive_med, naive_q)]).T
    err_a = np.array([[m - q[0], q[1] - m] for m, q in zip(aligned_med, aligned_q)]).T
    ax.bar(xs - 0.18, naive_med, 0.36, yerr=err_n, capsize=2,
           label='Naive', color='#bbbbbb')
    ax.bar(xs + 0.18, aligned_med, 0.36, yerr=err_a, capsize=2,
           label='Head-aligned', color='#5b8def')
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=20, fontsize=9)
    ax.set_title('(b) Loss barrier (median, IQR)')
    ax.set_ylabel(r'$\mathcal{B}$ (CE)')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    # ---- panel (c): identity match rate
    ax = axes[2]
    init_data = [[r['id_match_init'] for r in pairs if r['scheme'] == s] for s in schemes]
    train_data = [[r['id_match_trained'] for r in pairs if r['scheme'] == s] for s in schemes]
    init_med = [np.median(d) for d in init_data]
    train_med = [np.median(d) for d in train_data]
    init_q = [np.percentile(d, [25, 75]) for d in init_data]
    train_q = [np.percentile(d, [25, 75]) for d in train_data]
    err_i = np.array([[m - q[0], q[1] - m] for m, q in zip(init_med, init_q)]).T
    err_t = np.array([[m - q[0], q[1] - m] for m, q in zip(train_med, train_q)]).T
    ax.bar(xs - 0.18, init_med, 0.36, yerr=err_i, capsize=2,
           label='At init', color='#bbbbbb')
    ax.bar(xs + 0.18, train_med, 0.36, yerr=err_t, capsize=2,
           label='Trained', color='#5b8def')
    # Random baseline = 1/H = 0.25 for H=4
    H = 4
    ax.axhline(1 / H, linestyle='--', color='red', alpha=0.5, label=f'1/H = {1/H:.2f}')
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=20, fontsize=9)
    ax.set_title(r'(c) Identity head-match rate')
    ax.set_ylabel('frac. of head slots with $P^* = I$')
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    # ---- panel (d): prev-token at L0 H0
    ax = axes[3]
    init_means = []; init_stds = []; fin_means = []; fin_stds = []
    for s in schemes:
        d = rc[s]['prev_token']
        init_means.append(d['init_mean'][0][0] if d['init_mean'] else 0)
        init_stds.append(d['init_std'][0][0] if d['init_std'] else 0)
        fin_means.append(d['final_mean'][0][0])
        fin_stds.append(d['final_std'][0][0])
    ax.bar(xs - 0.18, init_means, 0.36, yerr=init_stds, capsize=3,
           label='At init', color='#bbbbbb')
    ax.bar(xs + 0.18, fin_means, 0.36, yerr=fin_stds, capsize=3,
           label='Trained', color='#5b8def')
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=20, fontsize=9)
    ax.set_title(r'(d) L0 H0 prev-token attention')
    ax.set_ylabel('avg attn mass on $s = t-1$')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    plt.suptitle(f'Tiny-transformer THEORY-INIT{title_suffix}', fontsize=12, y=1.04)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_headline.pdf", bbox_inches='tight')
    plt.savefig(fig_dir / "fig_headline.png", bbox_inches='tight', dpi=160)
    plt.close()


__all__ = ['make_headline']
