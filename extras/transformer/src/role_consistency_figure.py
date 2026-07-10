"""Role-consistency figure: shows how each scheme places head roles
across seeds, with error bars."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SCHEME_LABELS = {
    'random':                 'Random',
    'identity':               'Identity-ish',
    'head_theory_strong':     r'HT ($\epsilon{=}0.05$)',
    'head_theory_moderate':   r'HT ($\epsilon{=}0.20$)',
    'head_theory_scrambled':  'HT (scrambled)',
}
SCHEME_COLORS = {
    'random':                 '#888888',
    'identity':               '#1f77b4',
    'head_theory_strong':     '#d62728',
    'head_theory_moderate':   '#ff7f0e',
    'head_theory_scrambled':  '#2ca02c',
}


def role_consistency_panel(out_dir: Path, fig_dir: Path, schemes: list[str]):
    """4-panel: per-head value (mean +/- std) across seeds for each
    diagnostic; one panel per (layer, diagnostic) of interest.

    The scheme that *successfully* places a role at a fixed head will
    show low std and a high (or low, depending on direction) mean at
    that head; schemes without role assignment have flat distributions.
    """
    with open(out_dir / "role_consistency.json") as f:
        rc = json.load(f)

    # The four key (layer, diag) panels:
    panels = [
        (0, 'prev_token', 'L0: previous-token attention\n(prescribed: HT head 0)'),
        (0, 'diagonal',   'L0: diagonal attention\n(prescribed: HT head 1)'),
        (1, 'induction_normed', 'L1: induction (normed mass)\n(prescribed: HT head 0)'),
        (0, 'pattern_entropy', 'L0: attention entropy (lower = more focused)'),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for (li, dkey, title), ax in zip(panels, axes.flatten()):
        # x positions: head index; one bar group per scheme
        # n_schemes = len(schemes); bar width = 0.8 / n_schemes
        n_schemes = len(schemes)
        H = len(rc[schemes[0]][dkey]['final_mean'][li])
        x = np.arange(H)
        w = 0.8 / n_schemes
        for si, sn in enumerate(schemes):
            mean = np.array(rc[sn][dkey]['final_mean'])[li]
            std = np.array(rc[sn][dkey]['final_std'])[li]
            ax.bar(x + (si - (n_schemes - 1) / 2) * w, mean, w,
                   yerr=std, capsize=2,
                   label=SCHEME_LABELS.get(sn, sn),
                   color=SCHEME_COLORS.get(sn, '#444'))
        ax.set_xticks(x)
        ax.set_xticklabels([f'H{h}' for h in range(H)])
        ax.set_title(title, fontsize=10)
        ax.grid(axis='y', alpha=0.3)
    axes.flatten()[0].legend(fontsize=8, loc='upper right')
    plt.suptitle('Per-head circuit diagnostics across seeds (mean ± std)',
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_role_consistency.pdf", bbox_inches='tight')
    plt.savefig(fig_dir / "fig_role_consistency.png", bbox_inches='tight', dpi=160)
    plt.close()


def init_vs_final_diagnostic(out_dir: Path, fig_dir: Path, schemes: list[str]):
    """Two-panel: init vs final, focusing on prev-token at L0 H0 and
    induction at L1 H0 — the two key prescribed roles."""
    with open(out_dir / "role_consistency.json") as f:
        rc = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    targets = [
        (0, 0, 'prev_token', 'L0 H0: previous-token attention'),
        (1, 0, 'induction_normed', 'L1 H0: induction (normed)'),
    ]
    for (li, hi, dkey, title), ax in zip(targets, axes):
        x = np.arange(len(schemes))
        init_means = []; init_stds = []
        fin_means = []; fin_stds = []
        for sn in schemes:
            d = rc[sn][dkey]
            if d['init_mean'] is not None:
                init_means.append(d['init_mean'][li][hi])
                init_stds.append(d['init_std'][li][hi])
            else:
                init_means.append(0); init_stds.append(0)
            fin_means.append(d['final_mean'][li][hi])
            fin_stds.append(d['final_std'][li][hi])
        w = 0.36
        ax.bar(x - w / 2, init_means, w, yerr=init_stds, capsize=3,
               label='At init (t=0)', color='#bbbbbb')
        ax.bar(x + w / 2, fin_means, w, yerr=fin_stds, capsize=3,
               label='After training', color='#5b8def')
        ax.set_xticks(x)
        ax.set_xticklabels([SCHEME_LABELS.get(s, s) for s in schemes],
                           rotation=20, fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        ax.legend(fontsize=9)
    plt.suptitle('Prescribed head roles persist through training', fontsize=12)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_init_vs_final.pdf", bbox_inches='tight')
    plt.savefig(fig_dir / "fig_init_vs_final.png", bbox_inches='tight', dpi=160)
    plt.close()


__all__ = ['role_consistency_panel', 'init_vs_final_diagnostic']
