#!/usr/bin/env python3
"""
analysis.py — Generate paper-ready tables and plots from experiment results.

Usage:
    python analysis.py <results>.json
    python analysis.py <results>.json --format latex
    python analysis.py <results>.json --plot <name>
"""
import json, sys, argparse, logging
import numpy as np
from pathlib import Path
from collections import defaultdict

logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

RESULTS_DIR = Path(__file__).parent.parent / "results"
FIGS_DIR = Path(__file__).parent.parent / "figures"

METHOD_COLORS = {
    'theory': '#2166ac', 'xavier': '#b2182b', 'he': '#ef8a62',
    'orthogonal': '#67a9cf', 'lecun': '#d1e5f0',
    'lsuv': '#fddbc7', 'data_dependent': '#4393c3',
    # Warmstart-specific methods
    'theory_init': '#2166ac', 'warm_start': '#b2182b',
    'shrink_perturb': '#ef8a62', 'dash': '#d6604d',
    'residual_network': '#f4a582', 'he_cold': '#d1e5f0',
    'transfer': '#92c5de', 'data_dep': '#4393c3',
}
METHOD_ORDER = ['theory', 'he', 'xavier', 'orthogonal', 'lecun', 'lsuv', 'data_dependent']


def load_results(paths) -> list:
    """Load and merge multiple result JSON files."""
    all_results = []
    for p in paths:
        with open(p) as f:
            data = json.load(f)
            if isinstance(data, list):
                all_results.extend(data)
            else:
                all_results.append(data)
    return all_results


def group_by(results, *keys) -> dict:
    """Group results by one or more keys."""
    groups = defaultdict(list)
    for r in results:
        key = tuple(r.get(k) for k in keys)
        if len(keys) == 1:
            key = key[0]
        groups[key].append(r)
    return dict(groups)


def _iter_epoch_logs(run: dict):
    """Return a normalized list of per-epoch logs.

    Supports:
      - main runs: `run['logs']` list of dicts with `epoch`, `test_mse`, `test_linf`
      - warmstart runs: `run['curve']` list of (epoch, mse, linf)
    """
    logs = run.get('logs')
    if isinstance(logs, list) and logs:
        return logs
    curve = run.get('curve')
    if isinstance(curve, list) and curve:
        out = []
        for item in curve:
            try:
                e, mse, linf = item
            except Exception:
                continue
            out.append({'epoch': int(e), 'test_mse': float(mse), 'test_linf': float(linf)})
        return out
    return []


# ============================================================
# SUMMARY TABLE (Table 1 in paper)
# ============================================================
def make_summary_table(results, fmt='markdown'):
    """Main comparison table: init MSE, final MSE, epochs-to-threshold."""
    by_exp = group_by(results, 'experiment')
    rows = []

    for exp_name in sorted(by_exp.keys()):
        exp_results = by_exp[exp_name]
        by_method = group_by(exp_results, 'method')

        row = {'experiment': exp_name}
        for method in METHOD_ORDER:
            if method not in by_method:
                continue
            runs = by_method[method]
            init_mses = [r['init_mse'] for r in runs]
            final_mses = [r['final_mse'] for r in runs]
            e1e3 = [r.get('epochs_to_1e3', -1) for r in runs if r.get('epochs_to_1e3', -1) >= 0]

            row[f'{method}_init_mean'] = np.mean(init_mses)
            row[f'{method}_init_std'] = np.std(init_mses)
            row[f'{method}_final_mean'] = np.mean(final_mses)
            row[f'{method}_final_std'] = np.std(final_mses)
            row[f'{method}_e1e3_mean'] = np.mean(e1e3) if e1e3 else -1
            row[f'{method}_e1e3_std'] = np.std(e1e3) if e1e3 else 0
            row[f'{method}_n'] = len(runs)
        rows.append(row)

    if fmt == 'latex':
        return _table_latex(rows)
    return _table_markdown(rows)


def _table_markdown(rows, methods=None):
    """Generate markdown comparison table for all available methods.

    If ``methods`` is None, uses METHOD_ORDER. Columns: Init MSE, Final MSE,
    Epochs→1e-3 for each method present in the data.
    """
    if methods is None:
        methods = METHOD_ORDER
    # Determine which methods actually have data
    active = [m for m in methods if any(r.get(f'{m}_final_mean') is not None for r in rows)]
    if not active:
        return "(no results to display)"

    def _fmt(val, std=None, default='-'):
        if val is None or (isinstance(val, float) and val < 0):
            return default
        s = f"{val:.2e}" if isinstance(val, float) else str(val)
        if std is not None and isinstance(std, float) and std > 0:
            s += f"\u00b1{std:.1e}"
        return s

    def _fmte(val, std=None):
        if val is None or val < 0:
            return '—'
        s = f"{val:.0f}"
        if std is not None and std > 0:
            s += f"\u00b1{std:.0f}"
        return s

    # Header
    hdr_parts = ["| Target"]
    sep_parts = ["|--------"]
    for m in active:
        label = m.capitalize()
        hdr_parts += [f" {label} Init", f"{label} Final", f"{label}→1e-3"]
        sep_parts += ["--------:", "--------:", "--------:"]
    hdr = " | ".join(hdr_parts) + " |"
    sep = "|".join(sep_parts) + "|"

    lines = [hdr, sep]
    for r in rows:
        parts = [f"| {r['experiment']:20s}"]
        for m in active:
            parts.append(_fmt(r.get(f'{m}_init_mean'), r.get(f'{m}_init_std')))
            parts.append(_fmt(r.get(f'{m}_final_mean'), r.get(f'{m}_final_std')))
            parts.append(_fmte(r.get(f'{m}_e1e3_mean'), r.get(f'{m}_e1e3_std')))
        lines.append(" | ".join(parts) + " |")
    return '\n'.join(lines)


def _table_latex(rows, methods=None):
    """Generate LaTeX comparison table for all available methods."""
    if methods is None:
        methods = METHOD_ORDER
    active = [m for m in methods if any(r.get(f'{m}_final_mean') is not None for r in rows)]
    if not active:
        return "% no results"

    n = len(active)
    col_spec = "l" + "ccc" * n
    lines = [
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
    ]
    # Two-level header
    multi = " & ".join(rf"\multicolumn{{3}}{{c}}{{{m.capitalize()}}}" for m in active)
    lines.append(f"Target & {multi} \\\\")
    sub = " & ".join(["Init & Final & $\\to 10^{-3}$"] * n)
    lines.append(f" & {sub} \\\\")
    lines.append(r"\midrule")

    def _f(val, std=None):
        if val is None:
            return '—'
        if isinstance(val, float) and val >= 0:
            s = f"{val:.1e}"
            if std is not None and isinstance(std, float) and std > 0:
                s += f" $\\pm$ {std:.0e}"
            return s
        return '—'

    def _e(val, std=None):
        if val is None or val < 0:
            return '—'
        s = f"{val:.0f}"
        if std is not None and std > 0:
            s += f" $\\pm$ {std:.0f}"
        return s

    for r in rows:
        parts = [r['experiment']]
        for m in active:
            parts.append(_f(r.get(f'{m}_init_mean'), r.get(f'{m}_init_std')))
            parts.append(_f(r.get(f'{m}_final_mean'), r.get(f'{m}_final_std')))
            parts.append(_e(r.get(f'{m}_e1e3_mean'), r.get(f'{m}_e1e3_std')))
        lines.append(" & ".join(parts) + " \\\\")

    lines += [r"\bottomrule", r"\end{tabular}"]
    return '\n'.join(lines)


# ============================================================
# STATISTICAL TESTS
# ============================================================
def _rank_biserial(theory_vals, base_vals):
    """Rank-biserial correlation (effect size for Wilcoxon signed-rank).

    r = 1 − (2T / (n(n+1)/2))  where T is the Wilcoxon statistic (sum of
    ranks favoring the null). Positive r → theory wins on average.
    """
    from scipy.stats import wilcoxon as _wil
    diffs = np.array(base_vals) - np.array(theory_vals)
    nonzero = diffs[diffs != 0]
    n = len(nonzero)
    if n < 2:
        return 0.0
    stat, _ = _wil(nonzero, alternative='two-sided')
    return 1.0 - 2.0 * stat / (n * (n + 1) / 2)


def _holm_bonferroni(p_values):
    """Holm-Bonferroni step-down correction.

    Returns array of adjusted p-values (same order as input).
    """
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.zeros(m)
    cummax = 0.0
    for i, idx in enumerate(order):
        adj = p_values[idx] * (m - i)
        cummax = max(cummax, adj)
        adjusted[idx] = min(cummax, 1.0)
    return adjusted.tolist()


def _bootstrap_ci(values, confidence=0.95, n_boot=10000, seed=42):
    """Bootstrap confidence interval for the mean."""
    rng = np.random.RandomState(seed)
    vals = np.asarray(values)
    means = np.array([vals[rng.randint(0, len(vals), len(vals))].mean()
                       for _ in range(n_boot)])
    alpha = 1.0 - confidence
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return lo, hi


def wilcoxon_test(results, alternative='two-sided'):
    """Wilcoxon signed-rank test: theory vs each baseline on final MSE.

    Includes Holm-Bonferroni correction, rank-biserial effect sizes,
    and 95% bootstrap CIs for mean final MSE.

    Args:
        results: list of result dicts
        alternative: 'two-sided' (default), 'less', or 'greater'
    """
    from scipy.stats import wilcoxon
    by_exp = group_by(results, 'experiment')
    tests = []
    for exp_name, exp_results in sorted(by_exp.items()):
        by_method = group_by(exp_results, 'method')
        if 'theory' not in by_method:
            continue
        theory_finals = sorted(by_method['theory'], key=lambda r: r['seed'])
        theory_by_seed = {r['seed']: r['final_mse'] for r in theory_finals}
        for baseline in ['he', 'xavier', 'orthogonal', 'lecun', 'lsuv', 'data_dependent']:
            if baseline not in by_method:
                continue
            base_runs = sorted(by_method[baseline], key=lambda r: r['seed'])
            base_by_seed = {r['seed']: r['final_mse'] for r in base_runs}
            # Inner-join on seed for correct paired test
            common = sorted(set(theory_by_seed) & set(base_by_seed))
            if len(common) < 5:
                continue
            theory_vals = [theory_by_seed[s] for s in common]
            base_vals = [base_by_seed[s] for s in common]
            try:
                stat, p = wilcoxon(theory_vals, base_vals,
                                   alternative=alternative)
                r_effect = _rank_biserial(theory_vals, base_vals)
                theory_ci = _bootstrap_ci(theory_vals)
                base_ci = _bootstrap_ci(base_vals)
                tests.append({
                    'experiment': exp_name, 'baseline': baseline,
                    'n': len(common), 'statistic': stat,
                    'p_value': p,           # uncorrected
                    'effect_size_r': r_effect,
                    'theory_mean': float(np.mean(theory_vals)),
                    'theory_ci_95': theory_ci,
                    'baseline_mean': float(np.mean(base_vals)),
                    'baseline_ci_95': base_ci,
                    'theory_wins': sum(t < b for t, b
                                       in zip(theory_vals, base_vals)),
                })
            except Exception:
                pass

    # Holm-Bonferroni correction across all comparisons
    if tests:
        raw_ps = [t['p_value'] for t in tests]
        adj_ps = _holm_bonferroni(raw_ps)
        for t, ap in zip(tests, adj_ps):
            t['p_adjusted'] = ap

    return tests


# ============================================================
# INIT ADVANTAGE RATIO TABLE (key paper metric)
# ============================================================
def init_advantage_table(results):
    """Compute init_mse(baseline) / init_mse(theory) ratios."""
    by_exp = group_by(results, 'experiment')
    rows = []
    for exp_name in sorted(by_exp.keys()):
        by_method = group_by(by_exp[exp_name], 'method')
        if 'theory' not in by_method:
            continue
        t_init = np.median([r['init_mse'] for r in by_method['theory']])
        row = {'experiment': exp_name, 'theory_init': t_init}
        for bl in ['he', 'xavier', 'orthogonal']:
            if bl in by_method:
                bl_init = np.median([r['init_mse'] for r in by_method[bl]])
                row[f'{bl}_ratio'] = bl_init / max(t_init, 1e-15)
        rows.append(row)
    return rows


# ============================================================
# PLOTS
# ============================================================
def plot_convergence_curves(results, targets=None, save_dir=None):
    """Loss curves: theory vs baselines for selected targets."""
    if not HAS_MPL:
        logger.warning("matplotlib not available, skipping plots")
        return
    save_dir = Path(save_dir or FIGS_DIR)
    save_dir.mkdir(exist_ok=True)

    by_exp = group_by(results, 'experiment')
    if targets:
        by_exp = {k: v for k, v in by_exp.items() if k in targets}

    for exp_name, exp_results in sorted(by_exp.items()):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        by_method = group_by(exp_results, 'method')
        for method in METHOD_ORDER:
            if method not in by_method:
                continue
            runs = by_method[method]
            # Collect all epoch logs
            all_epochs, all_mse, all_linf = defaultdict(list), defaultdict(list), defaultdict(list)
            for r in runs:
                for log in _iter_epoch_logs(r):
                    e = log['epoch']
                    all_mse[e].append(log['test_mse'])
                    all_linf[e].append(log['test_linf'])

            epochs = sorted(all_mse.keys())
            if not epochs:
                continue
            mse_mean = [np.mean(all_mse[e]) for e in epochs]
            mse_lo = [np.percentile(all_mse[e], 25) for e in epochs]
            mse_hi = [np.percentile(all_mse[e], 75) for e in epochs]

            color = METHOD_COLORS.get(method, 'gray')
            lw = 2.5 if method == 'theory' else 1.2
            axes[0].semilogy(epochs, mse_mean, color=color, lw=lw, label=method)
            axes[0].fill_between(epochs, mse_lo, mse_hi, color=color, alpha=0.15)

            linf_mean = [np.mean(all_linf[e]) for e in epochs]
            axes[1].semilogy(epochs, linf_mean, color=color, lw=lw, label=method)

        for ax, title in zip(axes, ['Test MSE', r'Test $L^\infty$']):
            ax.set_xlabel('Epoch')
            ax.set_ylabel(title)
            ax.set_title(f'{exp_name}')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(save_dir / f'convergence_{exp_name}.pdf', dpi=150, bbox_inches='tight')
        plt.close(fig)
        logger.info("Saved convergence_%s.pdf", exp_name)


def plot_function_zoo(results, save_dir=None):
    """Bar chart: init MSE across all functions, theory vs He vs Xavier."""
    if not HAS_MPL:
        return
    save_dir = Path(save_dir or FIGS_DIR)
    save_dir.mkdir(exist_ok=True)

    by_exp = group_by(results, 'experiment')
    exps = sorted(by_exp.keys())
    methods_to_show = ['theory', 'he', 'xavier']

    fig, ax = plt.subplots(figsize=(max(12, len(exps)*0.5), 5))
    x = np.arange(len(exps))
    width = 0.25

    for i, method in enumerate(methods_to_show):
        vals = []
        for exp in exps:
            by_m = group_by(by_exp[exp], 'method')
            if method in by_m:
                vals.append(np.median([r['init_mse'] for r in by_m[method]]))
            else:
                vals.append(np.nan)
        vals = np.array(vals)
        vals = np.maximum(vals, 1e-12)  # floor for log scale
        ax.bar(x + i*width, vals, width, label=method,
               color=METHOD_COLORS.get(method, 'gray'), alpha=0.85)

    ax.set_yscale('log')
    ax.set_xticks(x + width)
    ax.set_xticklabels(exps, rotation=60, ha='right', fontsize=7)
    ax.set_ylabel('Init MSE (log scale)')
    ax.set_title('Function Zoo: Initial Error by Initialization Method')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_dir / 'function_zoo.pdf', dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info("Saved function_zoo.pdf")


def plot_overcapacity(results, save_dir=None):
    """Width vs final MSE for each target, showing gap closes with overcapacity."""
    if not HAS_MPL:
        return
    save_dir = Path(save_dir or FIGS_DIR)
    save_dir.mkdir(exist_ok=True)

    by_target = group_by(results, 'target')
    n_targets = len(by_target)
    fig, axes = plt.subplots(1, n_targets, figsize=(4*n_targets, 4), squeeze=False)

    for idx, (target, runs) in enumerate(sorted(by_target.items())):
        ax = axes[0][idx]
        by_method = group_by(runs, 'method')
        for method in METHOD_ORDER:
            if method not in by_method:
                continue
            m_runs = by_method[method]
            by_w = group_by(m_runs, 'width')
            widths = sorted(by_w.keys())
            means = [np.mean([r['final_mse'] for r in by_w[w]]) for w in widths]
            ax.semilogy(widths, means, 'o-', color=METHOD_COLORS.get(method, 'gray'),
                       label=method, lw=2 if method == 'theory' else 1)
        ax.set_xlabel('Width')
        ax.set_ylabel('Final MSE')
        ax.set_title(target)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_dir / 'overcapacity.pdf', dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info("Saved overcapacity.pdf")


def plot_lr_sensitivity(results, save_dir=None):
    """LR vs final MSE heatmap/lines."""
    if not HAS_MPL:
        return
    save_dir = Path(save_dir or FIGS_DIR)
    save_dir.mkdir(exist_ok=True)

    by_target = group_by(results, 'target')
    n_targets = len(by_target)
    fig, axes = plt.subplots(1, n_targets, figsize=(4*n_targets, 4), squeeze=False)

    for idx, (target, runs) in enumerate(sorted(by_target.items())):
        ax = axes[0][idx]
        by_method = group_by(runs, 'method')
        for method in METHOD_ORDER:
            if method not in by_method:
                continue
            m_runs = by_method[method]
            by_lr = group_by(m_runs, 'lr')
            lrs = sorted(by_lr.keys())
            means = [np.mean([r['final_mse'] for r in by_lr[l]]) for l in lrs]
            ax.semilogy(lrs, means, 'o-', color=METHOD_COLORS.get(method, 'gray'),
                       label=method, lw=2 if method == 'theory' else 1)
        ax.set_xscale('log')
        ax.set_xlabel('Learning Rate')
        ax.set_ylabel('Final MSE')
        ax.set_title(target)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_dir / 'lr_sensitivity.pdf', dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info("Saved lr_sensitivity.pdf")


def _get_depth(r):
    """Extract number of hidden layers from a result dict."""
    if 'depth' in r:
        return r['depth']
    arch = r.get('arch', [])
    return max(len(arch) - 2, 0)  # subtract input + output dims


def plot_depth_ablation(results, save_dir=None, max_cols=6):
    """Depth vs final MSE for each target, comparing init methods.

    Derives depth from ``arch`` field if ``depth`` is absent.
    Skips targets that have fewer than 2 distinct depth values.
    """
    if not HAS_MPL:
        return
    save_dir = Path(save_dir or FIGS_DIR)
    save_dir.mkdir(exist_ok=True)

    # Inject depth into each result
    for r in results:
        r.setdefault('depth', _get_depth(r))

    by_target = group_by(results, 'target')
    # Filter targets with >= 2 depths
    valid = {t: runs for t, runs in by_target.items()
             if len(set(r['depth'] for r in runs)) >= 2}
    n_targets = len(valid)
    if n_targets == 0:
        logger.info("No targets with multiple depths found for depth ablation.")
        return

    ncols = min(n_targets, max_cols)
    nrows = (n_targets + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 4*nrows),
                             squeeze=False)
    for idx, (target, runs) in enumerate(sorted(valid.items())):
        ax = axes[idx // ncols][idx % ncols]
        by_method = group_by(runs, 'method')
        for method in METHOD_ORDER:
            if method not in by_method:
                continue
            m_runs = by_method[method]
            by_d = group_by(m_runs, 'depth')
            depths = sorted(by_d.keys())
            means = [np.mean([r['final_mse'] for r in by_d[d]]) for d in depths]
            stds = [np.std([r['final_mse'] for r in by_d[d]]) for d in depths]
            color = METHOD_COLORS.get(method, 'gray')
            lw = 2.5 if method == 'theory' else 1.2
            ax.semilogy(depths, means, 'o-', color=color, lw=lw, label=method)
            lo = [max(m - s, 1e-15) for m, s in zip(means, stds)]
            hi = [m + s for m, s in zip(means, stds)]
            ax.fill_between(depths, lo, hi, color=color, alpha=0.1)
        ax.set_xlabel('Depth (# hidden layers)')
        ax.set_ylabel('Final MSE')
        ax.set_title(target)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    # Hide unused axes
    for idx in range(n_targets, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle('Depth Ablation', fontsize=13)
    fig.tight_layout()
    fig.savefig(save_dir / 'depth_ablation.pdf', dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info("Saved depth_ablation.pdf")


def plot_gradient_health(results, targets=None, save_dir=None):
    """Gradient norms and dead ReLU % over training."""
    if not HAS_MPL:
        return
    save_dir = Path(save_dir or FIGS_DIR)
    save_dir.mkdir(exist_ok=True)

    by_exp = group_by(results, 'experiment')
    if targets:
        by_exp = {k: v for k, v in by_exp.items() if k in targets}

    for exp_name, exp_results in sorted(by_exp.items()):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        by_method = group_by(exp_results, 'method')

        for method in ['theory', 'he']:
            if method not in by_method:
                continue
            runs = by_method[method]
            all_gnorm, all_dead = defaultdict(list), defaultdict(list)
            for r in runs:
                for log in _iter_epoch_logs(r):
                    e = log['epoch']
                    g = log.get('grad_norm_total')
                    if g is not None:
                        all_gnorm[e].append(g)
                    dead = log.get('dead_relu_fracs')
                    if dead:
                        all_dead[e].append(np.mean(dead))

            epochs = sorted(all_gnorm.keys())
            if not epochs and not all_dead:
                continue
            color = METHOD_COLORS.get(method, 'gray')
            lw = 2 if method == 'theory' else 1.2

            if epochs:
                gnorms = [np.mean(all_gnorm[e]) for e in epochs]
                axes[0].semilogy(epochs, gnorms, color=color, lw=lw, label=method)

            if all_dead:
                deads = [np.mean(all_dead[e]) for e in epochs if e in all_dead]
                ep_d = [e for e in epochs if e in all_dead]
                axes[1].plot(ep_d, deads, color=color, lw=lw, label=method)

        axes[0].set_title(f'{exp_name} — Gradient Norm')
        axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('‖∇‖')
        axes[0].legend(); axes[0].grid(True, alpha=0.3)
        axes[1].set_title(f'{exp_name} — Dead ReLU %')
        axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Fraction dead')
        axes[1].legend(); axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(save_dir / f'gradients_{exp_name}.pdf', dpi=150, bbox_inches='tight')
        plt.close(fig)


# ============================================================
# COMPREHENSIVE REPORT
# ============================================================
def generate_report(results, out_dir=None):
    """Generate all tables and plots from a main results file."""
    out_dir = Path(out_dir or FIGS_DIR)
    out_dir.mkdir(exist_ok=True)

    logger.info("\n=== SUMMARY TABLE (Markdown) ===")
    logger.info("\n%s", make_summary_table(results, fmt='markdown'))

    logger.info("\n=== INIT ADVANTAGE RATIOS ===")
    adv = init_advantage_table(results)
    for row in adv:
        ratios = {k: f"{v:.0f}x" for k, v in row.items() if k.endswith('_ratio')}
        logger.info("  %s theory_init=%.2e  %s", row['experiment'], row['theory_init'], ratios)

    logger.info("\n=== LaTeX TABLE ===")
    logger.info("\n%s", make_summary_table(results, fmt='latex'))

    try:
        logger.info("\n=== WILCOXON TESTS (two-sided, Holm-corrected) ===")
        tests = wilcoxon_test(results, alternative='two-sided')
        for t in tests:
            p_adj = t.get('p_adjusted', t['p_value'])
            sig = '***' if p_adj < 0.001 else '**' if p_adj < 0.01 else '*' if p_adj < 0.05 else 'ns'
            r_eff = t.get('effect_size_r', 0)
            t_ci = t.get('theory_ci_95', (0, 0))
            logger.info("  %s vs %s: p=%.4f p_adj=%.4f %s r=%.3f (wins=%d/%d) "
                        "theory_mean=%.3e [%.3e, %.3e]",
                        t['experiment'], t['baseline'], t['p_value'],
                        p_adj, sig, r_eff, t['theory_wins'], t['n'],
                        t.get('theory_mean', 0), t_ci[0], t_ci[1])
    except ImportError:
        logger.warning("scipy not available for Wilcoxon test")

    logger.info("\n=== GENERATING PLOTS ===")
    plot_convergence_curves(results, save_dir=out_dir)
    plot_function_zoo(results, save_dir=out_dir)
    plot_gradient_health(results,
        targets=['x_squared_m3', 'tanh_wide', 'exp', 'T5_chebyshev', 'normal_cdf'],
        save_dir=out_dir)


# ============================================================
# WARMSTART ANALYSIS (Experiments A, B, C)
# ============================================================
WS_METHOD_ORDER = ['theory_init', 'warm_start', 'shrink_perturb', 'dash',
                   'residual_network', 'he_cold', 'transfer', 'data_dep']


def warmstart_summary_table(results, fmt='markdown'):
    """Summary table for warmstart experiment A: scenario × method → final MSE."""
    # Filter to Exp A (model correction) results
    a_results = [r for r in results if r.get('experiment') == 'A_model_correction'
                 or r.get('scenario') is not None]
    if not a_results:
        return "(no warmstart A results)"

    by_scenario = group_by(a_results, 'scenario')
    methods = WS_METHOD_ORDER
    active = [m for m in methods
              if any(r.get('method') == m for r in a_results)]

    hdr = "| Scenario | " + " | ".join(m.replace('_', ' ').title() for m in active) + " |"
    sep = "|" + "|".join(["--------:"] * (len(active) + 1)) + "|"
    lines = [hdr, sep]

    for scenario in sorted(by_scenario.keys()):
        if scenario is None:
            continue
        sc_runs = by_scenario[scenario]
        by_method = group_by(sc_runs, 'method')
        parts = [f"| {scenario:25s}"]
        for m in active:
            if m in by_method:
                finals = [r['final_mse'] for r in by_method[m]]
                mean, std = np.mean(finals), np.std(finals)
                parts.append(f"{mean:.2e}\u00b1{std:.1e}")
            else:
                parts.append("-")
        lines.append(" | ".join(parts) + " |")

    return '\n'.join(lines)


def warmstart_ranking_table(results, fmt='markdown'):
    """Average rank per method across all warmstart scenarios."""
    a_results = [r for r in results if r.get('experiment') == 'A_model_correction'
                 or (r.get('scenario') is not None and r.get('scenario') != '?')]
    if not a_results:
        return "(no warmstart A results)"

    by_scenario = group_by(a_results, 'scenario')
    methods = WS_METHOD_ORDER
    active = [m for m in methods
              if any(r.get('method') == m for r in a_results)]

    all_ranks = {m: [] for m in active}
    for scenario, sc_runs in by_scenario.items():
        if scenario is None:
            continue
        by_method = group_by(sc_runs, 'method')
        # For each seed, rank the methods
        seeds = sorted(set(r['seed'] for r in sc_runs))
        for seed in seeds:
            seed_results = {}
            for m in active:
                if m in by_method:
                    m_seed = [r for r in by_method[m] if r['seed'] == seed]
                    if m_seed:
                        seed_results[m] = m_seed[0]['final_mse']
            if len(seed_results) < 2:
                continue
            sorted_methods = sorted(seed_results.keys(), key=lambda m: seed_results[m])
            for rank, m in enumerate(sorted_methods, 1):
                all_ranks[m].append(rank)

    lines = ["| Method | Avg Rank | Median Rank | #1 Count | N |",
             "|--------|----------|-------------|----------|---|"]
    for m in active:
        if all_ranks[m]:
            avg = np.mean(all_ranks[m])
            med = np.median(all_ranks[m])
            n1 = sum(1 for r in all_ranks[m] if r == 1)
            n = len(all_ranks[m])
            lines.append(f"| {m:20s} | {avg:8.2f} | {med:11.1f} | {n1:8d} | {n:3d} |")
    return '\n'.join(lines)


def plot_warmstart_convergence(results, save_dir=None):
    """Convergence curves for warmstart Exp A: one subplot per scenario."""
    if not HAS_MPL:
        return
    save_dir = Path(save_dir or FIGS_DIR)
    save_dir.mkdir(exist_ok=True)

    a_results = [r for r in results if r.get('experiment') == 'A_model_correction'
                 or (r.get('scenario') is not None and r.get('scenario') != '?')]
    if not a_results:
        return

    by_scenario = group_by(a_results, 'scenario')
    scenarios = sorted(k for k in by_scenario.keys() if k is not None)
    n = len(scenarios)
    if n == 0:
        return

    fig, axes = plt.subplots(1, n, figsize=(5*n, 4.5), squeeze=False)
    for idx, scenario in enumerate(scenarios):
        ax = axes[0][idx]
        by_method = group_by(by_scenario[scenario], 'method')
        for method in WS_METHOD_ORDER:
            if method not in by_method:
                continue
            runs = by_method[method]
            all_epochs = defaultdict(list)
            for r in runs:
                for log in _iter_epoch_logs(r):
                    all_epochs[log['epoch']].append(log['test_mse'])
            epochs = sorted(all_epochs.keys())
            if not epochs:
                continue
            means = [np.mean(all_epochs[e]) for e in epochs]
            lo = [np.percentile(all_epochs[e], 25) for e in epochs]
            hi = [np.percentile(all_epochs[e], 75) for e in epochs]
            color = METHOD_COLORS.get(method, 'gray')
            lw = 2.5 if method == 'theory_init' else 1.2
            ax.semilogy(epochs, means, color=color, lw=lw, label=method.replace('_', ' '))
            ax.fill_between(epochs, lo, hi, color=color, alpha=0.1)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Test MSE')
        ax.set_title(scenario.replace('_', ' ').title())
        ax.legend(fontsize=6, loc='upper right')
        ax.grid(True, alpha=0.3)

    fig.suptitle('Warmstart Experiment A: Model Correction', fontsize=13)
    fig.tight_layout()
    fig.savefig(save_dir / 'warmstart_A_convergence.pdf', dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info("Saved warmstart_A_convergence.pdf")


def plot_warmstart_magnitude(results, save_dir=None):
    """Experiment B: alpha (correction magnitude) vs final MSE per method."""
    if not HAS_MPL:
        return
    save_dir = Path(save_dir or FIGS_DIR)
    save_dir.mkdir(exist_ok=True)

    b_results = [r for r in results if r.get('experiment') == 'B_magnitude_sweep'
                 or r.get('alpha') is not None]
    if not b_results:
        return

    by_correction = group_by(b_results, 'correction')
    corrections = sorted(k for k in by_correction if k is not None)
    n = len(corrections)
    if n == 0:
        return

    fig, axes = plt.subplots(1, n, figsize=(5*n, 4.5), squeeze=False)
    for idx, corr in enumerate(corrections):
        ax = axes[0][idx]
        corr_runs = by_correction[corr]
        by_method = group_by(corr_runs, 'method')
        for method in WS_METHOD_ORDER:
            if method not in by_method:
                continue
            m_runs = by_method[method]
            by_alpha = group_by(m_runs, 'alpha')
            alphas = sorted(a for a in by_alpha if a is not None)
            means = [np.mean([r['final_mse'] for r in by_alpha[a]]) for a in alphas]
            color = METHOD_COLORS.get(method, 'gray')
            lw = 2.5 if method == 'theory_init' else 1.2
            ax.semilogy(alphas, means, 'o-', color=color, lw=lw,
                       label=method.replace('_', ' '))
        ax.set_xlabel(r'$\alpha$ (correction magnitude)')
        ax.set_ylabel('Final MSE')
        ax.set_title(corr)
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Warmstart Experiment B: Correction Magnitude Sweep', fontsize=13)
    fig.tight_layout()
    fig.savefig(save_dir / 'warmstart_B_magnitude.pdf', dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info("Saved warmstart_B_magnitude.pdf")


def plot_warmstart_equal_compute(results, save_dir=None):
    """Experiment C: equal compute comparison bar chart."""
    if not HAS_MPL:
        return
    save_dir = Path(save_dir or FIGS_DIR)
    save_dir.mkdir(exist_ok=True)

    c_results = [r for r in results if r.get('experiment') == 'C_equal_compute']
    if not c_results:
        return

    by_target = group_by(c_results, 'target')
    targets = sorted(by_target.keys())
    methods = WS_METHOD_ORDER
    active = [m for m in methods if any(r.get('method') == m for r in c_results)]
    n_m = len(active)

    fig, ax = plt.subplots(figsize=(max(8, len(targets)*2), 5))
    x = np.arange(len(targets))
    width = 0.8 / n_m

    for i, method in enumerate(active):
        vals = []
        errs = []
        for t in targets:
            t_runs = [r for r in by_target[t] if r['method'] == method]
            if t_runs:
                finals = [r['final_mse'] for r in t_runs]
                vals.append(np.mean(finals))
                errs.append(np.std(finals))
            else:
                vals.append(np.nan)
                errs.append(0)
        color = METHOD_COLORS.get(method, 'gray')
        ax.bar(x + i*width, vals, width, yerr=errs, label=method.replace('_', ' '),
               color=color, alpha=0.85, capsize=2)

    ax.set_yscale('log')
    ax.set_xticks(x + width * n_m / 2)
    ax.set_xticklabels([t.replace('_', ' ') for t in targets], rotation=30, ha='right')
    ax.set_ylabel('Final MSE')
    ax.set_title('Experiment C: Equal Compute Budget')
    ax.legend(fontsize=7)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_dir / 'warmstart_C_equal_compute.pdf', dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info("Saved warmstart_C_equal_compute.pdf")


def warmstart_report(results, out_dir=None):
    """Generate full warmstart analysis: tables + all 3 experiment plots."""
    out_dir = Path(out_dir or FIGS_DIR)
    out_dir.mkdir(exist_ok=True)

    logger.info("\n=== WARMSTART SUMMARY TABLE (Exp A) ===")
    logger.info("\n%s", warmstart_summary_table(results))
    logger.info("\n=== WARMSTART RANKING TABLE ===")
    logger.info("\n%s", warmstart_ranking_table(results))

    plot_warmstart_convergence(results, save_dir=out_dir)
    plot_warmstart_magnitude(results, save_dir=out_dir)
    plot_warmstart_equal_compute(results, save_dir=out_dir)


# ============================================================
# BENCHMARK ANALYSIS (Airfoil, Concrete, Friedman1)
# ============================================================
BM_METHOD_ORDER = ['theory', 'he', 'xavier', 'orthogonal', 'lsuv', 'data_dependent']


def benchmark_summary_table(results, fmt='markdown'):
    """Summary table: benchmark × method → final MSE (mean ± std)."""
    # Filter to benchmark-keyed results
    bm_results = [r for r in results if 'benchmark' in r]
    if not bm_results:
        return "(no benchmark results)"

    by_bm = group_by(bm_results, 'benchmark')
    active = [m for m in BM_METHOD_ORDER
              if any(r.get('method') == m for r in bm_results)]

    hdr = "| Benchmark | N | " + " | ".join(m.replace('_', ' ').title() for m in active) + " |"
    sep = "|" + "|".join(["--------:"] * (len(active) + 2)) + "|"
    lines = [hdr, sep]

    for bm in sorted(by_bm.keys()):
        bm_runs = by_bm[bm]
        n_train = bm_runs[0].get('n_train', '?')
        by_method = group_by(bm_runs, 'method')
        parts = [f"| {bm:15s}", f"{n_train}"]
        for m in active:
            if m in by_method:
                finals = [r['final_mse'] for r in by_method[m]]
                mean, std = np.mean(finals), np.std(finals)
                # Bold the best
                parts.append(f"{mean:.3e}\u00b1{std:.1e}")
            else:
                parts.append("-")
        lines.append(" | ".join(parts) + " |")

    # Find and highlight winners
    lines.append("")
    lines.append("**Winners per benchmark:**")
    for bm in sorted(by_bm.keys()):
        by_method = group_by(by_bm[bm], 'method')
        best_method, best_mean = None, float('inf')
        for m in active:
            if m in by_method:
                mean = np.mean([r['final_mse'] for r in by_method[m]])
                if mean < best_mean:
                    best_mean = mean
                    best_method = m
        lines.append(f"- {bm}: **{best_method}** ({best_mean:.3e})")

    return '\n'.join(lines)


def benchmark_ranking_table(results):
    """Per-seed ranking across benchmarks, averaged."""
    bm_results = [r for r in results if 'benchmark' in r]
    if not bm_results:
        return "(no benchmark results)"

    by_bm = group_by(bm_results, 'benchmark')
    active = [m for m in BM_METHOD_ORDER
              if any(r.get('method') == m for r in bm_results)]

    all_ranks = {m: [] for m in active}
    for bm, bm_runs in by_bm.items():
        by_method = group_by(bm_runs, 'method')
        seeds = sorted(set(r['seed'] for r in bm_runs))
        for seed in seeds:
            seed_results = {}
            for m in active:
                if m in by_method:
                    m_seed = [r for r in by_method[m] if r['seed'] == seed]
                    if m_seed:
                        seed_results[m] = m_seed[0]['final_mse']
            if len(seed_results) < 2:
                continue
            sorted_m = sorted(seed_results.keys(), key=lambda m: seed_results[m])
            for rank, m in enumerate(sorted_m, 1):
                all_ranks[m].append(rank)

    lines = ["| Method | Avg Rank | #1 Count | N |",
             "|--------|----------|----------|---|"]
    for m in active:
        if all_ranks[m]:
            avg = np.mean(all_ranks[m])
            n1 = sum(1 for r in all_ranks[m] if r == 1)
            n = len(all_ranks[m])
            lines.append(f"| {m:18s} | {avg:8.2f} | {n1:8d} | {n:3d} |")
    return '\n'.join(lines)


def plot_benchmark_comparison(results, save_dir=None):
    """Bar chart: final MSE per benchmark, grouped by method."""
    if not HAS_MPL:
        return
    save_dir = Path(save_dir or FIGS_DIR)
    save_dir.mkdir(exist_ok=True)

    bm_results = [r for r in results if 'benchmark' in r]
    if not bm_results:
        return

    by_bm = group_by(bm_results, 'benchmark')
    benchmarks = sorted(by_bm.keys())
    active = [m for m in BM_METHOD_ORDER
              if any(r.get('method') == m for r in bm_results)]
    n_m = len(active)

    fig, ax = plt.subplots(figsize=(max(8, len(benchmarks)*3), 5))
    x = np.arange(len(benchmarks))
    width = 0.8 / n_m

    for i, method in enumerate(active):
        vals, errs = [], []
        for bm in benchmarks:
            m_runs = [r for r in by_bm[bm] if r['method'] == method]
            if m_runs:
                finals = [r['final_mse'] for r in m_runs]
                vals.append(np.mean(finals))
                errs.append(np.std(finals))
            else:
                vals.append(np.nan)
                errs.append(0)
        color = METHOD_COLORS.get(method, 'gray')
        ax.bar(x + i*width, vals, width, yerr=errs, label=method,
               color=color, alpha=0.85, capsize=3)

    ax.set_yscale('log')
    ax.set_xticks(x + width * n_m / 2)
    ax.set_xticklabels([b.replace('_', ' ').title() for b in benchmarks])
    ax.set_ylabel('Final MSE (log scale)')
    ax.set_title('Real-World Benchmarks: Method Comparison (20 seeds)')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_dir / 'benchmark_comparison.pdf', dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info("Saved benchmark_comparison.pdf")


def plot_benchmark_convergence(results, save_dir=None):
    """Convergence curves for each benchmark dataset."""
    if not HAS_MPL:
        return
    save_dir = Path(save_dir or FIGS_DIR)
    save_dir.mkdir(exist_ok=True)

    bm_results = [r for r in results if 'benchmark' in r]
    if not bm_results:
        return

    by_bm = group_by(bm_results, 'benchmark')
    benchmarks = sorted(by_bm.keys())
    n = len(benchmarks)

    fig, axes = plt.subplots(1, n, figsize=(5*n, 4.5), squeeze=False)
    for idx, bm in enumerate(benchmarks):
        ax = axes[0][idx]
        by_method = group_by(by_bm[bm], 'method')
        for method in BM_METHOD_ORDER:
            if method not in by_method:
                continue
            runs = by_method[method]
            all_epochs = defaultdict(list)
            for r in runs:
                logs = r.get('logs', [])
                for log in logs:
                    e = log.get('epoch', log.get('e'))
                    mse = log.get('test_mse', log.get('mse'))
                    if e is not None and mse is not None:
                        all_epochs[e].append(mse)
            epochs = sorted(all_epochs.keys())
            if not epochs:
                continue
            means = [np.mean(all_epochs[e]) for e in epochs]
            lo = [np.percentile(all_epochs[e], 25) for e in epochs]
            hi = [np.percentile(all_epochs[e], 75) for e in epochs]
            color = METHOD_COLORS.get(method, 'gray')
            lw = 2.5 if method == 'theory' else 1.2
            ax.semilogy(epochs, means, color=color, lw=lw, label=method)
            ax.fill_between(epochs, lo, hi, color=color, alpha=0.1)

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Test MSE')
        ax.set_title(bm.replace('_', ' ').title())
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Real-World Benchmarks: Convergence', fontsize=13)
    fig.tight_layout()
    fig.savefig(save_dir / 'benchmark_convergence.pdf', dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info("Saved benchmark_convergence.pdf")


def benchmark_report(results, out_dir=None):
    """Generate full benchmark analysis: tables + plots."""
    out_dir = Path(out_dir or FIGS_DIR)
    out_dir.mkdir(exist_ok=True)

    logger.info("\n=== BENCHMARK SUMMARY TABLE ===")
    logger.info("\n%s", benchmark_summary_table(results))
    logger.info("\n=== BENCHMARK RANKING ===")
    logger.info("\n%s", benchmark_ranking_table(results))

    plot_benchmark_comparison(results, save_dir=out_dir)
    plot_benchmark_convergence(results, save_dir=out_dir)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    parser = argparse.ArgumentParser()
    parser.add_argument('files', nargs='+', help='Result JSON files')
    parser.add_argument('--format', choices=['markdown', 'latex'], default='markdown')
    parser.add_argument('--plot', choices=['convergence', 'zoo', 'overcapacity', 'lr',
                                           'gradients', 'warmstart', 'benchmark',
                                           'depth', 'all', 'report'],
                        default='report')
    parser.add_argument('--targets', nargs='+', default=None)
    parser.add_argument('--out-dir', type=str, default=None)
    args = parser.parse_args()

    results = load_results(args.files)
    logger.info("Loaded %d results from %d files", len(results), len(args.files))

    if args.plot == 'report':
        generate_report(results, args.out_dir)
    elif args.plot == 'convergence':
        plot_convergence_curves(results, args.targets, args.out_dir)
    elif args.plot == 'zoo':
        plot_function_zoo(results, args.out_dir)
    elif args.plot == 'overcapacity':
        plot_overcapacity(results, args.out_dir)
    elif args.plot == 'lr':
        plot_lr_sensitivity(results, args.out_dir)
    elif args.plot == 'gradients':
        plot_gradient_health(results, args.targets, args.out_dir)
    elif args.plot == 'warmstart':
        warmstart_report(results, args.out_dir)
    elif args.plot == 'benchmark':
        benchmark_report(results, args.out_dir)
    elif args.plot == 'depth':
        plot_depth_ablation(results, args.out_dir)
    elif args.plot == 'all':
        generate_report(results, args.out_dir)
