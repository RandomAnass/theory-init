#!/usr/bin/env python3
"""run_init_comparison.py — Compare theory-init against modern baselines.

Extended experiment comparing our theory-informed initialization against
three recent initialization methods (MetaInit, GradInit, ZerO Init) and
classical baselines on the UCI regression benchmark suite.

Addresses two gaps:
  1. How does theory-init compare to modern (2019–2021) init methods?
  2. Does the comparison hold on standard real-world regression tasks?

Datasets (from run_benchmarks.py):
  B1: Airfoil Self-Noise  (UCI #291, 1503 × 5)
  B2: Concrete Strength   (UCI #165, 1030 × 8)
  B3: Friedman #1         (synthetic, 2000 × 10)
  B4: Yacht Hydrodynamics (UCI #243, 308 × 6)
  B5: Energy Efficiency   (UCI #242, 768 × 8)
  B6: Kin8nm              (robot FK, 8192 × 8)

Methods:
  theory, he, xavier, orthogonal, lsuv, data_dependent,
  zero_init, metainit, gradinit

Protocol:
  - 20 random seeds per (dataset, method) pair
  - Split: 80/20 train/test (z-score normalisation on train)
  - Architecture: [d_in, 64, 64, 64, 1]
  - 3000 epochs, Adam lr=1e-3, early stopping (patience 200)
  - Wilcoxon signed-rank tests for statistical significance

Usage:
    python run_init_comparison.py                         # all datasets
    python run_init_comparison.py --benchmarks B1 B2      # subset
    python run_init_comparison.py --seeds 5 --quick       # fast mode
    python run_init_comparison.py --device cuda            # GPU
    python run_init_comparison.py --resume                 # resume from checkpoint
"""
import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

logger = logging.getLogger(__name__)

import _bootstrap  # noqa: F401  (puts ../src and this dir on sys.path)
from model import ReLUNet
import initializers
from configs import DEVICE
from run_benchmarks import (
    BENCHMARK_LOADERS,
    THEORY_INIT_FUNCS,
    normalise_data,
)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CHECKPOINT_FILE = RESULTS_DIR / "_checkpoint_init_comparison.json"

ALL_METHODS = [
    'theory', 'he', 'xavier', 'orthogonal', 'lsuv', 'data_dependent',
    'zero_init', 'metainit', 'gradinit',
]
# N3: frozen — theory init with first layer frozen (only novelty baseline applicable to UCI)
NOVELTY_METHODS = ['frozen']


# ============================================================
# TRAINING WITH EARLY STOPPING
# ============================================================

def train_with_early_stop(net, x_train, y_train, x_test, y_test,
                          epochs, lr, patience, device, seed,
                          log_every=50):
    """Train with validation-based early stopping.

    Uses 80/20 split of training data for validation.
    Returns result dict with training logs and convergence info.
    """
    # Split train into train/val (80/20 of train)
    n = x_train.shape[0]
    gen_split = torch.Generator().manual_seed(seed + 9999)
    perm = torch.randperm(n, generator=gen_split)
    n_val = max(1, int(0.2 * n))
    val_idx, trn_idx = perm[:n_val], perm[n_val:]

    x_trn = x_train[trn_idx].to(device)
    y_trn = y_train[trn_idx].to(device)
    x_val = x_train[val_idx].to(device)
    y_val = y_train[val_idx].to(device)
    x_tst = x_test.to(device)
    y_tst = y_test.to(device)

    # Initial MSE
    net.eval()
    with torch.no_grad():
        init_mse = float(F.mse_loss(net(x_tst), y_tst))

    # Filter out frozen params (e.g. for frozen method, first layer is not trained)
    trainable_params = filter(lambda p: p.requires_grad, net.parameters())
    optimizer = torch.optim.Adam(trainable_params, lr=lr)
    bs = min(256, x_trn.shape[0])

    gen_batch = torch.Generator(device='cpu')
    gen_batch.manual_seed(seed + 1000)

    best_val = float('inf')
    best_epoch = 0
    best_state = None

    logs = []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        net.train()
        perm_e = torch.randperm(x_trn.shape[0], generator=gen_batch)
        if 'cuda' in str(device):
            perm_e = perm_e.to(device)

        for start in range(0, x_trn.shape[0], bs):
            idx = perm_e[start:start + bs]
            pred = net(x_trn[idx])
            loss = F.mse_loss(pred, y_trn[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Eval for early stopping (check every log_every epochs)
        if epoch % log_every == 0 or epoch == epochs:
            net.eval()
            with torch.no_grad():
                val_mse = float(F.mse_loss(net(x_val), y_val))
                test_mse = float(F.mse_loss(net(x_tst), y_tst))
                train_mse = float(F.mse_loss(net(x_trn), y_trn))

            logs.append({
                'epoch': epoch,
                'train_mse': train_mse,
                'val_mse': val_mse,
                'test_mse': test_mse,
                'wall_time_s': time.time() - t0,
            })

            if val_mse < best_val:
                best_val = val_mse
                best_epoch = epoch
                best_state = {k: v.cpu().clone()
                              for k, v in net.state_dict().items()}

            # Early stop: no improvement for `patience` epochs
            if epoch - best_epoch >= patience:
                break

    # Restore best
    if best_state is not None:
        net.load_state_dict(best_state)
        net.to(device)

    net.eval()
    with torch.no_grad():
        final_mse = float(F.mse_loss(net(x_tst), y_tst))
        final_train = float(F.mse_loss(
            net(x_train.to(device)), y_train.to(device)))

    return {
        'init_mse': init_mse,
        'final_mse': final_mse,
        'final_train_mse': final_train,
        'best_val_mse': best_val,
        'best_val_epoch': best_epoch,
        'stopped_early': epoch < epochs,
        'actual_epochs': epoch,
        'total_time_s': time.time() - t0,
        'logs': logs,
    }


# ============================================================
# METHOD DISPATCH
# ============================================================

def build_model(method, arch, seed, bench_name, x_train, y_train, device):
    """Build and initialise a ReLUNet using the specified method.

    Returns (model, init_info_dict).
    """
    info = {}

    if method == 'theory':
        init_fn = THEORY_INIT_FUNCS[bench_name]
        weights = init_fn(arch, seed=seed)
        net = ReLUNet(arch, weights).to(device)

    elif method == 'frozen':
        # N3: Same as theory init, but freeze first layer weights + bias
        init_fn = THEORY_INIT_FUNCS[bench_name]
        weights = init_fn(arch, seed=seed)
        net = ReLUNet(arch, weights).to(device)
        params = list(net.parameters())
        params[0].requires_grad_(False)  # W1
        params[1].requires_grad_(False)  # b1

    elif method in ('he', 'xavier', 'orthogonal', 'lecun'):
        weights = initializers._random_init(arch, seed, mode=method)
        net = ReLUNet(arch, weights).to(device)

    elif method == 'lsuv':
        weights = initializers._random_init(arch, seed, mode='orthogonal')
        net = ReLUNet(arch, weights).to(device)
        x_batch = x_train[:512].to(device)
        initializers.lsuv_init(net, x_batch)

    elif method == 'data_dependent':
        net = ReLUNet(arch).to(device)
        x_t = x_train.to(device)
        y_t = y_train.to(device)
        initializers.data_dependent_init(net, x_t, y_t)

    elif method == 'zero_init':
        weights = initializers._zero_init(arch, seed)
        net = ReLUNet(arch, weights).to(device)

    elif method == 'metainit':
        # Start with He init, then apply MetaInit scaling
        weights = initializers._random_init(arch, seed, mode='he')
        net = ReLUNet(arch, weights).to(device)
        x_batch = x_train[:256].to(device)
        meta_info = initializers.metainit(net, x_batch,
                                          n_steps=30, lr_meta=0.01)
        info.update(meta_info)

    elif method == 'gradinit':
        # Start with He init, then apply GradInit scaling
        weights = initializers._random_init(arch, seed, mode='he')
        net = ReLUNet(arch, weights).to(device)
        x_batch = x_train.to(device)
        y_batch = y_train.to(device)
        grad_info = initializers.gradinit(net, x_batch, y_batch,
                                          n_steps=30, lr_outer=0.1,
                                          lr_inner=1e-3, batch_size=256)
        info.update(grad_info)

    else:
        raise ValueError(f"Unknown method: {method}")

    return net, info


# ============================================================
# SINGLE RUN
# ============================================================

def run_single(bench_name, data_dict, method, arch, seed,
               epochs, lr, patience, log_every, device):
    """Run one (dataset, method, seed) trial."""
    norm = normalise_data(data_dict['X'], data_dict['y'], seed=seed)

    x_train = torch.tensor(norm['x_train'], dtype=torch.float64)
    y_train = torch.tensor(norm['y_train'], dtype=torch.float64)
    x_test = torch.tensor(norm['x_test'], dtype=torch.float64)
    y_test = torch.tensor(norm['y_test'], dtype=torch.float64)

    net, init_info = build_model(
        method, arch, seed, bench_name, x_train, y_train, device)

    result = train_with_early_stop(
        net, x_train, y_train, x_test, y_test,
        epochs, lr, patience, device, seed, log_every)

    result.update({
        'benchmark': bench_name,
        'method': method,
        'arch': arch,
        'seed': seed,
        'n_params': sum(p.numel() for p in net.parameters()),
        'n_train': x_train.shape[0],
        'n_test': x_test.shape[0],
    })
    if init_info:
        result['init_info'] = {k: v for k, v in init_info.items()
                               if k != 'logs'}
    # Drop per-epoch logs from result JSON (keep only summary stats)
    result.pop('logs', None)

    return result


# ============================================================
# SUMMARY STATISTICS
# ============================================================

def compute_summary(results):
    """Aggregate per-(benchmark, method) mean±se over seeds.

    Returns list of summary dicts sorted by benchmark then mean final MSE.
    """
    from collections import defaultdict
    groups = defaultdict(list)
    for r in results:
        key = (r['benchmark'], r['method'])
        groups[key].append(r)

    summaries = []
    for (bench, method), runs in sorted(groups.items()):
        mse_vals = [r['final_mse'] for r in runs]
        n = len(mse_vals)
        mean = np.mean(mse_vals)
        se = np.std(mse_vals, ddof=1) / np.sqrt(n) if n > 1 else 0.0

        epochs_vals = [r.get('actual_epochs', r.get('best_val_epoch', 0))
                       for r in runs]
        es_frac = np.mean([r.get('stopped_early', False) for r in runs])

        summaries.append({
            'benchmark': bench,
            'method': method,
            'n_seeds': n,
            'mean_mse': float(mean),
            'se_mse': float(se),
            'mean_epochs': float(np.mean(epochs_vals)),
            'early_stop_fraction': float(es_frac),
            'best_mse': float(np.min(mse_vals)),
            'worst_mse': float(np.max(mse_vals)),
        })

    summaries.sort(key=lambda s: (s['benchmark'], s['mean_mse']))
    return summaries


def print_summary_table(summaries):
    """Pretty-print summary as a table."""
    current_bench = None
    for s in summaries:
        if s['benchmark'] != current_bench:
            current_bench = s['benchmark']
            logger.info("")
            logger.info("=" * 72)
            logger.info("  %s", current_bench.upper())
            logger.info("=" * 72)
            logger.info("  %-16s %12s %12s %8s %6s",
                        "Method", "MSE (mean)", "MSE (SE)", "Epochs", "ES%")
            logger.info("  " + "-" * 58)

        es_pct = s['early_stop_fraction'] * 100
        logger.info("  %-16s %12.6f %12.6f %8.0f %5.0f%%",
                    s['method'], s['mean_mse'], s['se_mse'],
                    s['mean_epochs'], es_pct)


def wilcoxon_tests(results):
    """Wilcoxon signed-rank tests: theory vs every other method per dataset.

    Returns list of test result dicts.
    """
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        logger.warning("scipy not available; skipping Wilcoxon tests")
        return []

    from collections import defaultdict
    by_bench = defaultdict(lambda: defaultdict(dict))
    for r in results:
        by_bench[r['benchmark']][r['method']][r['seed']] = r['final_mse']

    tests = []
    for bench in sorted(by_bench):
        theory_vals = by_bench[bench].get('theory', {})
        if not theory_vals:
            continue
        seeds = sorted(theory_vals.keys())
        for method in sorted(by_bench[bench]):
            if method == 'theory':
                continue
            other_vals = by_bench[bench][method]
            common = [s for s in seeds if s in other_vals]
            if len(common) < 5:
                continue
            x = [theory_vals[s] for s in common]
            y = [other_vals[s] for s in common]
            try:
                stat, p = wilcoxon(x, y)
            except Exception:
                stat, p = float('nan'), float('nan')
            wins = sum(1 for a, b in zip(x, y) if a < b)
            tests.append({
                'benchmark': bench,
                'comparison': f'theory vs {method}',
                'n_pairs': len(common),
                'p_value': float(p),
                'statistic': float(stat),
                'theory_wins': wins,
                'significant_005': p < 0.05,
            })

    # Holm-Bonferroni correction across all comparisons
    if tests:
        raw_ps = [t['p_value'] for t in tests]
        m_tests = len(raw_ps)
        order = np.argsort(raw_ps)
        adj_ps = np.zeros(m_tests)
        cummax = 0.0
        for i, idx in enumerate(order):
            adj = raw_ps[idx] * (m_tests - i)
            cummax = max(cummax, adj)
            adj_ps[idx] = min(cummax, 1.0)
        for t, ap in zip(tests, adj_ps):
            t['p_adjusted'] = float(ap)
            t['significant_005_adj'] = ap < 0.05

    return tests


# ============================================================
# CHECKPOINTING
# ============================================================

def save_checkpoint(completed, results):
    """Save checkpoint of completed (bench, method, seed) tuples."""
    data = {
        'completed': [list(c) for c in completed],
        'results': results,
        'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(CHECKPOINT_FILE, 'w') as f:
        json.dump(data, f, indent=1, default=str)


def load_checkpoint():
    """Load checkpoint if it exists. Returns (completed_set, results_list)."""
    if not CHECKPOINT_FILE.exists():
        return set(), []
    with open(CHECKPOINT_FILE) as f:
        data = json.load(f)
    completed = {tuple(c) for c in data['completed']}
    logger.info("Resuming from checkpoint: %d runs completed", len(completed))
    return completed, data['results']


# ============================================================
# MAIN
# ============================================================

def main():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)-8s %(name)s: %(message)s',
        datefmt='%H:%M:%S',
    )

    parser = argparse.ArgumentParser(
        description="Init Method Comparison (theory vs modern baselines)")
    parser.add_argument('--benchmarks', nargs='+',
                        default=['B1', 'B2', 'B3', 'B4', 'B5', 'B6'],
                        choices=['B1', 'B2', 'B3', 'B4', 'B5', 'B6'])
    parser.add_argument('--methods', nargs='+', default=ALL_METHODS)
    parser.add_argument('--seeds', type=int, default=20)
    parser.add_argument('--epochs', type=int, default=3000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--patience', type=int, default=200,
                        help='Early stopping patience (epochs)')
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--device', type=str, default=DEVICE)
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode: 3 seeds, 500 epochs')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from checkpoint')
    parser.add_argument('--out', type=str, default=None)
    args = parser.parse_args()

    if args.quick:
        args.seeds = 3
        args.epochs = 500
        args.patience = 100

    torch.manual_seed(0)
    np.random.seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    timestamp = time.strftime("%Y%m%d_%H%M%S")

    # Resume or start fresh
    if args.resume:
        completed, all_results = load_checkpoint()
    else:
        completed, all_results = set(), []

    # Build run schedule
    schedule = []
    for bench_key in args.benchmarks:
        bench_name, loader = BENCHMARK_LOADERS[bench_key]
        for seed in range(args.seeds):
            for method in args.methods:
                key = (bench_name, method, seed)
                if key not in completed:
                    schedule.append((bench_key, bench_name, loader, method, seed))

    total = len(schedule)
    if total == 0:
        logger.info("All runs already completed. Generating summary.")
    else:
        logger.info("Scheduled %d runs (%d already done)", total, len(completed))

    done = 0
    t0 = time.time()

    for bench_key, bench_name, loader, method, seed in schedule:
        done += 1
        tag = f"[{done}/{total}] {bench_name}/{method}/s{seed}"

        data_dict = (loader(n_samples=2000)
                     if bench_name == 'friedman1' else loader())
        d_in = data_dict['X'].shape[1]
        arch = [d_in, 64, 64, 64, 1]

        try:
            r = run_single(bench_name, data_dict, method, arch, seed,
                           args.epochs, args.lr, args.patience,
                           args.log_every, args.device)
            all_results.append(r)
            key = (bench_name, method, seed)
            completed.add(key)

            es_tag = " [ES]" if r.get('stopped_early') else ""
            elapsed = time.time() - t0
            eta = elapsed / done * (total - done)
            logger.info("%s: init=%.2e final=%.2e ep=%d%s [%.0fs, ~%.0fs left]",
                        tag, r['init_mse'], r['final_mse'],
                        r.get('actual_epochs', 0), es_tag, elapsed, eta)

        except Exception as e:
            logger.error("%s: FAILED — %s", tag, e)
            import traceback
            traceback.print_exc()

        # Checkpoint every 20 runs
        if done % 20 == 0:
            save_checkpoint(completed, all_results)

    # Final checkpoint
    save_checkpoint(completed, all_results)

    # Summary
    summaries = compute_summary(all_results)
    print_summary_table(summaries)

    # Wilcoxon tests
    tests = wilcoxon_tests(all_results)
    if tests:
        logger.info("")
        logger.info("WILCOXON SIGNED-RANK TESTS (theory vs others, Holm-Bonferroni corrected):")
        logger.info("  %-12s %-22s %8s %8s %6s %5s",
                    "Dataset", "Comparison", "p-raw", "p-adj", "Wins", "Sig?")
        logger.info("  " + "-" * 72)
        for t in tests:
            p_adj = t.get('p_adjusted', t['p_value'])
            sig = "***" if p_adj < 0.001 else (
                "**" if p_adj < 0.01 else (
                    "*" if p_adj < 0.05 else ""))
            logger.info("  %-12s %-22s %8.4f %8.4f %3d/%d  %s",
                        t['benchmark'], t['comparison'],
                        t['p_value'], p_adj, t['theory_wins'],
                        t['n_pairs'], sig)

    # Save results
    fname = args.out or f"init_comparison_{timestamp}.json"
    out_path = RESULTS_DIR / fname
    output = {
        'results': all_results,
        'summaries': summaries,
        'wilcoxon_tests': tests,
        'config': {
            'benchmarks': args.benchmarks,
            'methods': args.methods,
            'seeds': args.seeds,
            'epochs': args.epochs,
            'patience': args.patience,
            'lr': args.lr,
            'arch_pattern': '[d_in, 64, 64, 64, 1]',
        }
    }
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=1, default=str)
    logger.info("Saved %d results → %s", len(all_results), out_path)

    # Clean up checkpoint on successful full completion
    if len(completed) == (len(args.benchmarks) * len(args.methods) * args.seeds):
        if CHECKPOINT_FILE.exists():
            CHECKPOINT_FILE.unlink()
            logger.info("Removed checkpoint (all runs complete)")

    logger.info("Done! %d total runs.", len(all_results))


if __name__ == '__main__':
    main()
