#!/usr/bin/env python3
"""Ablations for the LMC pre-alignment study.

Ablation A — N-scan: vary the number of theory rows N in {0,1,2,4,8,16,32,64}
   on LogP. Tests whether the LMC signature already appears at small N (rather
   than requiring every theory row to be fixed across seeds).

Ablation B-2 — tiny-He: He-init * beta in {0.1, 0.2, 0.5, 1.0} on Yacht.
   Tests whether the small pairwise distance under theory-init is explained
   by magnitude alone (the paired σ-scan lives in lmc_sigma_sweep.py).

Ablation C — frozen vs unfrozen first layer for theory-init.
   Tests whether SGD itself preserves the canonical placement, beyond the
   first-layer construction being identical across seeds.

Ablation D — midpoint function distance: per pair, compute
   ||f((θA+θB)/2) - 0.5*(f(θA)+f(θB))||² on test inputs. Functional
   vs weight-space pre-alignment.

Within-scheme regression: d ~ train_mse + 1{theory}. Tests whether the
   distance-shrinkage effect has independent content beyond a train-MSE
   confound.

Reuses lmc_experiment infrastructure; results saved to results/lmc/.
"""

import argparse
import json
import logging
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr

SCRIPT_DIR = Path(__file__).resolve().parent

import _bootstrap  # noqa: F401  (puts ../src and this dir on sys.path)
from model import ReLUNet
import initializers

from lmc_experiment import (
    DATA_SEED, ARCH_HIDDEN, DEFAULT_SEEDS,
    OUT_DIR, CKPT_DIR,
    load_dataset, get_data_split,
    state_dict_to_weights, weights_to_state_dict,
    apply_perms, weight_matching,
    perm_distance, barrier_curve,
    train_one,
)

logger = logging.getLogger(__name__)

ABL_DIR = OUT_DIR / 'ablations'
ABL_CKPT = ABL_DIR / 'checkpoints'
ABL_DIR.mkdir(parents=True, exist_ok=True)
ABL_CKPT.mkdir(parents=True, exist_ok=True)


# ============================================================
# Ablation A — N-scan (number of theory rows)
# ============================================================

def make_logp_theory_init_with_N(arch, crippen_contributions, N, seed):
    """LogP theory init that keeps only the first N physics rows + random pad.

    LogP has d_in=64. We construct the standard theory-b first-layer
    (each row = canonical basis e_i scaled by Crippen contribution).
    For N < 64: keep first N rows as theory, replace remaining (w-N) rows
    with small He-random.
    """
    rng = np.random.RandomState(seed + 7777)
    d_in = arch[0]
    w = arch[1]
    assert N <= w, f"N={N} cannot exceed width {w}"
    assert N <= d_in, f"N={N} cannot exceed d_in={d_in}"

    # Theory rows: theory-b convention, row i = c_i * e_i (canonical basis)
    W1 = np.zeros((w, d_in), dtype=np.float64)
    b1 = np.zeros(w, dtype=np.float64)
    for i in range(N):
        W1[i, i] = float(crippen_contributions[i])
    # Padding rows: small He-random
    he_std = np.sqrt(2.0 / d_in) * 0.01
    if N < w:
        W1[N:] = rng.randn(w - N, d_in) * he_std

    # Middle layers: identity + N(0, sigma=0.01)
    weights = [(W1, b1)]
    for _ in range(len(ARCH_HIDDEN) - 1):
        I = np.eye(w, dtype=np.float64)
        D = rng.randn(w, w) * 0.01
        weights.append((I + D, np.zeros(w, dtype=np.float64)))
    # Output: small random
    out_w = arch[-1]
    W_out = rng.randn(out_w, w) * np.sqrt(2.0 / w) * 0.1
    weights.append((W_out, np.zeros(out_w, dtype=np.float64)))
    return weights


def cmd_N_scan(N_values, seeds, device, force=False):
    """Train and analyze theory-init at each N on LogP."""
    dataset = 'e2_logp'
    data, x_train_t, y_train_t, x_test_t, y_test_t = get_data_split(dataset, device)
    contribs = data['crippen_contributions']
    arch = [x_train_t.shape[1]] + ARCH_HIDDEN + [1]
    n_total = len(N_values) * len(seeds)
    n_done = 0

    for N in N_values:
        for seed in seeds:
            n_done += 1
            ckpt_path = ABL_CKPT / f"Nscan_logp_N{N}_s{seed}.pt"
            if ckpt_path.exists() and not force:
                logger.info("  [%d/%d] N=%d s=%d EXISTS", n_done, n_total, N, seed)
                continue
            # Build initial weights
            weights = make_logp_theory_init_with_N(arch, contribs, N, seed)
            net = ReLUNet(arch, weights).to(device)
            init_sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
            # Use existing train_one but feed in a custom init
            # Easiest: reuse train_one; it builds the net itself, so we override
            # by writing the result of build_net. Cleanest: copy train_one logic
            # inline since we've already built `net`.
            n = x_train_t.shape[0]
            gen_split = torch.Generator().manual_seed(DATA_SEED + 9999)
            perm = torch.randperm(n, generator=gen_split)
            n_val = max(1, int(0.2 * n))
            val_idx, trn_idx = perm[:n_val], perm[n_val:]
            x_trn, y_trn = x_train_t[trn_idx].to(device), y_train_t[trn_idx].to(device)
            x_val, y_val = x_train_t[val_idx].to(device), y_train_t[val_idx].to(device)
            x_tst, y_tst = x_test_t.to(device), y_test_t.to(device)

            net.eval()
            with torch.no_grad():
                init_mse = float(F.mse_loss(net(x_tst), y_tst))

            optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
            bs = min(256, x_trn.shape[0])
            gen_batch = torch.Generator().manual_seed(seed + 1000)
            best_val = float('inf'); best_epoch = 0; best_state = None
            t0 = time.time()
            for epoch in range(1, 3001):
                net.train()
                perm_e = torch.randperm(x_trn.shape[0], generator=gen_batch).to(device)
                for start in range(0, x_trn.shape[0], bs):
                    idx = perm_e[start:start + bs]
                    loss = F.mse_loss(net(x_trn[idx]), y_trn[idx])
                    optimizer.zero_grad(); loss.backward(); optimizer.step()
                if epoch % 10 == 0:
                    net.eval()
                    with torch.no_grad():
                        val_mse = float(F.mse_loss(net(x_val), y_val))
                    if val_mse < best_val:
                        best_val = val_mse; best_epoch = epoch
                        best_state = {k: v.detach().cpu().clone()
                                      for k, v in net.state_dict().items()}
                    if epoch - best_epoch >= 200:
                        break
            if best_state is not None:
                net.load_state_dict(best_state); net.to(device)
            net.eval()
            with torch.no_grad():
                final_mse = float(F.mse_loss(net(x_tst), y_tst))
            torch.save({
                'state_dict': {k: v.cpu() for k, v in net.state_dict().items()},
                'init_state_dict': init_sd,
                'arch': arch,
                'metadata': {
                    'ablation': 'N_scan', 'dataset': dataset, 'N': N,
                    'seed': seed, 'init_mse': init_mse,
                    'best_val_mse': best_val, 'final_mse': final_mse,
                    'epochs': epoch, 'wall_s': time.time() - t0,
                },
            }, ckpt_path)
            logger.info("  [%d/%d] N=%2d s=%d  init_mse=%.3f  best_val=%.3f  final=%.3f  ep=%d  %.1fs",
                        n_done, n_total, N, seed, init_mse, best_val, final_mse,
                        epoch, time.time() - t0)


def analyze_N_scan(N_values, seeds, device):
    """LMC analysis on the N-scan ablation."""
    dataset = 'e2_logp'
    data, x_train_t, y_train_t, x_test_t, y_test_t = get_data_split(dataset, device)
    arch = [x_train_t.shape[1]] + ARCH_HIDDEN + [1]
    net_eval = ReLUNet(arch).to(device)
    records = []
    for N in N_values:
        loaded = {}
        for seed in seeds:
            ckpt_path = ABL_CKPT / f"Nscan_logp_N{N}_s{seed}.pt"
            if not ckpt_path.exists():
                continue
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            wt = state_dict_to_weights(ckpt['state_dict'])
            wi = state_dict_to_weights(ckpt['init_state_dict'])
            loaded[seed] = {'trained': wt, 'init': wi,
                            'final_mse': ckpt['metadata']['final_mse']}
        if not loaded:
            continue
        for s_A, s_B in combinations(seeds, 2):
            if s_A not in loaded or s_B not in loaded:
                continue
            wA, wB = loaded[s_A]['trained'], loaded[s_B]['trained']
            wAi, wBi = loaded[s_A]['init'], loaded[s_B]['init']
            d_init, _ = perm_distance(wAi, wBi)
            d_naive, _ = perm_distance(wA, wB)
            barrier_naive, _, _ = barrier_curve(net_eval, wA, wB,
                                                x_test_t, y_test_t,
                                                n_alphas=21, device=device)
            rng = np.random.RandomState(42 + N * 17 + s_A * 7 + s_B)
            perms = weight_matching(wA, wB, n_iter=20, n_restarts=5, rng=rng)
            wB_aligned = apply_perms(wB, perms)
            d_aligned, _ = perm_distance(wA, wB_aligned)
            barrier_aligned, _, _ = barrier_curve(net_eval, wA, wB_aligned,
                                                  x_test_t, y_test_t,
                                                  n_alphas=21, device=device)
            id_match = all(np.array_equal(p, np.arange(len(p))) for p in perms)
            train_mse_avg = (loaded[s_A]['final_mse'] + loaded[s_B]['final_mse']) / 2
            records.append({
                'ablation': 'N_scan', 'dataset': dataset, 'N': N,
                's_A': s_A, 's_B': s_B,
                'd_init': float(d_init), 'd_naive': float(d_naive),
                'd_aligned': float(d_aligned),
                'barrier_naive': float(barrier_naive),
                'barrier_aligned': float(barrier_aligned),
                'identity_optimal': bool(id_match),
                'train_mse_avg': float(train_mse_avg),
            })
            logger.info("  N=%2d s%d-s%d  d_init=%.2f→%.2f  bar=%.3f→%.3f  id=%s",
                        N, s_A, s_B, d_init, d_naive, barrier_naive,
                        barrier_aligned, id_match)
    return records


# ============================================================
# Ablation B-2 — tiny-He
# ============================================================

def cmd_tiny_he(beta_values, seeds, device, force=False):
    dataset = 'yacht'
    data, x_train_t, y_train_t, x_test_t, y_test_t = get_data_split(dataset, device)
    arch = [x_train_t.shape[1]] + ARCH_HIDDEN + [1]
    n_total = len(beta_values) * len(seeds)
    n_done = 0

    for beta in beta_values:
        for seed in seeds:
            n_done += 1
            ckpt_path = ABL_CKPT / f"tinyHe_yacht_beta{beta}_s{seed}.pt"
            if ckpt_path.exists() and not force:
                logger.info("  [%d/%d] beta=%g s=%d EXISTS", n_done, n_total, beta, seed)
                continue
            weights = initializers._random_init(arch, seed, mode='he')
            scaled = [(W * beta, b) for W, b in weights]
            net = ReLUNet(arch, scaled).to(device)
            init_sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
            # Train inline (same as N-scan)
            n = x_train_t.shape[0]
            gen_split = torch.Generator().manual_seed(DATA_SEED + 9999)
            perm = torch.randperm(n, generator=gen_split)
            n_val = max(1, int(0.2 * n))
            val_idx, trn_idx = perm[:n_val], perm[n_val:]
            x_trn = x_train_t[trn_idx].to(device); y_trn = y_train_t[trn_idx].to(device)
            x_val = x_train_t[val_idx].to(device); y_val = y_train_t[val_idx].to(device)
            x_tst = x_test_t.to(device); y_tst = y_test_t.to(device)
            net.eval()
            with torch.no_grad():
                init_mse = float(F.mse_loss(net(x_tst), y_tst))
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            bs = min(256, x_trn.shape[0])
            gen_batch = torch.Generator().manual_seed(seed + 1000)
            best_val = float('inf'); best_epoch = 0; best_state = None
            t0 = time.time()
            for epoch in range(1, 3001):
                net.train()
                perm_e = torch.randperm(x_trn.shape[0], generator=gen_batch).to(device)
                for start in range(0, x_trn.shape[0], bs):
                    idx = perm_e[start:start + bs]
                    loss = F.mse_loss(net(x_trn[idx]), y_trn[idx])
                    opt.zero_grad(); loss.backward(); opt.step()
                if epoch % 10 == 0:
                    net.eval()
                    with torch.no_grad():
                        v = float(F.mse_loss(net(x_val), y_val))
                    if v < best_val:
                        best_val = v; best_epoch = epoch
                        best_state = {k: vv.detach().cpu().clone()
                                      for k, vv in net.state_dict().items()}
                    if epoch - best_epoch >= 200:
                        break
            if best_state is not None:
                net.load_state_dict(best_state); net.to(device)
            net.eval()
            with torch.no_grad():
                final_mse = float(F.mse_loss(net(x_tst), y_tst))
            torch.save({
                'state_dict': {k: v.cpu() for k, v in net.state_dict().items()},
                'init_state_dict': init_sd,
                'arch': arch,
                'metadata': {
                    'ablation': 'tiny_he', 'dataset': dataset, 'beta': beta,
                    'seed': seed, 'init_mse': init_mse, 'best_val_mse': best_val,
                    'final_mse': final_mse, 'epochs': epoch, 'wall_s': time.time() - t0,
                },
            }, ckpt_path)
            logger.info("  [%d/%d] beta=%g s=%d  init_mse=%.3f  best_val=%.3f  final=%.3f",
                        n_done, n_total, beta, seed, init_mse, best_val, final_mse)


def analyze_tiny_he(beta_values, seeds, device):
    dataset = 'yacht'
    data, x_train_t, y_train_t, x_test_t, y_test_t = get_data_split(dataset, device)
    arch = [x_train_t.shape[1]] + ARCH_HIDDEN + [1]
    net_eval = ReLUNet(arch).to(device)
    records = []
    for beta in beta_values:
        loaded = {}
        for seed in seeds:
            p = ABL_CKPT / f"tinyHe_yacht_beta{beta}_s{seed}.pt"
            if not p.exists():
                continue
            c = torch.load(p, map_location='cpu', weights_only=False)
            loaded[seed] = {
                'trained': state_dict_to_weights(c['state_dict']),
                'init': state_dict_to_weights(c['init_state_dict']),
                'final_mse': c['metadata']['final_mse'],
            }
        for s_A, s_B in combinations(seeds, 2):
            if s_A not in loaded or s_B not in loaded:
                continue
            wA, wB = loaded[s_A]['trained'], loaded[s_B]['trained']
            d_init, _ = perm_distance(loaded[s_A]['init'], loaded[s_B]['init'])
            d_naive, _ = perm_distance(wA, wB)
            barrier_naive, _, _ = barrier_curve(net_eval, wA, wB, x_test_t, y_test_t,
                                                n_alphas=21, device=device)
            rng = np.random.RandomState(int(100 * beta) + s_A * 7 + s_B)
            perms = weight_matching(wA, wB, n_iter=20, n_restarts=5, rng=rng)
            wB_aligned = apply_perms(wB, perms)
            d_aligned, _ = perm_distance(wA, wB_aligned)
            barrier_aligned, _, _ = barrier_curve(net_eval, wA, wB_aligned,
                                                  x_test_t, y_test_t, n_alphas=21,
                                                  device=device)
            records.append({
                'ablation': 'tiny_he', 'dataset': dataset, 'beta': beta,
                's_A': s_A, 's_B': s_B,
                'd_init': float(d_init), 'd_naive': float(d_naive),
                'd_aligned': float(d_aligned),
                'barrier_naive': float(barrier_naive),
                'barrier_aligned': float(barrier_aligned),
                'train_mse_avg': float((loaded[s_A]['final_mse'] +
                                        loaded[s_B]['final_mse']) / 2),
            })
            logger.info("  beta=%g s%d-s%d  d_init=%.2f→%.2f  bar=%.3f→%.3f",
                        beta, s_A, s_B, d_init, d_naive, barrier_naive,
                        barrier_aligned)
    return records


# ============================================================
# Ablation D — Midpoint function distance (post-hoc)
# ============================================================

def midpoint_fn_distance(net, weights_A, weights_B, x_eval, y_eval, device):
    """Compute ||f_mid - 0.5*(f_A + f_B)||² where f_X = network output at θ_X."""
    ref_sd = net.state_dict()
    sd_A = weights_to_state_dict(weights_A, ref_sd)
    sd_B = weights_to_state_dict(weights_B, ref_sd)
    midpoint = [(0.5 * (WA + WB), 0.5 * (bA + bB))
                for (WA, bA), (WB, bB) in zip(weights_A, weights_B)]
    sd_M = weights_to_state_dict(midpoint, ref_sd)

    def fwd(sd):
        net.load_state_dict(sd); net.eval()
        with torch.no_grad():
            return net(x_eval.to(device)).cpu().numpy()
    f_A = fwd(sd_A); f_B = fwd(sd_B); f_M = fwd(sd_M)
    avg_endpoints = 0.5 * (f_A + f_B)
    fn_dist = float(np.mean((f_M - avg_endpoints) ** 2))
    return fn_dist, float(np.mean(f_A ** 2)), float(np.mean(f_B ** 2))


def cmd_midpoint_fn(device):
    """Compute midpoint function distance for all pairs in main LMC ckpts."""
    methods = ['he', 'theory', 'orthogonal']
    datasets = ['yacht', 'energy', 'e2_logp', 'concrete']
    records = []
    for dataset in datasets:
        data, x_train_t, y_train_t, x_test_t, y_test_t = get_data_split(
            dataset, device)
        arch = [x_test_t.shape[1]] + ARCH_HIDDEN + [1]
        net_eval = ReLUNet(arch).to(device)
        for method in methods:
            ckpts = {}
            for seed in DEFAULT_SEEDS:
                p = CKPT_DIR / f"{dataset}_{method}_s{seed}.pt"
                if p.exists():
                    c = torch.load(p, map_location='cpu', weights_only=False)
                    ckpts[seed] = state_dict_to_weights(c['state_dict'])
            for s_A, s_B in combinations(DEFAULT_SEEDS, 2):
                if s_A not in ckpts or s_B not in ckpts:
                    continue
                fn_d, fA, fB = midpoint_fn_distance(
                    net_eval, ckpts[s_A], ckpts[s_B],
                    x_test_t, y_test_t, device)
                records.append({
                    'dataset': dataset, 'method': method,
                    's_A': s_A, 's_B': s_B,
                    'midpoint_fn_dist': fn_d,
                    'fA_norm_sq': fA, 'fB_norm_sq': fB,
                })
    return records


# ============================================================
# Within-scheme regression: d_naive ~ train_mse + 1{theory}
# ============================================================

def regression_analysis():
    """For each scheme, compute correlation between train MSE and naive distance.
    Then fit d ~ train_mse_avg + 1{theory} on the COMBINED data."""
    with open(OUT_DIR / 'lmc_results.json') as f:
        records = json.load(f)
    # Need train_mse for each pair. Load from train_summary.json
    with open(OUT_DIR / 'train_summary.json') as f:
        train_summary = json.load(f)
    train_mse = {(r['dataset'], r['method'], r['seed']): r['final_mse']
                 for r in train_summary}

    rows = []
    for r in records:
        if r['pair_type'] not in ('he-he', 'theory-theory', 'orthogonal-orthogonal'):
            continue
        ds = r['dataset']
        method = r['method_A']  # within-scheme so A == B
        m_A = train_mse.get((ds, method, r['seed_A']))
        m_B = train_mse.get((ds, method, r['seed_B']))
        if m_A is None or m_B is None:
            continue
        rows.append({
            'dataset': ds, 'method': method,
            'd_naive': r['naive_dist'],
            'd_aligned': r['aligned_dist'],
            'barrier_naive': r['naive_barrier'],
            'train_mse_avg': (m_A + m_B) / 2,
            'is_theory': int(method == 'theory'),
        })
    rows = np.array(rows, dtype=object) if rows else None
    if rows is None or len(rows) == 0:
        return {}

    out = {'per_method_corr': {}, 'overall_partial_corr': None}
    for method in ('he', 'theory', 'orthogonal'):
        sub = [r for r in rows if r['method'] == method]
        if len(sub) < 4:
            continue
        d = np.array([r['d_naive'] for r in sub])
        m = np.array([r['train_mse_avg'] for r in sub])
        rho, p = pearsonr(m, d)
        out['per_method_corr'][method] = {'rho': float(rho), 'p': float(p), 'n': len(sub)}

    # Joint regression d ~ train_mse + 1{theory}
    d = np.array([r['d_naive'] for r in rows])
    m = np.array([r['train_mse_avg'] for r in rows])
    is_theory = np.array([r['is_theory'] for r in rows], dtype=float)
    # OLS via numpy
    X = np.column_stack([np.ones_like(d), m, is_theory])
    beta, *_ = np.linalg.lstsq(X, d, rcond=None)
    pred = X @ beta
    resid = d - pred
    sse = float(np.sum(resid ** 2))
    sst = float(np.sum((d - d.mean()) ** 2))
    r2 = 1 - sse / sst
    # SE estimates (unbiased)
    n, k = X.shape
    sigma2 = sse / (n - k)
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t_stat = beta / se
    out['overall_partial_corr'] = {
        'beta_intercept': float(beta[0]),
        'beta_train_mse': float(beta[1]),
        'beta_is_theory': float(beta[2]),
        'se_intercept': float(se[0]),
        'se_train_mse': float(se[1]),
        'se_is_theory': float(se[2]),
        't_intercept': float(t_stat[0]),
        't_train_mse': float(t_stat[1]),
        't_is_theory': float(t_stat[2]),
        'r2': float(r2),
        'n': int(n),
    }
    return out


# ============================================================
# CLI
# ============================================================

def main():
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)-7s: %(message)s',
                        datefmt='%H:%M:%S')
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--skip-train', action='store_true',
                        help='Only run analysis on existing checkpoints')
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.set_num_threads(4)

    N_values = [0, 1, 2, 4, 8, 16, 32, 64]
    beta_values = [0.1, 0.2, 0.5, 1.0]
    seeds = DEFAULT_SEEDS

    all_results = {}

    if not args.skip_train:
        logger.info("=" * 70)
        logger.info("Ablation A: N-scan (LogP)")
        logger.info("=" * 70)
        cmd_N_scan(N_values, seeds, device, force=args.force)

        logger.info("=" * 70)
        logger.info("Ablation B-2: tiny-He (Yacht)")
        logger.info("=" * 70)
        cmd_tiny_he(beta_values, seeds, device, force=args.force)

    logger.info("=" * 70)
    logger.info("Ablation A analysis")
    logger.info("=" * 70)
    all_results['N_scan'] = analyze_N_scan(N_values, seeds, device)

    logger.info("=" * 70)
    logger.info("Ablation B-2 analysis")
    logger.info("=" * 70)
    all_results['tiny_he'] = analyze_tiny_he(beta_values, seeds, device)

    logger.info("=" * 70)
    logger.info("Ablation D: midpoint function distance")
    logger.info("=" * 70)
    all_results['midpoint_fn'] = cmd_midpoint_fn(device)

    logger.info("=" * 70)
    logger.info("Within-scheme regression d ~ train_mse + 1{theory}")
    logger.info("=" * 70)
    all_results['regression'] = regression_analysis()
    print(json.dumps(all_results['regression'], indent=2))

    out_path = ABL_DIR / 'ablation_results.json'
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info("Saved → %s", out_path)


if __name__ == '__main__':
    main()
