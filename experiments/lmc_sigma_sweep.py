#!/usr/bin/env python3
"""Ablation B-1: σ_Δ sweep for Theory-Init middle layers.

Vary σ in W_ell = I + N(0, σ^2) for the (L-2) middle layers of the
theory-init network on Yacht. The first layer (physics-encoded) and the
output layer are unchanged. We post-hoc replace the middle layers with
freshly sampled I + σ·z (z standard Gaussian) using a deterministic per-σ
RNG seeded by the init seed, then train with the standard LMC protocol
(see lmc_experiment.train_one).

For each σ ∈ {0, 1e-3, 1e-2, 1e-1, 1.0} and seed ∈ {0,1,2,3}:
  - build theory_init_yacht weights at init_seed,
  - replace middle-layer (W,b) with (I + σ·N(0,1), 0),
  - train via train_one.

Then run within-σ pair LMC (6 pairs / σ), plus cross-σ representative
pairs (seed 0 across σ values), and produce one summary figure + JSON.

Reuses functions from lmc_experiment.py — does NOT modify it.

Usage (single command — runs train + analyze + plot):
    python lmc_sigma_sweep.py
"""

import json
import logging
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent

import _bootstrap  # noqa: F401,E402  (puts ../src and this dir on sys.path)
from model import ReLUNet  # noqa: E402
from run_benchmarks import THEORY_INIT_FUNCS  # noqa: E402

# Reuse the LMC pipeline pieces verbatim from lmc_experiment.py.
from lmc_experiment import (  # noqa: E402
    DATA_SEED,
    ARCH_HIDDEN,
    train_one,
    get_data_split,
    state_dict_to_weights,
    weight_matching,
    apply_perms,
    barrier_curve,
    perm_distance,
)

logger = logging.getLogger(__name__)

# ============================================================
# Config
# ============================================================

DATASET = 'yacht'
SIGMAS = [0.0, 1e-3, 1e-2, 1e-1, 1.0]
SEEDS = [0, 1, 2, 3]

# Reference He-He medians on yacht (from existing lmc_experiment results).
HEHE_NAIVE_DIST_REF = 28.811
HEHE_NAIVE_BARRIER_REF = 1.1967

OUT_DIR = SCRIPT_DIR / 'results' / 'lmc'
CKPT_DIR = OUT_DIR / 'checkpoints_sigma_sweep'
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

JSON_PATH = OUT_DIR / 'sigma_sweep_results.json'
FIG_PDF = OUT_DIR / 'fig_sigma_sweep.pdf'
FIG_PNG = OUT_DIR / 'fig_sigma_sweep.png'

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def _sigma_tag(sigma: float) -> str:
    """Filename-safe sigma tag (e.g., 0p01, 1p0)."""
    if sigma == 0.0:
        return '0'
    s = f"{sigma:g}".replace('.', 'p').replace('-', 'm')
    return s


# ============================================================
# Build theory-init weights with σ override on middle layers
# ============================================================

def build_theory_weights_sigma(arch, init_seed: int, sigma: float):
    """Return theory-init weights for yacht with the (L-2) middle layers
    replaced by (I + σ·z, 0), z ~ N(0,1) standard Gaussian.

    Layer 0 (physics-encoded input layer) and the output layer are
    untouched. Per-σ RNG is seeded by init_seed and a fixed offset so
    different σ values give different but reproducible noise samples.
    """
    init_fn = THEORY_INIT_FUNCS[DATASET]
    weights = init_fn(arch, seed=init_seed)
    # weights[0] = first layer (physics), weights[-1] = output layer,
    # weights[1 ... L-2] = middle layers (we override these).
    rng = np.random.RandomState(init_seed * 7919 + 31337)
    L = len(arch) - 1
    new_weights = [weights[0]]
    for li in range(1, L - 1):
        ni, no = arch[li], arch[li + 1]
        W = np.zeros((no, ni), dtype=np.float64)
        k = min(ni, no)
        W[:k, :k] = np.eye(k, dtype=np.float64)
        if sigma > 0.0:
            W += rng.randn(no, ni) * sigma
        b = np.zeros((no,), dtype=np.float64)
        new_weights.append((W, b))
    new_weights.append(weights[-1])
    return new_weights


def build_net_sigma(arch, init_seed: int, sigma: float, device) -> ReLUNet:
    weights = build_theory_weights_sigma(arch, init_seed, sigma)
    return ReLUNet(arch, weights).to(device)


# ============================================================
# Training (monkey-patches build_net via run_one wrapper)
# ============================================================

def _train_sigma_one(init_seed: int, sigma: float,
                     data, x_train_t, y_train_t, x_test_t, y_test_t):
    """Train one theory-init-with-σ network on yacht. Mirrors
    lmc_experiment.train_one but builds the σ-overridden net itself.
    """
    import torch.nn.functional as F  # local import to keep top of file clean

    d_in = x_train_t.shape[1]
    arch = [d_in] + ARCH_HIDDEN + [1]
    net = build_net_sigma(arch, init_seed, sigma, DEVICE)

    n = x_train_t.shape[0]
    gen_split = torch.Generator().manual_seed(DATA_SEED + 9999)
    perm = torch.randperm(n, generator=gen_split)
    n_val = max(1, int(0.2 * n))
    val_idx, trn_idx = perm[:n_val], perm[n_val:]
    x_trn = x_train_t[trn_idx].to(DEVICE)
    y_trn = y_train_t[trn_idx].to(DEVICE)
    x_val = x_train_t[val_idx].to(DEVICE)
    y_val = y_train_t[val_idx].to(DEVICE)
    x_tst = x_test_t.to(DEVICE)
    y_tst = y_test_t.to(DEVICE)

    net.eval()
    with torch.no_grad():
        init_mse = float(F.mse_loss(net(x_tst), y_tst))

    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    bs = min(256, x_trn.shape[0])
    gen_batch = torch.Generator().manual_seed(init_seed + 1000)

    best_val = float('inf')
    best_epoch = 0
    best_state = None
    epochs = 3000
    patience = 200
    log_every = 10
    t0 = time.time()
    epoch = 0
    for epoch in range(1, epochs + 1):
        net.train()
        perm_e = torch.randperm(x_trn.shape[0], generator=gen_batch).to(DEVICE)
        for start in range(0, x_trn.shape[0], bs):
            idx = perm_e[start:start + bs]
            loss = F.mse_loss(net(x_trn[idx]), y_trn[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % log_every == 0 or epoch == epochs:
            net.eval()
            with torch.no_grad():
                val_mse = float(F.mse_loss(net(x_val), y_val))
            if val_mse < best_val:
                best_val = val_mse
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone()
                              for k, v in net.state_dict().items()}
            if epoch - best_epoch >= patience:
                break

    if best_state is not None:
        net.load_state_dict(best_state)
        net.to(DEVICE)
    net.eval()
    with torch.no_grad():
        final_mse = float(F.mse_loss(net(x_tst), y_tst))

    return {
        'state_dict_cpu': {k: v.cpu() for k, v in net.state_dict().items()},
        'arch': arch,
        'init_mse': init_mse,
        'best_val_mse': best_val,
        'final_mse': final_mse,
        'best_epoch': best_epoch,
        'epochs_done': epoch,
        'wall_s': time.time() - t0,
    }


def cmd_train():
    torch.set_num_threads(4)
    data, x_train_t, y_train_t, x_test_t, y_test_t = get_data_split(
        DATASET, DEVICE)
    logger.info("Yacht: train=%d test=%d (DATA_SEED=%d)",
                x_train_t.shape[0], x_test_t.shape[0], DATA_SEED)

    n_total = len(SIGMAS) * len(SEEDS)
    n_done = 0
    for sigma in SIGMAS:
        tag = _sigma_tag(sigma)
        for seed in SEEDS:
            ckpt_path = CKPT_DIR / f"yacht_theory_sigma{tag}_s{seed}.pt"
            if ckpt_path.exists():
                logger.info("  [%d/%d] σ=%g s%d EXISTS, skipping",
                            n_done + 1, n_total, sigma, seed)
                n_done += 1
                continue
            logger.info("  [%d/%d] σ=%g s%d training...",
                        n_done + 1, n_total, sigma, seed)
            result = _train_sigma_one(
                seed, sigma, data, x_train_t, y_train_t, x_test_t, y_test_t)
            torch.save({
                'state_dict': result.pop('state_dict_cpu'),
                'arch': result['arch'],
                'metadata': {
                    'dataset': DATASET, 'method': 'theory',
                    'sigma': sigma, 'seed': seed,
                    'data_seed': DATA_SEED,
                    **{k: v for k, v in result.items() if k != 'arch'},
                },
            }, ckpt_path)
            logger.info("    init=%.4f best_val=%.4f final=%.4f ep=%d %.1fs",
                        result['init_mse'], result['best_val_mse'],
                        result['final_mse'], result['epochs_done'],
                        result['wall_s'])
            n_done += 1


# ============================================================
# Analysis
# ============================================================

def _load_ckpt_weights(sigma, seed):
    tag = _sigma_tag(sigma)
    ckpt = torch.load(CKPT_DIR / f"yacht_theory_sigma{tag}_s{seed}.pt",
                      map_location='cpu', weights_only=False)
    return state_dict_to_weights(ckpt['state_dict']), ckpt


def _is_identity_perms(perms):
    return all(np.array_equal(p, np.arange(len(p))) for p in perms)


def _evaluate_pair(net_eval, wA, wB, x_eval, y_eval, rng_seed: int,
                   match_iter=20, n_restarts=5, n_alphas=21):
    """Compute naive + aligned barrier and distance for a single pair,
    plus identity-optimal flag."""
    rng = np.random.RandomState(rng_seed)
    naive_barrier, _, _ = barrier_curve(net_eval, wA, wB, x_eval, y_eval,
                                        n_alphas=n_alphas, device=DEVICE)
    naive_dist, _ = perm_distance(wA, wB)
    perms = weight_matching(wA, wB, n_iter=match_iter, rng=rng,
                            n_restarts=n_restarts)
    wB_aligned = apply_perms(wB, perms)
    aligned_barrier, _, _ = barrier_curve(net_eval, wA, wB_aligned, x_eval,
                                          y_eval, n_alphas=n_alphas,
                                          device=DEVICE)
    aligned_dist, _ = perm_distance(wA, wB_aligned)
    return {
        'naive_barrier': float(naive_barrier),
        'aligned_barrier': float(aligned_barrier),
        'naive_dist': float(naive_dist),
        'aligned_dist': float(aligned_dist),
        'identity_optimal': bool(_is_identity_perms(perms)),
    }


def cmd_analyze():
    torch.set_num_threads(4)
    data, x_train_t, y_train_t, x_test_t, y_test_t = get_data_split(
        DATASET, DEVICE)
    x_eval = x_test_t
    y_eval = y_test_t

    # Load all checkpoints
    loaded = {}
    arch_ref = None
    for sigma in SIGMAS:
        for seed in SEEDS:
            try:
                w, ckpt = _load_ckpt_weights(sigma, seed)
            except FileNotFoundError:
                logger.warning("Missing checkpoint σ=%g s%d", sigma, seed)
                continue
            loaded[(sigma, seed)] = (w, ckpt)
            if arch_ref is None:
                arch_ref = ckpt['arch']

    net_eval = ReLUNet(arch_ref).to(DEVICE)

    pair_records = []
    pair_idx = 0

    # Within-σ pairs
    for sigma in SIGMAS:
        avail = [s for s in SEEDS if (sigma, s) in loaded]
        for s_A, s_B in combinations(avail, 2):
            wA = loaded[(sigma, s_A)][0]
            wB = loaded[(sigma, s_B)][0]
            r = _evaluate_pair(net_eval, wA, wB, x_eval, y_eval,
                               rng_seed=42 + pair_idx)
            pair_idx += 1
            r.update({'kind': 'within',
                      'sigma_A': sigma, 'sigma_B': sigma,
                      'seed_A': s_A, 'seed_B': s_B,
                      'final_mse_A': loaded[(sigma, s_A)][1]['metadata']
                          .get('final_mse'),
                      'final_mse_B': loaded[(sigma, s_B)][1]['metadata']
                          .get('final_mse')})
            pair_records.append(r)
            logger.info("  σ=%g s%d-s%d  naive=%.4f aligned=%.4f "
                        "d_naive=%.3f d_aligned=%.3f id=%s",
                        sigma, s_A, s_B, r['naive_barrier'],
                        r['aligned_barrier'], r['naive_dist'],
                        r['aligned_dist'], r['identity_optimal'])

    # Cross-σ pairs at seed 0 (representative) — every σ_X vs σ_Y, X<Y
    seed_for_cross = 0
    for sa, sb in combinations(SIGMAS, 2):
        if (sa, seed_for_cross) not in loaded or (sb, seed_for_cross) not in loaded:
            continue
        wA = loaded[(sa, seed_for_cross)][0]
        wB = loaded[(sb, seed_for_cross)][0]
        r = _evaluate_pair(net_eval, wA, wB, x_eval, y_eval,
                           rng_seed=42 + pair_idx)
        pair_idx += 1
        r.update({'kind': 'cross', 'sigma_A': sa, 'sigma_B': sb,
                  'seed_A': seed_for_cross, 'seed_B': seed_for_cross})
        pair_records.append(r)
        logger.info("  CROSS σ=%g vs %g (s0)  naive=%.4f d_naive=%.3f id=%s",
                    sa, sb, r['naive_barrier'], r['naive_dist'],
                    r['identity_optimal'])

    # Aggregate per-σ medians for within-σ pairs
    per_sigma = {}
    for sigma in SIGMAS:
        rs = [r for r in pair_records
              if r['kind'] == 'within' and r['sigma_A'] == sigma]
        if not rs:
            continue
        per_sigma[str(sigma)] = {
            'sigma': sigma,
            'n_pairs': len(rs),
            'naive_barrier_med': float(np.median([r['naive_barrier'] for r in rs])),
            'aligned_barrier_med': float(np.median([r['aligned_barrier'] for r in rs])),
            'naive_dist_med': float(np.median([r['naive_dist'] for r in rs])),
            'aligned_dist_med': float(np.median([r['aligned_dist'] for r in rs])),
            'identity_optimal_count': int(sum(r['identity_optimal'] for r in rs)),
            'identity_optimal_total': len(rs),
            'final_mse_med': float(np.median(
                [(r['final_mse_A'] + r['final_mse_B']) / 2.0
                 for r in rs if r.get('final_mse_A') is not None])),
        }

    # Identity-optimal totals across σ
    id_total = sum(v['identity_optimal_count'] for v in per_sigma.values())
    n_total = sum(v['identity_optimal_total'] for v in per_sigma.values())

    out = {
        'dataset': DATASET,
        'sigmas': SIGMAS,
        'seeds': SEEDS,
        'per_sigma': per_sigma,
        'identity_optimal_total': f"{id_total}/{n_total}",
        'reference_he_he': {
            'naive_dist_med': HEHE_NAIVE_DIST_REF,
            'naive_barrier_med': HEHE_NAIVE_BARRIER_REF,
        },
        'pair_records': pair_records,
    }
    with open(JSON_PATH, 'w') as f:
        json.dump(out, f, indent=2, default=str)
    logger.info("Saved %d pair records → %s", len(pair_records), JSON_PATH)
    logger.info("Identity-optimal: %d/%d across σ", id_total, n_total)
    return out


# ============================================================
# Plot
# ============================================================

def cmd_plot(results=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if results is None:
        with open(JSON_PATH) as f:
            results = json.load(f)
    per_sigma = results['per_sigma']
    sigmas = SIGMAS

    # x-axis: log(σ + ε) to handle σ=0
    eps = 1e-4
    xs = [s if s > 0 else eps for s in sigmas]
    naive_dist = [per_sigma[str(s)]['naive_dist_med']
                  if str(s) in per_sigma else np.nan for s in sigmas]
    naive_barr = [per_sigma[str(s)]['naive_barrier_med']
                  if str(s) in per_sigma else np.nan for s in sigmas]
    id_counts = [per_sigma[str(s)]['identity_optimal_count']
                 if str(s) in per_sigma else 0 for s in sigmas]

    fig, ax1 = plt.subplots(figsize=(4.6, 3.0))
    color_d = '#1f78b4'
    color_b = '#e31a1c'
    ax1.plot(xs, naive_dist, marker='o', color=color_d,
             label=r'naive distance $\|\theta_A-\theta_B\|_F$')
    ax1.set_xscale('log')
    ax1.set_xlabel(r'$\sigma_\Delta$ (middle-layer noise scale)', fontsize=9)
    ax1.set_ylabel('median naive distance', color=color_d, fontsize=9)
    ax1.tick_params(axis='y', labelcolor=color_d, labelsize=8)
    ax1.tick_params(axis='x', labelsize=8)
    # σ=0 tick label
    sig_tick_pos = [eps, 1e-3, 1e-2, 1e-1, 1.0]
    sig_tick_lab = ['0', '$10^{-3}$', '$10^{-2}$', '$10^{-1}$', '$1.0$']
    ax1.set_xticks(sig_tick_pos)
    ax1.set_xticklabels(sig_tick_lab, fontsize=8)

    # He-He horizontal reference (naive distance)
    ax1.axhline(y=HEHE_NAIVE_DIST_REF, color=color_d, linestyle='--',
                linewidth=0.9, alpha=0.6,
                label=f'He-He median (d = {HEHE_NAIVE_DIST_REF:.1f})')

    # Annotate identity-optimal counts
    for x, y, c in zip(xs, naive_dist, id_counts):
        if not np.isnan(y):
            ax1.annotate(f"id:{c}/6", xy=(x, y), xytext=(0, 7),
                         textcoords='offset points',
                         ha='center', fontsize=7, color=color_d)

    ax2 = ax1.twinx()
    ax2.plot(xs, naive_barr, marker='s', color=color_b,
             label='naive barrier')
    ax2.axhline(y=HEHE_NAIVE_BARRIER_REF, color=color_b, linestyle='--',
                linewidth=0.9, alpha=0.6,
                label=f'He-He barrier ({HEHE_NAIVE_BARRIER_REF:.2f})')
    ax2.set_ylabel('median naive barrier', color=color_b, fontsize=9)
    ax2.tick_params(axis='y', labelcolor=color_b, labelsize=8)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               fontsize=6.5, frameon=False, loc='upper left')

    ax1.set_title(r'Theory-Init: $\sigma_\Delta$ ablation on Yacht',
                  fontsize=10)
    ax1.spines['top'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_PDF, bbox_inches='tight')
    fig.savefig(FIG_PNG, dpi=140, bbox_inches='tight')
    plt.close(fig)
    logger.info("Figure → %s, %s", FIG_PDF, FIG_PNG)


# ============================================================
# Main: run all three phases in sequence
# ============================================================

def main():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)-7s: %(message)s',
        datefmt='%H:%M:%S')
    t0 = time.time()
    logger.info("=== σ_Δ sweep on Yacht (theory-init), σ ∈ %s ===", SIGMAS)
    cmd_train()
    logger.info("=== Train done in %.1fs. Analyzing… ===", time.time() - t0)
    results = cmd_analyze()
    logger.info("=== Analyze done. Plotting… ===")
    cmd_plot(results)
    logger.info("=== ALL DONE in %.1fs ===", time.time() - t0)


if __name__ == '__main__':
    main()
