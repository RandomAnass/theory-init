#!/usr/bin/env python3
"""LMC (Linear Mode Connectivity) experiment for WSS@ICML 2026.

Three phases (run as subcommands):
  train    — train all (dataset, method, seed) nets, save state dicts
  analyze  — load checkpoints, compute naive + Git-Re-Basin-aligned barriers
             and permutation distances per pair-type per dataset
  plot     — generate Figure 1 (bar chart) and Table 1 (compact)

Datasets: UCI Yacht, UCI Energy, Molecular LogP.
Methods : he, theory, orthogonal.
Seeds   : 0, 1, 2, 3 (4 per scheme; 6 within-scheme pairs each).
Arch    : [d_in, 64, 64, 64, 1] — 3 hidden layers, width 64.

Pair types evaluated:
  he-he, theory-theory, ortho-ortho            (within-scheme: 6 pairs each)
  he-theory                                    (cross-scheme: 4*4 = 16 pairs)

For each pair: naive barrier (max - mean(endpoints)) over 21 alphas, then
run Ainsworth-style iterative weight matching, then aligned barrier, then
permutation distance ||theta_A - P*theta_B||_F.

Data protocol for LMC: all 4 nets per (dataset, method) share a SINGLE
data normalization (seed=DATA_SEED), so barriers are evaluated on a
common (X, y) — only the init seed varies between paired nets.

other than the original papers, some material was used: https://github.com/ishapira1/LinearModeConnectivity 
Harvard, CS229br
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

SCRIPT_DIR = Path(__file__).resolve().parent

import _bootstrap  # noqa: F401  (puts ../src and this dir on sys.path)
from model import ReLUNet
import initializers
from run_benchmarks import (
    load_yacht, load_energy, load_concrete, normalise_data, THEORY_INIT_FUNCS,
)

logger = logging.getLogger(__name__)

# Constants
DATA_SEED = 999  # fixed train/test split + normalization for LMC barrier eval
ARCH_HIDDEN = [64, 64, 64]
DEFAULT_SEEDS = [0, 1, 2, 3]
METHODS = ['he', 'theory', 'orthogonal']

OUT_DIR = SCRIPT_DIR / "results" / "lmc"
CKPT_DIR = OUT_DIR / "checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Dataset loading (unified API)
# ============================================================

def load_dataset(name: str):
    """Return dict with keys X (n,d), y (n,), feature_names, plus extras
    like crippen_contributions for E2."""
    if name == 'yacht':
        return load_yacht()
    elif name == 'energy':
        return load_energy()
    elif name == 'concrete':
        return load_concrete()
    elif name == 'e2_logp':
        sys.path.insert(0, str(SCRIPT_DIR))
        from run_molecular import load_lipophilicity, extract_crippen_features
        smiles, y_full = load_lipophilicity()
        X_atom, contribs, crip_pred, valid_mask, n_atom_types = \
            extract_crippen_features(smiles)
        y_valid = y_full[valid_mask].reshape(-1, 1)
        return {
            'X': X_atom,
            'y': y_valid,
            'feature_names': [f'atom_type_{i}' for i in range(n_atom_types)],
            'crippen_contributions': contribs,
            'name': 'e2_logp',
        }
    else:
        raise ValueError(f"Unknown dataset: {name}")


# ============================================================
# Net build / init dispatch
# ============================================================

def build_net(method: str, dataset: str, arch, init_seed: int,
              x_train, y_train, device) -> ReLUNet:
    """Build & initialize a ReLUNet for the LMC experiment."""
    if method in ('he', 'orthogonal', 'xavier', 'lecun'):
        weights = initializers._random_init(arch, init_seed, mode=method)
        return ReLUNet(arch, weights).to(device)

    if method == 'theory':
        if dataset in ('yacht', 'energy', 'concrete'):
            init_fn = THEORY_INIT_FUNCS[dataset]
            weights = init_fn(arch, seed=init_seed)
            return ReLUNet(arch, weights).to(device)
        elif dataset == 'e2_logp':
            sys.path.insert(0, str(SCRIPT_DIR))
            from run_molecular import theory_init_molecular
            data = load_dataset('e2_logp')
            weights = theory_init_molecular(
                arch, data['crippen_contributions'],
                seed=init_seed, variant='theory_b',
            )
            return ReLUNet(arch, weights).to(device)
        else:
            raise ValueError(f"theory init not configured for {dataset}")

    raise ValueError(f"Unknown method: {method}")


# ============================================================
# Training (LMC variant — fixed data norm, variable init seed)
# ============================================================

def train_one(method: str, dataset: str, init_seed: int,
              data: dict, x_train_t, y_train_t, x_test_t, y_test_t,
              epochs: int, lr: float, patience: int, log_every: int,
              device) -> dict:
    """Train a single (dataset, method, init_seed) net using a SHARED
    data split (DATA_SEED) but a per-init-seed weight init.
    Returns {state_dict_cpu, best_val, init_mse, final_mse, epochs}."""
    d_in = x_train_t.shape[1]
    arch = [d_in] + ARCH_HIDDEN + [1]

    net = build_net(method, dataset, arch, init_seed,
                    x_train_t.cpu().numpy(), y_train_t.cpu().numpy(), device)

    # Train/val split (80/20) — uses DATA_SEED so all paired nets share the
    # same train/val partition (only the init seed varies between pairs).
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

    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    bs = min(256, x_trn.shape[0])
    gen_batch = torch.Generator().manual_seed(init_seed + 1000)

    best_val = float('inf')
    best_epoch = 0
    best_state = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        net.train()
        perm_e = torch.randperm(x_trn.shape[0], generator=gen_batch).to(device)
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
        net.to(device)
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


def get_data_split(dataset: str, device):
    """Returns (data_dict, x_train_t, y_train_t, x_test_t, y_test_t).
    Uses DATA_SEED for normalization+split, so all nets share these."""
    data = load_dataset(dataset)
    norm = normalise_data(data['X'], data['y'], seed=DATA_SEED)
    x_train_t = torch.tensor(norm['x_train'], dtype=torch.float64)
    y_train_t = torch.tensor(norm['y_train'], dtype=torch.float64).reshape(-1, 1)
    x_test_t = torch.tensor(norm['x_test'], dtype=torch.float64)
    y_test_t = torch.tensor(norm['y_test'], dtype=torch.float64).reshape(-1, 1)
    return data, x_train_t, y_train_t, x_test_t, y_test_t


# ============================================================
# Phase 1 — train all nets, save checkpoints
# ============================================================

def cmd_train(args):
    device = torch.device(args.device)
    torch.set_num_threads(args.num_threads)

    methods = args.methods or METHODS
    datasets = args.datasets or ['yacht', 'energy', 'e2_logp']
    seeds = args.seeds or DEFAULT_SEEDS

    n_total = len(datasets) * len(methods) * len(seeds)
    n_done = 0
    summary = []

    for dataset in datasets:
        logger.info("=" * 70)
        logger.info("DATASET: %s", dataset)
        logger.info("=" * 70)
        data, x_train_t, y_train_t, x_test_t, y_test_t = get_data_split(
            dataset, device)
        logger.info("  Splits: train=%d val~%d test=%d (DATA_SEED=%d)",
                    int(0.8 * x_train_t.shape[0]),
                    int(0.2 * x_train_t.shape[0]),
                    x_test_t.shape[0], DATA_SEED)

        for method in methods:
            for seed in seeds:
                ckpt_path = CKPT_DIR / f"{dataset}_{method}_s{seed}.pt"
                if ckpt_path.exists() and not args.force:
                    logger.info("  [%d/%d] %s/%s/s%d EXISTS, skipping",
                                n_done + 1, n_total, dataset, method, seed)
                    n_done += 1
                    continue
                logger.info("  [%d/%d] %s/%s/s%d training...",
                            n_done + 1, n_total, dataset, method, seed)
                result = train_one(
                    method, dataset, seed, data,
                    x_train_t, y_train_t, x_test_t, y_test_t,
                    epochs=args.epochs, lr=args.lr,
                    patience=args.patience, log_every=args.log_every,
                    device=device,
                )
                torch.save({
                    'state_dict': result.pop('state_dict_cpu'),
                    'arch': result['arch'],
                    'metadata': {
                        'dataset': dataset, 'method': method, 'seed': seed,
                        'data_seed': DATA_SEED,
                        **{k: v for k, v in result.items() if k != 'arch'},
                    },
                }, ckpt_path)
                logger.info("    init_mse=%.4f  best_val=%.4f  final=%.4f  ep=%d  %.1fs",
                            result['init_mse'], result['best_val_mse'],
                            result['final_mse'], result['epochs_done'],
                            result['wall_s'])
                summary.append({'dataset': dataset, 'method': method,
                                'seed': seed, **{k: v for k, v in result.items() if k != 'arch'}})
                n_done += 1

    # Save summary
    with open(OUT_DIR / 'train_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("Done. %d nets trained / loaded.", n_total)


# ============================================================
# Phase 2 — barriers + Git Re-Basin alignment + perm distance
# ============================================================

def state_dict_to_weights(sd):
    """Extract list of (W, b) from a ReLUNet state_dict.
    Convention: layers named 'layers.{i}.weight' / '.bias'."""
    layers = sorted({k.split('.')[1] for k in sd if k.startswith('layers.')},
                    key=int)
    weights = []
    for L in layers:
        W = sd[f'layers.{L}.weight'].cpu().numpy().astype(np.float64)
        b = sd[f'layers.{L}.bias'].cpu().numpy().astype(np.float64)
        weights.append((W, b))
    return weights


def weights_to_state_dict(weights, ref_sd):
    out = {}
    for i, (W, b) in enumerate(weights):
        out[f'layers.{i}.weight'] = torch.tensor(W).to(ref_sd[f'layers.{i}.weight'].dtype)
        out[f'layers.{i}.bias'] = torch.tensor(b).to(ref_sd[f'layers.{i}.bias'].dtype)
    return out


def apply_perms(weights, perms):
    """Apply layer-wise permutations to net B.
    perms[ell] is the permutation acting on hidden layer ell's neurons
    (1-indexed: perms[0] acts on layer 1's neurons, etc.).
    weights has L weight matrices (L layers); we have L-1 hidden layers."""
    L = len(weights)
    out = []
    for ell in range(L):
        W, b = weights[ell]
        # rows are layer ell's output neurons; if ell < L-1 (hidden), permute rows by perms[ell]
        # cols are layer ell's input neurons; if ell > 0, permute cols by perms[ell-1]
        if ell < L - 1:
            P_out = perms[ell]
            W = W[P_out, :]
            b = b[P_out]
        if ell > 0:
            P_in = perms[ell - 1]
            W = W[:, P_in]
        out.append((W, b))
    return out


def _wm_total_cost(weights_A, weights_B, perms):
    """Sum of <W_A, P W_B P'> over all hidden layers (used for restart picking)."""
    n_hidden = len(perms)
    total = 0.0
    for ell in range(n_hidden):
        W_A_in = weights_A[ell][0]
        W_B_in = weights_B[ell][0].copy()
        if ell > 0:
            W_B_in = W_B_in[:, perms[ell - 1]]
        W_B_in = W_B_in[perms[ell], :]
        W_A_out = weights_A[ell + 1][0]
        W_B_out = weights_B[ell + 1][0].copy()
        if ell + 1 < n_hidden:
            W_B_out = W_B_out[perms[ell + 1], :]
        W_B_out = W_B_out[:, perms[ell]]
        b_A = weights_A[ell][1]
        b_B = weights_B[ell][1][perms[ell]]
        total += float(np.sum(W_A_in * W_B_in)) \
               + float(np.sum(W_A_out * W_B_out)) \
               + float(np.sum(b_A * b_B))
    return total


def _weight_matching_one(weights_A, weights_B, n_iter, rng,
                         init_perms=None, tol=1e-12):
    """One run of Ainsworth-style iterative weight matching.

    Adds the reference algorithm's progress-based early-break: stop when a
    full sweep over hidden layers improves total cost by less than `tol`.
    """
    L = len(weights_A)
    n_hidden = L - 1
    hidden_sizes = [weights_A[ell][0].shape[0] for ell in range(n_hidden)]
    if init_perms is None:
        perms = [np.arange(n) for n in hidden_sizes]
    else:
        perms = [p.copy() for p in init_perms]

    last_cost = _wm_total_cost(weights_A, weights_B, perms)
    for it in range(n_iter):
        layer_order = list(range(n_hidden))
        rng.shuffle(layer_order)
        for ell in layer_order:
            W_A_in = weights_A[ell][0]
            W_B_in = weights_B[ell][0].copy()
            if ell > 0:
                W_B_in = W_B_in[:, perms[ell - 1]]
            W_A_out = weights_A[ell + 1][0]
            W_B_out = weights_B[ell + 1][0].copy()
            if ell + 1 < n_hidden:
                W_B_out = W_B_out[perms[ell + 1], :]
            b_A = weights_A[ell][1]
            b_B = weights_B[ell][1]
            cost = W_A_in @ W_B_in.T + W_A_out.T @ W_B_out + np.outer(b_A, b_B)
            _, col_ind = linear_sum_assignment(-cost)
            perms[ell] = col_ind.copy()
        new_cost = _wm_total_cost(weights_A, weights_B, perms)
        if new_cost - last_cost < tol:
            break
        last_cost = new_cost
    return perms, last_cost


def weight_matching(weights_A, weights_B, n_iter=20, rng=None, n_restarts=5):
    """Iteratively find permutations P_0, ..., P_{L-2} aligning B to A.

    Runs `n_restarts` random initialisations and returns the best (highest
    total alignment cost). The first restart starts from identity; subsequent
    restarts start from random permutations to escape local optima.

    Per Ainsworth et al. 2023 (Git Re-Basin), the inner loop iterates layer
    permutations until convergence (no further improvement); we cap at
    `n_iter=20` per restart and add a progress-based early break.
    """
    if rng is None:
        rng = np.random.RandomState(0)
    L = len(weights_A)
    n_hidden = L - 1
    hidden_sizes = [weights_A[ell][0].shape[0] for ell in range(n_hidden)]
    best_perms = None
    best_cost = -np.inf
    for r in range(max(1, n_restarts)):
        if r == 0:
            init_perms = None  # identity
        else:
            init_perms = [rng.permutation(n) for n in hidden_sizes]
        perms, cost = _weight_matching_one(
            weights_A, weights_B, n_iter=n_iter, rng=rng,
            init_perms=init_perms,
        )
        if cost > best_cost:
            best_cost = cost
            best_perms = perms
    return best_perms


def perm_distance(weights_A, weights_B_aligned):
    """Frobenius distance between aligned parameter vectors."""
    diff_sq = 0.0
    norm_A_sq = 0.0
    for (WA, bA), (WB, bB) in zip(weights_A, weights_B_aligned):
        diff_sq += float(np.sum((WA - WB) ** 2)) + float(np.sum((bA - bB) ** 2))
        norm_A_sq += float(np.sum(WA ** 2)) + float(np.sum(bA ** 2))
    return float(np.sqrt(diff_sq)), float(np.sqrt(norm_A_sq))


def interpolate_weights(weights_A, weights_B, alpha):
    return [(((1 - alpha) * WA + alpha * WB), ((1 - alpha) * bA + alpha * bB))
            for (WA, bA), (WB, bB) in zip(weights_A, weights_B)]


def barrier_curve(net, weights_A, weights_B, x_eval, y_eval, n_alphas=21,
                  device=None):
    """Evaluate MSE on (x_eval, y_eval) along linear interpolation
    A → B over n_alphas."""
    alphas = np.linspace(0, 1, n_alphas)
    losses = []
    ref_sd = {k: v for k, v in net.state_dict().items()}
    for alpha in alphas:
        interp = interpolate_weights(weights_A, weights_B, alpha)
        sd = weights_to_state_dict(interp, ref_sd)
        net.load_state_dict(sd)
        net.eval()
        with torch.no_grad():
            y_pred = net(x_eval.to(device))
            losses.append(float(F.mse_loss(y_pred, y_eval.to(device))))
    losses = np.array(losses)
    L_endpoints = (losses[0] + losses[-1]) / 2.0
    L_max = float(losses.max())
    return float(L_max - L_endpoints), losses.tolist(), alphas.tolist()


def cmd_analyze(args):
    device = torch.device(args.device)
    torch.set_num_threads(args.num_threads)

    methods = args.methods or METHODS
    datasets = args.datasets or ['yacht', 'energy', 'e2_logp']
    seeds = args.seeds or DEFAULT_SEEDS

    all_results = []

    for dataset in datasets:
        logger.info("=" * 70)
        logger.info("ANALYZING %s", dataset)
        logger.info("=" * 70)
        data, x_train_t, y_train_t, x_test_t, y_test_t = get_data_split(
            dataset, device)
        x_eval = x_test_t  # use test split for barriers

        # Load all checkpoints for this dataset
        loaded = {}  # (method, seed) -> {'weights': [...], 'state_dict': sd, 'arch': ...}
        for method in methods:
            for seed in seeds:
                ckpt_path = CKPT_DIR / f"{dataset}_{method}_s{seed}.pt"
                if not ckpt_path.exists():
                    logger.warning("  Missing: %s", ckpt_path)
                    continue
                ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
                w = state_dict_to_weights(ckpt['state_dict'])
                loaded[(method, seed)] = {
                    'weights': w, 'state_dict': ckpt['state_dict'],
                    'arch': ckpt['arch'],
                    'final_mse': ckpt['metadata'].get('final_mse'),
                    'best_val_mse': ckpt['metadata'].get('best_val_mse'),
                }

        if not loaded:
            logger.warning("  No checkpoints found for %s", dataset)
            continue

        # Evaluation net (architecture from first ckpt)
        any_arch = next(iter(loaded.values()))['arch']
        net_eval = ReLUNet(any_arch).to(device)

        pair_idx = [0]  # closure over a counter — fresh RNG per pair

        def evaluate_pair(name_pair, m_A, s_A, m_B, s_B):
            rng = np.random.RandomState(42 + pair_idx[0])
            pair_idx[0] += 1
            entry_A = loaded[(m_A, s_A)]
            entry_B = loaded[(m_B, s_B)]
            wA = entry_A['weights']
            wB_naive = entry_B['weights']

            t0 = time.time()
            # Naive
            naive_barrier, naive_curve, alphas = barrier_curve(
                net_eval, wA, wB_naive, x_eval, y_test_t,
                n_alphas=args.n_alphas, device=device,
            )
            naive_dist, ref_norm = perm_distance(wA, wB_naive)

            # Aligned via Git Re-Basin (with random restarts to escape local optima)
            perms = weight_matching(wA, wB_naive, n_iter=args.match_iter,
                                    rng=rng, n_restarts=args.n_restarts)
            wB_aligned = apply_perms(wB_naive, perms)
            aligned_barrier, aligned_curve, _ = barrier_curve(
                net_eval, wA, wB_aligned, x_eval, y_test_t,
                n_alphas=args.n_alphas, device=device,
            )
            aligned_dist, _ = perm_distance(wA, wB_aligned)
            wall = time.time() - t0

            return {
                'pair_type': name_pair,
                'method_A': m_A, 'seed_A': s_A,
                'method_B': m_B, 'seed_B': s_B,
                'naive_barrier': naive_barrier,
                'aligned_barrier': aligned_barrier,
                'naive_curve': naive_curve,
                'aligned_curve': aligned_curve,
                'alphas': alphas,
                'naive_dist': naive_dist,
                'aligned_dist': aligned_dist,
                'ref_norm': ref_norm,
                'wall_s': wall,
            }

        # Within-scheme pairs
        records = []
        for method in methods:
            avail = [s for s in seeds if (method, s) in loaded]
            for s_A, s_B in combinations(avail, 2):
                rec = evaluate_pair(f"{method}-{method}", method, s_A, method, s_B)
                rec['dataset'] = dataset
                records.append(rec)
                logger.info("  %s/%s s%d-s%d  naive=%.4f  aligned=%.4f  d_naive=%.3f  d_aligned=%.3f",
                            dataset, method, s_A, s_B,
                            rec['naive_barrier'], rec['aligned_barrier'],
                            rec['naive_dist'], rec['aligned_dist'])

        # Cross-scheme: he <-> theory (the main "structural" comparison)
        if 'he' in methods and 'theory' in methods:
            he_seeds = [s for s in seeds if ('he', s) in loaded]
            th_seeds = [s for s in seeds if ('theory', s) in loaded]
            for s_A in he_seeds:
                for s_B in th_seeds:
                    rec = evaluate_pair("he-theory", 'he', s_A, 'theory', s_B)
                    rec['dataset'] = dataset
                    records.append(rec)
            logger.info("  Cross-scheme he-theory: %d pairs",
                        len(he_seeds) * len(th_seeds))

        all_results.extend(records)

    # Save
    with open(OUT_DIR / 'lmc_results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info("Saved %d pair records → %s", len(all_results),
                OUT_DIR / 'lmc_results.json')


# ============================================================
# Phase 3 — plot + table
# ============================================================

def cmd_plot(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    with open(OUT_DIR / 'lmc_results.json') as f:
        records = json.load(f)
    if not records:
        logger.error("No records to plot.")
        return

    # Drop concrete from main figure (it's the Option-A robustness check).
    datasets_main = [d for d in ['yacht', 'energy', 'e2_logp']
                     if any(r['dataset'] == d for r in records)]
    within_pairs = ['he-he', 'orthogonal-orthogonal', 'theory-theory']
    nice_label = {'he-he': 'He-He', 'orthogonal-orthogonal': 'Ortho-Ortho',
                  'theory-theory': 'Theory-Theory (ours)'}
    nice_ds = {'yacht': 'Yacht', 'energy': 'Energy',
               'e2_logp': 'LogP', 'concrete': 'Concrete'}

    color = {'he-he': '#a0a4a9', 'orthogonal-orthogonal': '#9b7fc7',
             'theory-theory': '#1f78b4'}

    # ---------- Figure 1: 2-panel paper figure ----------
    # (a) naive barrier per pair-type per dataset
    # (b) init-time AND trained-time permutation distance side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    width = 0.25
    x_pos = np.arange(len(datasets_main))

    # Load init distances if defenses file exists
    defenses_path = OUT_DIR / 'lmc_defenses.json'
    init_dist_lookup = {}
    if defenses_path.exists():
        with open(defenses_path) as f:
            d_def = json.load(f)
        for r in d_def.get('init_distances', []):
            key = (r['dataset'], r['method'])
            init_dist_lookup.setdefault(key, []).append(r['init_dist'])

    # Panel (a): naive barriers
    ax = axes[0]
    for pi, pair in enumerate(within_pairs):
        vals = []
        for ds in datasets_main:
            ds_recs = [r for r in records
                       if r['dataset'] == ds and r['pair_type'] == pair]
            vals.append(np.median([r['naive_barrier'] for r in ds_recs]) if ds_recs else np.nan)
        offset = (pi - 1) * width
        ax.bar(x_pos + offset, vals, width, color=color[pair],
               label=nice_label[pair], edgecolor='none')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([nice_ds[d] for d in datasets_main], fontsize=9)
    ax.set_ylabel('Naive loss barrier', fontsize=9)
    ax.set_title('(a) Loss barrier (no alignment)', fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7, frameon=False, loc='upper right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Panel (b): init AND trained distance side-by-side per pair-type
    ax = axes[1]
    method_for_pair = {'he-he': 'he', 'theory-theory': 'theory',
                       'orthogonal-orthogonal': 'orthogonal'}
    for pi, pair in enumerate(within_pairs):
        method = method_for_pair[pair]
        init_vals, trained_vals = [], []
        for ds in datasets_main:
            init_list = init_dist_lookup.get((ds, method), [])
            init_vals.append(np.median(init_list) if init_list else np.nan)
            ds_recs = [r for r in records
                       if r['dataset'] == ds and r['pair_type'] == pair]
            trained_vals.append(
                np.median([r['naive_dist'] for r in ds_recs]) if ds_recs else np.nan)
        offset = (pi - 1) * width
        # init: hatched, lighter
        ax.bar(x_pos + offset, init_vals, width * 0.45, color=color[pair],
               alpha=0.45, edgecolor='white',
               label=f'{nice_label[pair]} (init)' if pi == 0 else None)
        # trained: solid
        ax.bar(x_pos + offset + width * 0.5, trained_vals, width * 0.45,
               color=color[pair], edgecolor='none',
               label=f'{nice_label[pair]} (trained)' if pi == 0 else None)
    # Single legend for init/trained convention
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor='gray', alpha=0.45, label='init ($t=0$)'),
        Patch(facecolor='gray', label='trained'),
    ]
    ax.legend(handles=legend_handles, fontsize=7, frameon=False, loc='upper left')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([nice_ds[d] for d in datasets_main], fontsize=9)
    ax.set_ylabel(r'$\|\theta_A - \theta_B\|_F$', fontsize=9)
    ax.set_title('(b) Permutation distance: init vs trained', fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    out_pdf = OUT_DIR / 'fig1_lmc_barriers.pdf'
    fig.savefig(out_pdf, bbox_inches='tight')
    fig.savefig(out_pdf.with_suffix('.png'), dpi=140, bbox_inches='tight')
    plt.close(fig)
    logger.info("Figure 1 → %s", out_pdf)

    # ---------- Figure 1b: alignment-benefit ratio ----------
    # ratio = aligned / naive. Theory-theory ≈ 1 (no benefit). He-He < 1 (helps).
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    width = 0.25
    x_pos = np.arange(len(datasets_main))
    for pi, pair in enumerate(within_pairs):
        ratios = []
        for ds in datasets_main:
            ds_recs = [r for r in records
                       if r['dataset'] == ds and r['pair_type'] == pair]
            if not ds_recs:
                ratios.append(np.nan); continue
            naive = np.median([r['naive_barrier'] for r in ds_recs])
            aligned = np.median([r['aligned_barrier'] for r in ds_recs])
            ratios.append(aligned / naive if naive > 0 else np.nan)
        offset = (pi - 1) * width
        ax.bar(x_pos + offset, ratios, width, color=color[pair],
               label=nice_label[pair], edgecolor='none')
    ax.axhline(y=1.0, color='k', linewidth=0.8, linestyle='--',
               alpha=0.7, label='No benefit')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([nice_ds[d] for d in datasets_main], fontsize=9)
    ax.set_ylabel('Aligned / Naive barrier', fontsize=9)
    ax.set_title('Alignment benefit (lower = more help)', fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7, frameon=False, loc='upper left')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    out_pdf2 = OUT_DIR / 'fig1b_alignment_ratio.pdf'
    fig.savefig(out_pdf2, bbox_inches='tight')
    fig.savefig(out_pdf2.with_suffix('.png'), dpi=140, bbox_inches='tight')
    plt.close(fig)
    logger.info("Figure 1b → %s", out_pdf2)

    # ---------- Table 1 ----------
    rows = []
    all_datasets = sorted(set(r['dataset'] for r in records))
    pair_types = ['he-he', 'theory-theory', 'orthogonal-orthogonal', 'he-theory']
    for ds in all_datasets:
        for pair in pair_types:
            recs = [r for r in records
                    if r['dataset'] == ds and r['pair_type'] == pair]
            if not recs:
                continue
            naive_b = np.array([r['naive_barrier'] for r in recs])
            aligned_b = np.array([r['aligned_barrier'] for r in recs])
            naive_d = np.array([r['naive_dist'] for r in recs])
            aligned_d = np.array([r['aligned_dist'] for r in recs])
            rows.append({
                'dataset': ds, 'pair': pair,
                'n_pairs': len(recs),
                'naive_barrier_med': float(np.median(naive_b)),
                'aligned_barrier_med': float(np.median(aligned_b)),
                'naive_minus_aligned_med': float(np.median(naive_b - aligned_b)),
                'naive_dist_med': float(np.median(naive_d)),
                'aligned_dist_med': float(np.median(aligned_d)),
            })

    with open(OUT_DIR / 'table1_summary.json', 'w') as f:
        json.dump(rows, f, indent=2)

    # Print as a markdown table
    lines = ["| Dataset | Pair | n | Naive | Aligned | Δ | d_naive | d_aligned |",
             "|---------|------|---|-------|---------|---|---------|-----------|"]
    for r in rows:
        lines.append(
            f"| {r['dataset']} | {r['pair']} | {r['n_pairs']} | "
            f"{r['naive_barrier_med']:.4f} | {r['aligned_barrier_med']:.4f} | "
            f"{r['naive_minus_aligned_med']:+.4f} | "
            f"{r['naive_dist_med']:.3f} | {r['aligned_dist_med']:.3f} |"
        )
    table_md = "\n".join(lines)
    print(table_md)
    with open(OUT_DIR / 'table1_summary.md', 'w') as f:
        f.write(table_md + "\n")
    logger.info("Table 1 → %s", OUT_DIR / 'table1_summary.md')


# ============================================================
# CLI
# ============================================================

def main():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)-7s: %(message)s',
        datefmt='%H:%M:%S',
    )
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd', required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--datasets', nargs='*', default=None)
    common.add_argument('--methods', nargs='*', default=None)
    common.add_argument('--seeds', nargs='*', type=int, default=None)
    common.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    common.add_argument('--num-threads', type=int, default=4)

    p_train = sub.add_parser('train', parents=[common])
    p_train.add_argument('--epochs', type=int, default=3000)
    p_train.add_argument('--lr', type=float, default=1e-3)
    p_train.add_argument('--patience', type=int, default=200)
    p_train.add_argument('--log-every', type=int, default=10)
    p_train.add_argument('--force', action='store_true')

    p_an = sub.add_parser('analyze', parents=[common])
    p_an.add_argument('--n-alphas', type=int, default=21)
    p_an.add_argument('--match-iter', type=int, default=20)
    p_an.add_argument('--n-restarts', type=int, default=5)

    sub.add_parser('plot', parents=[common])

    args = parser.parse_args()
    if args.cmd == 'train':
        cmd_train(args)
    elif args.cmd == 'analyze':
        cmd_analyze(args)
    elif args.cmd == 'plot':
        cmd_plot(args)


if __name__ == '__main__':
    main()
