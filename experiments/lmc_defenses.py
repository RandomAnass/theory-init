#!/usr/bin/env python3
"""Control experiments for the LMC pre-alignment study.

1) Init-time pairwise distance per scheme: the "did they start close?" check
   — quantifies how much of the small final distance is already present at
   initialisation.
2) Scrambled-physics control on Yacht: shuffle the physics-row mapping per
   seed and rerun. Tests whether weight matching (LSAP) recovers a non-
   identity permutation when the canonical placement is broken.

Loads the 48 trained checkpoints and re-runs the same init function to
recover the t=0 weights. No retraining.
"""

import json
import logging
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

SCRIPT_DIR = Path(__file__).resolve().parent

import _bootstrap  # noqa: F401  (puts ../src and this dir on sys.path)
from model import ReLUNet
import initializers
from run_benchmarks import THEORY_INIT_FUNCS

from lmc_experiment import (
    DATA_SEED, ARCH_HIDDEN, DEFAULT_SEEDS, METHODS,
    OUT_DIR, CKPT_DIR,
    load_dataset, get_data_split, build_net,
    state_dict_to_weights, weights_to_state_dict,
    apply_perms, weight_matching,
    perm_distance, barrier_curve,
)

logger = logging.getLogger(__name__)


def init_weights(method, dataset, init_seed, x_train, y_train, device):
    """Re-initialise the same net at t=0 (deterministic given seed)."""
    d_in = x_train.shape[1]
    arch = [d_in] + ARCH_HIDDEN + [1]
    net = build_net(method, dataset, arch, init_seed,
                    x_train.cpu().numpy(), y_train.cpu().numpy(), device)
    sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    return state_dict_to_weights(sd), arch


def cmd_init_distance(datasets, methods, seeds, device):
    """Compute t=0 pairwise distance per scheme; return list of records."""
    records = []
    for dataset in datasets:
        data, x_train_t, y_train_t, x_test_t, y_test_t = get_data_split(
            dataset, device)
        for method in methods:
            inits = {}
            for seed in seeds:
                w, arch = init_weights(method, dataset, seed,
                                       x_train_t, y_train_t, device)
                inits[seed] = w
            # within-scheme pairs
            for s_A, s_B in combinations(seeds, 2):
                d, _ = perm_distance(inits[s_A], inits[s_B])
                records.append({
                    'dataset': dataset, 'method': method,
                    'seed_A': s_A, 'seed_B': s_B,
                    'init_dist': float(d),
                })
                logger.info("  init  %s/%s s%d-s%d  d_init=%.3f",
                            dataset, method, s_A, s_B, d)
    return records


def scramble_physics_layer(weights, n_physics_rows, rng):
    """Randomly permute the first n_physics_rows of the layer-1 weight matrix.
    This breaks the canonical 'physics neuron i lives at index i' assignment.
    Returns scrambled weights (a NEW list)."""
    perm = rng.permutation(n_physics_rows)
    out = [(W.copy(), b.copy()) for W, b in weights]
    W1, b1 = out[0]
    # Permute the first n_physics_rows of layer-0 (physics neurons)
    full = np.arange(W1.shape[0])
    full[:n_physics_rows] = perm
    W1[:] = W1[full, :]
    b1[:] = b1[full]
    out[0] = (W1, b1)
    # Stage-2 effect propagates: in I+Δ middle layers, the row that USED to be
    # at index i is now at index full[i]. To keep the function unchanged, the
    # ROW permutation of layer-0 must be ABSORBED by a COL permutation of
    # layer-1. We don't absorb — we want to study what happens to a non-canonical
    # placement to verify LSAP can recover.
    return out, full


def cmd_scramble(datasets, device, n_pairs=4):
    """For one dataset, take theory s0 and theory s1; scramble physics rows of s1's
    layer 1; check that LSAP recovers a non-identity permutation."""
    records = []
    for dataset in datasets:
        data, x_train_t, y_train_t, x_test_t, y_test_t = get_data_split(
            dataset, device)
        d_in = x_train_t.shape[1]
        arch = [d_in] + ARCH_HIDDEN + [1]
        # Determine n_physics_rows from theory init shape: count nonzero rows
        # in W1 of theory init at seed 0.
        w0, _ = init_weights('theory', dataset, 0,
                             x_train_t, y_train_t, device)
        # Pick n_physics rows = number of rows whose squared norm exceeds threshold;
        # for deterministic theory inits, physics rows have much larger norms.
        row_norms = np.sqrt((w0[0][0] ** 2).sum(axis=1))
        # Heuristic: physics rows have norm > 1; padded rows have norm < 0.05
        n_physics = int(np.sum(row_norms > 0.5 * np.median(row_norms)))
        if n_physics < 2:
            n_physics = min(8, w0[0][0].shape[0] // 4)
        logger.info("  %s: n_physics_rows = %d (top 2 row norms: %.3f, %.3f)",
                    dataset, n_physics, *sorted(row_norms, reverse=True)[:2])

        rng = np.random.RandomState(0)
        ckpt_pairs = list(combinations(DEFAULT_SEEDS, 2))[:n_pairs]
        for s_A, s_B in ckpt_pairs:
            # Load TRAINED checkpoints
            cA = torch.load(CKPT_DIR / f"{dataset}_theory_s{s_A}.pt",
                            map_location='cpu', weights_only=False)
            cB = torch.load(CKPT_DIR / f"{dataset}_theory_s{s_B}.pt",
                            map_location='cpu', weights_only=False)
            wA = state_dict_to_weights(cA['state_dict'])
            wB = state_dict_to_weights(cB['state_dict'])

            # Baseline: distance + Hungarian-perm distance from B to A
            d_baseline, _ = perm_distance(wA, wB)
            perms_baseline = weight_matching(wA, wB, n_iter=20, n_restarts=5,
                                             rng=np.random.RandomState(123))
            wB_aligned = apply_perms(wB, perms_baseline)
            d_baseline_aligned, _ = perm_distance(wA, wB_aligned)
            id_match_baseline = all(np.array_equal(p, np.arange(len(p)))
                                    for p in perms_baseline)

            # Scramble: permute first n_physics rows of B's layer 0
            wB_scrambled, scramble_perm = scramble_physics_layer(
                wB, n_physics, np.random.RandomState(2024 + s_A * 7 + s_B))
            d_scrambled, _ = perm_distance(wA, wB_scrambled)
            # Run weight matching: should recover the inverse of scramble
            perms_recovery = weight_matching(wA, wB_scrambled, n_iter=20,
                                             n_restarts=5,
                                             rng=np.random.RandomState(124))
            wB_recovered = apply_perms(wB_scrambled, perms_recovery)
            d_recovered, _ = perm_distance(wA, wB_recovered)
            id_match_recovery = all(np.array_equal(p, np.arange(len(p)))
                                    for p in perms_recovery)

            records.append({
                'dataset': dataset,
                'pair': f"theory_s{s_A}-s{s_B}",
                'n_physics': n_physics,
                'd_baseline': float(d_baseline),
                'd_baseline_aligned': float(d_baseline_aligned),
                'baseline_perm_is_identity': bool(id_match_baseline),
                'd_scrambled': float(d_scrambled),
                'd_recovered': float(d_recovered),
                'recovery_perm_is_identity': bool(id_match_recovery),
            })
            logger.info(
                "  %s/%s baseline d=%.3f→%.3f (id=%s); scrambled d=%.3f→%.3f (id=%s)",
                dataset, f's{s_A}-s{s_B}',
                d_baseline, d_baseline_aligned, id_match_baseline,
                d_scrambled, d_recovered, id_match_recovery,
            )
    return records


def main():
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)-7s: %(message)s',
                        datefmt='%H:%M:%S')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    datasets = ['yacht', 'energy', 'e2_logp', 'concrete']
    methods = ['he', 'theory', 'orthogonal']

    logger.info("=" * 60)
    logger.info("Phase 1: Init-time pairwise distance")
    logger.info("=" * 60)
    init_records = cmd_init_distance(datasets, methods, DEFAULT_SEEDS, device)

    logger.info("=" * 60)
    logger.info("Phase 2: Scrambled-physics ablation (theory pairs)")
    logger.info("=" * 60)
    scramble_records = cmd_scramble(['yacht', 'energy', 'e2_logp'], device,
                                    n_pairs=4)

    out = {
        'init_distances': init_records,
        'scramble_ablation': scramble_records,
    }
    out_path = OUT_DIR / 'lmc_defenses.json'
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    logger.info("Saved → %s", out_path)

    # Summary
    print("\n=== Init-time distance (median over 6 within-scheme pairs) ===")
    for ds in datasets:
        for m in methods:
            ds_recs = [r for r in init_records
                       if r['dataset'] == ds and r['method'] == m]
            if ds_recs:
                med = np.median([r['init_dist'] for r in ds_recs])
                print(f"  {ds:10s} {m:10s}  d_init = {med:.3f}")
        print()

    print("=== Scrambled-physics ablation ===")
    for r in scramble_records:
        print(
            f"  {r['dataset']:10s} {r['pair']}  baseline d={r['d_baseline']:.3f}→{r['d_baseline_aligned']:.3f} "
            f"(id={r['baseline_perm_is_identity']}); scrambled d={r['d_scrambled']:.3f}→{r['d_recovered']:.3f} "
            f"(id={r['recovery_perm_is_identity']})"
        )


if __name__ == '__main__':
    main()
