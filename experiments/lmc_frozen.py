#!/usr/bin/env python3
"""Frozen-theory comparison: does SGD preserve the canonical placement?

Train 4 theory-init nets on Yacht with the FIRST LAYER FROZEN
(weights+bias have requires_grad=False), and compare LMC metrics against
the standard (trainable) theory pairs from the main run.

If the unfrozen theory pairs also produce identity-Hungarian-optimal
alignment, that supports the view that the canonical placement is
preserved by training dynamics, not only by the static layer-1
construction. The frozen variant is the trivial baseline where layer 1
is bit-identical across seeds and only layers 2..L differ.
"""

import json
import logging
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent

import _bootstrap  # noqa: F401  (puts ../src and this dir on sys.path)
from model import ReLUNet
from run_benchmarks import THEORY_INIT_FUNCS

from lmc_experiment import (
    DATA_SEED, ARCH_HIDDEN, DEFAULT_SEEDS,
    OUT_DIR, CKPT_DIR,
    get_data_split, state_dict_to_weights,
    apply_perms, weight_matching, perm_distance, barrier_curve,
)

logger = logging.getLogger(__name__)
FROZEN_DIR = OUT_DIR / 'ablations' / 'checkpoints_frozen'
FROZEN_DIR.mkdir(parents=True, exist_ok=True)


def train_frozen_theory_yacht(seed, x_train, y_train, x_test, y_test, device):
    d_in = x_train.shape[1]
    arch = [d_in] + ARCH_HIDDEN + [1]
    init_fn = THEORY_INIT_FUNCS['yacht']
    weights = init_fn(arch, seed=seed)
    net = ReLUNet(arch, weights).to(device)
    init_sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}

    # Freeze layer 0 (first weight + bias)
    params = list(net.parameters())
    params[0].requires_grad_(False)  # W_0
    params[1].requires_grad_(False)  # b_0

    n = x_train.shape[0]
    gen_split = torch.Generator().manual_seed(DATA_SEED + 9999)
    perm = torch.randperm(n, generator=gen_split)
    n_val = max(1, int(0.2 * n))
    val_idx, trn_idx = perm[:n_val], perm[n_val:]
    x_trn = x_train[trn_idx].to(device); y_trn = y_train[trn_idx].to(device)
    x_val = x_train[val_idx].to(device); y_val = y_train[val_idx].to(device)
    x_tst = x_test.to(device); y_tst = y_test.to(device)

    net.eval()
    with torch.no_grad():
        init_mse = float(F.mse_loss(net(x_tst), y_tst))

    trainable = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=1e-3)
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
    return {
        'state_dict': {k: v.cpu() for k, v in net.state_dict().items()},
        'init_state_dict': init_sd, 'arch': arch,
        'init_mse': init_mse, 'best_val_mse': best_val, 'final_mse': final_mse,
        'epochs': epoch, 'wall_s': time.time() - t0,
    }


def main():
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)-7s: %(message)s',
                        datefmt='%H:%M:%S')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)

    data, x_train_t, y_train_t, x_test_t, y_test_t = get_data_split(
        'yacht', device)
    logger.info("Training 4 frozen-theory nets on Yacht (first layer frozen)")
    ckpts = {}
    for seed in DEFAULT_SEEDS:
        out = train_frozen_theory_yacht(seed, x_train_t, y_train_t,
                                        x_test_t, y_test_t, device)
        path = FROZEN_DIR / f"yacht_theory_frozen_s{seed}.pt"
        torch.save(out, path)
        ckpts[seed] = state_dict_to_weights(out['state_dict'])
        ckpts[(seed, 'init')] = state_dict_to_weights(out['init_state_dict'])
        logger.info("  s%d  init_mse=%.4f  best_val=%.4f  final=%.4f  ep=%d  %.1fs",
                    seed, out['init_mse'], out['best_val_mse'],
                    out['final_mse'], out['epochs'], out['wall_s'])

    # LMC analysis on frozen-theory pairs
    arch = [x_test_t.shape[1]] + ARCH_HIDDEN + [1]
    net_eval = ReLUNet(arch).to(device)
    records = []
    for s_A, s_B in combinations(DEFAULT_SEEDS, 2):
        wA, wB = ckpts[s_A], ckpts[s_B]
        wAi, wBi = ckpts[(s_A, 'init')], ckpts[(s_B, 'init')]
        d_init, _ = perm_distance(wAi, wBi)
        d_naive, _ = perm_distance(wA, wB)
        bn, _, _ = barrier_curve(net_eval, wA, wB, x_test_t, y_test_t,
                                 n_alphas=21, device=device)
        rng = np.random.RandomState(42 + s_A * 7 + s_B)
        perms = weight_matching(wA, wB, n_iter=20, n_restarts=5, rng=rng)
        wB_aligned = apply_perms(wB, perms)
        ba, _, _ = barrier_curve(net_eval, wA, wB_aligned, x_test_t, y_test_t,
                                 n_alphas=21, device=device)
        d_aligned, _ = perm_distance(wA, wB_aligned)
        id_match = all(np.array_equal(p, np.arange(len(p))) for p in perms)
        records.append({
            'method': 'theory_frozen', 'dataset': 'yacht',
            's_A': s_A, 's_B': s_B,
            'd_init': float(d_init), 'd_naive': float(d_naive),
            'd_aligned': float(d_aligned),
            'barrier_naive': float(bn), 'barrier_aligned': float(ba),
            'identity_optimal': bool(id_match),
        })
        logger.info("  frozen s%d-s%d  d_init=%.2f→%.2f  bar=%.3f→%.3f  id=%s",
                    s_A, s_B, d_init, d_naive, bn, ba, id_match)

    # Cross: theory_frozen vs trainable theory
    logger.info("Cross: theory_frozen vs theory (trainable)")
    for s_A in DEFAULT_SEEDS:
        for s_B in DEFAULT_SEEDS:
            try:
                cT = torch.load(CKPT_DIR / f"yacht_theory_s{s_B}.pt",
                                map_location='cpu', weights_only=False)
            except FileNotFoundError:
                continue
            wT = state_dict_to_weights(cT['state_dict'])
            wF = ckpts[s_A]
            d_naive, _ = perm_distance(wF, wT)
            bn, _, _ = barrier_curve(net_eval, wF, wT, x_test_t, y_test_t,
                                     n_alphas=21, device=device)
            records.append({
                'method': 'theory_frozen-vs-theory', 'dataset': 'yacht',
                's_A': s_A, 's_B': s_B,
                'd_naive': float(d_naive), 'barrier_naive': float(bn),
            })

    out = {
        'frozen_theory_pairs': [r for r in records if r['method'] == 'theory_frozen'],
        'cross_pairs': [r for r in records if r['method'] == 'theory_frozen-vs-theory'],
    }
    out_path = OUT_DIR / 'ablations' / 'lmc_frozen.json'
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    logger.info("Saved → %s", out_path)

    # Summary
    print("\n=== FROZEN-THEORY pairs (Yacht, 6 within-scheme pairs) ===")
    f = out['frozen_theory_pairs']
    print(f"  median d_init     = {np.median([r['d_init'] for r in f]):.3f}")
    print(f"  median d_naive    = {np.median([r['d_naive'] for r in f]):.3f}")
    print(f"  median d_aligned  = {np.median([r['d_aligned'] for r in f]):.3f}")
    print(f"  median bar_naive  = {np.median([r['barrier_naive'] for r in f]):.4f}")
    print(f"  median bar_aligned= {np.median([r['barrier_aligned'] for r in f]):.4f}")
    print(f"  identity-opt count= {sum(r['identity_optimal'] for r in f)}/{len(f)}")
    print()
    print("=== CROSS theory_frozen-vs-theory_trainable (16 pairs) ===")
    c = out['cross_pairs']
    if c:
        print(f"  median d_naive   = {np.median([r['d_naive'] for r in c]):.3f}")
        print(f"  median bar_naive = {np.median([r['barrier_naive'] for r in c]):.4f}")


if __name__ == '__main__':
    main()
