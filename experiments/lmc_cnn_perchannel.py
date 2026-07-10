#!/usr/bin/env python3
"""CIFAR-10 with PER-CHANNEL physics filters (24 = 8 physics × 3 RGB) instead
of channel-averaged (8 grayscale-equivalent).

Tests hypothesis (c) from the discussion: does color information account for
the weakened pre-alignment signal on CIFAR (90% theory/He) compared to MNIST
(46%)?

Architecture: same as lmc_cnn.py CIFAR config, except theory_init uses
24 physics output channels in conv1 (3 RGB × 8 physics filters), with
8 remaining channels as He padding (32 total).
"""

import sys
import time
import json
from pathlib import Path
from itertools import combinations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import _bootstrap  # noqa: F401  (puts this experiments/ dir on sys.path)

from lmc_cnn import (
    SmallCNN_CIFAR, make_physics_filters_3x3,
    he_init, orthogonal_init,
    cached_load,
    state_dict_to_tensors, tensors_to_state_dict,
    apply_perms_cnn, weight_matching_cnn,
    perm_distance, barrier_curve, count_params,
    DATA_SEED, DEFAULT_SEEDS,
)

import logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(levelname)-7s: %(message)s',
                    datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)

OUT_DIR = Path(__file__).resolve().parent / "results" / "lmc"
CKPT_DIR = OUT_DIR / "cnn_checkpoints_cifar10_perchannel"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def theory_init_perchannel(net, seed):
    """Per-channel physics: 24 output channels = 8 physics filters per RGB.
    Specifically:
      out 0..7  : physics filter k (k=0..7) applied ONLY to R channel
      out 8..15 : same physics filter k applied ONLY to G channel
      out 16..23: same physics filter k applied ONLY to B channel
      out 24..31: He-random padding
    """
    rng = np.random.RandomState(int(seed))
    physics = make_physics_filters_3x3()  # (8, 3, 3)
    with torch.no_grad():
        # Conv1: shape (32, 3, 3, 3)
        W1 = np.zeros((32, 3, 3, 3), dtype=np.float32)
        for c_in in range(3):  # R, G, B
            for k in range(8):
                W1[c_in * 8 + k, c_in] = physics[k].astype(np.float32)
                # other input channels stay zero — this neuron only "sees" channel c_in
        # Padding rows 24..31 with He-random
        std_he = float(np.sqrt(2.0 / (3 * 9)))
        W1[24:] = rng.randn(8, 3, 3, 3).astype(np.float32) * std_he
        net.conv1.weight.copy_(torch.from_numpy(W1))
        net.conv1.bias.zero_()

        # Conv2 same as lmc_cnn.py theory_init
        sigma = 0.05
        std_he2 = float(np.sqrt(2.0 / (32 * 9)))
        W2 = (rng.randn(32, 32, 3, 3) * std_he2 * sigma).astype(np.float32)
        for c in range(32):
            W2[c, c, 1, 1] += 1.0
        net.conv2.weight.copy_(torch.from_numpy(W2))
        net.conv2.bias.zero_()

        # FC1, FC2 He
        for fc in [net.fc1, net.fc2]:
            fan_in = fc.weight.shape[1]
            W = (rng.randn(*fc.weight.shape) * np.sqrt(2.0 / fan_in)).astype(np.float32)
            fc.weight.copy_(torch.from_numpy(W))
            fc.bias.zero_()
    return net


def train_one(seed, x_train, y_train, x_test, y_test, epochs, lr, batch_size,
              patience, device):
    torch.manual_seed(seed + 12345)
    net = SmallCNN_CIFAR().to(device)
    theory_init_perchannel(net, seed)

    n = x_train.shape[0]
    rng = np.random.RandomState(DATA_SEED + 9999)
    perm = rng.permutation(n)
    n_val = max(1, int(0.2 * n))
    val_idx, trn_idx = perm[:n_val], perm[n_val:]
    x_trn = torch.from_numpy(x_train[trn_idx]).to(device)
    y_trn = torch.from_numpy(y_train[trn_idx]).to(device)
    x_val = torch.from_numpy(x_train[val_idx]).to(device)
    y_val = torch.from_numpy(y_train[val_idx]).to(device)
    x_tst = torch.from_numpy(x_test).to(device)
    y_tst = torch.from_numpy(y_test).to(device)

    def eval_la(x, y, bs=1024):
        net.eval(); L = 0.0; C = 0; n_ = x.shape[0]
        with torch.no_grad():
            for s in range(0, n_, bs):
                logits = net(x[s:s + bs])
                L += F.cross_entropy(logits, y[s:s + bs], reduction='sum').item()
                C += (logits.argmax(1) == y[s:s + bs]).sum().item()
        return L / n_, C / n_

    init_loss, init_acc = eval_la(x_tst, y_tst)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    g_batch = torch.Generator().manual_seed(seed + 1000)

    best_val = float('inf'); best_epoch = 0; best_state = None
    t0 = time.time(); epochs_done = 0
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        perm_e = torch.randperm(x_trn.shape[0], generator=g_batch)
        for s in range(0, x_trn.shape[0], batch_size):
            idx = perm_e[s:s + batch_size]
            logits = net(x_trn[idx])
            loss = F.cross_entropy(logits, y_trn[idx])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        val_loss, val_acc = eval_la(x_val, y_val)
        test_loss, test_acc = eval_la(x_tst, y_tst)
        history.append({'epoch': epoch, 'val_loss': val_loss, 'val_acc': val_acc,
                        'test_loss': test_loss, 'test_acc': test_acc,
                        'wall_s': time.time() - t0})
        if val_loss < best_val:
            best_val = val_loss; best_epoch = epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in net.state_dict().items()}
        if epoch - best_epoch >= patience:
            break
        epochs_done = epoch

    if best_state is not None:
        net.load_state_dict(best_state); net.to(device)
    final_loss, final_acc = eval_la(x_tst, y_tst)
    return {
        'state_dict_cpu': {k: v.cpu() for k, v in net.state_dict().items()},
        'init_test_loss': init_loss, 'init_test_acc': init_acc,
        'best_val_loss': best_val, 'final_test_loss': final_loss,
        'final_test_acc': final_acc, 'epochs_done': epochs_done,
        'wall_s': time.time() - t0, 'history': history,
        'n_params': count_params(net),
    }


def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    logger.info("Loading cifar10...")
    x_train, y_train, x_test, y_test = cached_load('cifar10')
    logger.info("  train=%s test=%s", x_train.shape, x_test.shape)

    # Train 4 seeds with per-channel theory init
    for seed in DEFAULT_SEEDS:
        ckpt_path = CKPT_DIR / f"cifar10_theory_perch_s{seed}.pt"
        if ckpt_path.exists():
            logger.info("  s%d EXISTS, skip", seed)
            continue
        logger.info("  s%d training (per-channel theory)...", seed)
        r = train_one(seed, x_train, y_train, x_test, y_test,
                      epochs=30, lr=1e-3, batch_size=128, patience=8, device=device)
        torch.save({'state_dict': r.pop('state_dict_cpu'),
                    'metadata': {**{k: v for k, v in r.items() if k != 'history'},
                                 'method': 'theory_perch', 'seed': seed},
                    'history': r['history']}, ckpt_path)
        logger.info("    init_acc=%.3f best_val=%.4f final_test_acc=%.3f ep=%d %.1fs",
                    r['init_test_acc'], r['best_val_loss'], r['final_test_acc'],
                    r['epochs_done'], r['wall_s'])

    # LMC analysis: load 4 perch + 4 he + 4 orthogonal trained nets
    # Use existing lmc_cnn.py he/orthogonal checkpoints (compatible architecture)
    HE_DIR = OUT_DIR / "cnn_checkpoints_cifar10"
    loaded = {}
    for seed in DEFAULT_SEEDS:
        for method, src_dir in [('he', HE_DIR), ('orthogonal', HE_DIR),
                                 ('theory_perch', CKPT_DIR)]:
            if method == 'theory_perch':
                p = src_dir / f"cifar10_theory_perch_s{seed}.pt"
            else:
                p = src_dir / f"cifar10_{method}_s{seed}.pt"
            if not p.exists():
                logger.warning("Missing %s", p); continue
            ckpt = torch.load(p, map_location='cpu', weights_only=False)
            loaded[(method, seed)] = state_dict_to_tensors(ckpt['state_dict'])

    net_eval = SmallCNN_CIFAR().to(device)
    x_eval = torch.from_numpy(x_test); y_eval = torch.from_numpy(y_test)
    records = []
    pair_idx = [0]
    for method in ['he', 'orthogonal', 'theory_perch']:
        avail = [s for s in DEFAULT_SEEDS if (method, s) in loaded]
        for sA, sB in combinations(avail, 2):
            rng = np.random.RandomState(42 + pair_idx[0]); pair_idx[0] += 1
            tA = loaded[(method, sA)]; tB = loaded[(method, sB)]
            nb, nc, na, alphas = barrier_curve(net_eval, tA, tB, x_eval, y_eval,
                                               n_alphas=21, device=device)
            nd, _ = perm_distance(tA, tB)
            perms = weight_matching_cnn(tA, tB, 'cifar10', n_iter=20, n_restarts=5, rng=rng)
            tB_a = apply_perms_cnn(tB, perms, 'cifar10')
            ab, ac, aa, _ = barrier_curve(net_eval, tA, tB_a, x_eval, y_eval,
                                           n_alphas=21, device=device)
            ad, _ = perm_distance(tA, tB_a)
            id_opt = all(np.array_equal(perms[k], np.arange(len(perms[k]))) for k in perms)
            records.append({
                'pair_type': f"{method}-{method}",
                'method_A': method, 'seed_A': sA,
                'method_B': method, 'seed_B': sB,
                'naive_barrier': nb, 'aligned_barrier': ab,
                'naive_dist': nd, 'aligned_dist': ad, 'identity_optimal': id_opt,
            })
            logger.info("  %s s%d-s%d  nb=%.4f ab=%.4f d_n=%.2f id=%s",
                        method, sA, sB, nb, ab, nd, id_opt)

    out = OUT_DIR / 'cnn_lmc_cifar10_perch.json'
    with open(out, 'w') as f:
        json.dump(records, f, indent=2, default=str)
    logger.info("Saved %d → %s", len(records), out)

    # Summary
    print(f"\n=== LMC ({{cifar10_perch}}, median over 6 within-scheme pairs) ===")
    print("Pair             | n  | naive_bar | align_bar | d_naive | d_align | id_opt")
    for method in ['he', 'orthogonal', 'theory_perch']:
        recs = [r for r in records if r['pair_type'] == f"{method}-{method}"]
        if not recs: continue
        nb = np.median([r['naive_barrier'] for r in recs])
        ab = np.median([r['aligned_barrier'] for r in recs])
        nd = np.median([r['naive_dist'] for r in recs])
        ad = np.median([r['aligned_dist'] for r in recs])
        id_c = sum(r['identity_optimal'] for r in recs)
        print(f"{method:16s} | {len(recs):2d} | {nb:9.4f} | {ab:9.4f} | {nd:7.2f} | {ad:7.2f} | {id_c}/{len(recs)}")


if __name__ == '__main__':
    main()
