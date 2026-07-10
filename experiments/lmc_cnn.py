#!/usr/bin/env python3
"""LMC on small CNNs (MNIST + CIFAR-10).

A single script for both datasets via ``--dataset {mnist,cifar10}``. Trains a
small 2-conv + 2-FC network with Adam on an 80/20 train/val split, logs
per-epoch learning curves, and computes naive + Git-Re-Basin-aligned barriers
via the ``analyze`` subcommand. Theory-init applies physics-derived edge/blob
filters to the first conv kernel (CIFAR uses per-channel physics filters for
the 3 RGB inputs).

Usage:
  python lmc_cnn.py train --dataset mnist --device cuda:0
  python lmc_cnn.py train --dataset cifar10 --device cuda:0
  python lmc_cnn.py analyze --dataset cifar10 --device cuda:0
"""

import argparse
import json
import logging
import os
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from scipy.optimize import linear_sum_assignment

logger = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "results" / "lmc"
CKPT_DIR_MNIST = OUT_DIR / "cnn_checkpoints_mnist"
CKPT_DIR_CIFAR = OUT_DIR / "cnn_checkpoints_cifar10"
DATA_CACHE = SCRIPT_DIR / "data" / "vision_datasets"
for d in [OUT_DIR, CKPT_DIR_MNIST, CKPT_DIR_CIFAR, DATA_CACHE]:
    d.mkdir(parents=True, exist_ok=True)

DATA_SEED = 999
DEFAULT_SEEDS = [0, 1, 2, 3]
METHODS = ['he', 'theory', 'orthogonal']
N_PHYSICS = 8


# ============================================================
# Architectures
# ============================================================

class SmallCNN_MNIST(nn.Module):
    """Conv(1→16,3) -> Pool -> Conv(16→16,3) -> Pool -> FC(784→64) -> FC(64→10)."""
    def __init__(self, n_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 16, 3, padding=1)
        self.fc1 = nn.Linear(16 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, n_classes)
        self.in_channels = 1
        self.fc1_in_channels = 16
        self.spatial = 7

    def forward(self, x):
        x = F.relu(self.conv1(x)); x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x)); x = F.max_pool2d(x, 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class SmallCNN_CIFAR(nn.Module):
    """Conv(3→32,3) -> Pool -> Conv(32→32,3) -> Pool -> FC(32*8*8→128) -> FC(128→10)."""
    def __init__(self, n_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, n_classes)
        self.in_channels = 3
        self.fc1_in_channels = 32
        self.spatial = 8

    def forward(self, x):
        x = F.relu(self.conv1(x)); x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x)); x = F.max_pool2d(x, 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def make_net(dataset):
    return SmallCNN_MNIST() if dataset == 'mnist' else SmallCNN_CIFAR()


def count_params(net):
    return sum(p.numel() for p in net.parameters())


# ============================================================
# Physics filters (8 hand-crafted edge detectors, 3x3)
# ============================================================

def make_physics_filters_3x3():
    K = []
    K.append(np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64))   # Sobel-X
    K.append(np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64))   # Sobel-Y
    K.append(np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float64))  # Laplacian
    g = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64) / 16.0
    K.append(g - g.mean())                                                        # zero-mean Gaussian
    K.append(np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float64))   # DoG-vert
    K.append(np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float64))   # DoG-horiz
    K.append(np.array([[0, -1, -1], [1, 0, -1], [1, 1, 0]], dtype=np.float64))   # diag +45
    K.append(np.array([[-1, -1, 0], [-1, 0, 1], [0, 1, 1]], dtype=np.float64))   # diag -45
    K = np.stack(K, axis=0)
    target = np.sqrt(2.0 / 9.0)
    norms = np.sqrt((K ** 2).sum(axis=(1, 2)))
    return K * (target / norms)[:, None, None]  # (8, 3, 3)


# ============================================================
# Initializers
# ============================================================

def he_init(net, seed):
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, nn.Conv2d):
                fan_in = m.in_channels * m.kernel_size[0] * m.kernel_size[1]
                std = (2.0 / fan_in) ** 0.5
                w = torch.empty(m.weight.shape).normal_(0, std, generator=g)
                m.weight.copy_(w.to(m.weight.device))
                if m.bias is not None: m.bias.zero_()
            elif isinstance(m, nn.Linear):
                fan_in = m.in_features
                std = (2.0 / fan_in) ** 0.5
                w = torch.empty(m.weight.shape).normal_(0, std, generator=g)
                m.weight.copy_(w.to(m.weight.device))
                if m.bias is not None: m.bias.zero_()
    return net


def orthogonal_init(net, seed):
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, nn.Linear):
                W = torch.empty(m.weight.shape).normal_(0, 1, generator=g)
                if W.shape[0] >= W.shape[1]:
                    Q, _ = torch.linalg.qr(W); out = Q[:W.shape[0], :W.shape[1]]
                else:
                    Q, _ = torch.linalg.qr(W.T); out = Q[:W.shape[1], :W.shape[0]].T
                out = out * ((2.0 / m.in_features) ** 0.5)
                m.weight.copy_(out.to(m.weight.device))
                if m.bias is not None: m.bias.zero_()
            elif isinstance(m, nn.Conv2d):
                fo, fi, kh, kw = m.weight.shape
                flat = torch.empty(fo, fi * kh * kw).normal_(0, 1, generator=g)
                if flat.shape[0] >= flat.shape[1]:
                    Q, _ = torch.linalg.qr(flat); Q = Q[:fo, :fi * kh * kw]
                else:
                    Q_t, _ = torch.linalg.qr(flat.T); Q = Q_t[:fi * kh * kw, :fo].T
                W = Q.view(fo, fi, kh, kw) * ((2.0 / (fi * kh * kw)) ** 0.5)
                m.weight.copy_(W.to(m.weight.device))
                if m.bias is not None: m.bias.zero_()
    return net


def theory_init(net, seed, dataset):
    """Theory init: physics filters in conv1, identity-plus-noise channel
    structure in conv2, He on FC layers (non-square)."""
    rng = np.random.RandomState(int(seed))
    in_ch = net.in_channels
    out_ch_c1 = 16 if dataset == 'mnist' else 32
    out_ch_c2 = 16 if dataset == 'mnist' else 32
    physics = make_physics_filters_3x3()  # (8, 3, 3)
    with torch.no_grad():
        # Conv1: first N_PHYSICS output channels = physics filter (averaged across input channels)
        W1 = np.zeros((out_ch_c1, in_ch, 3, 3), dtype=np.float32)
        for k in range(N_PHYSICS):
            for c in range(in_ch):
                W1[k, c] = physics[k].astype(np.float32) / max(1, in_ch)
        # Remaining out channels: small He random
        std_he1 = float(np.sqrt(2.0 / (in_ch * 9)))
        rest = out_ch_c1 - N_PHYSICS
        if rest > 0:
            W1[N_PHYSICS:] = rng.randn(rest, in_ch, 3, 3).astype(np.float32) * std_he1
        net.conv1.weight.copy_(torch.from_numpy(W1))
        net.conv1.bias.zero_()

        # Conv2: square (out=in), identity-plus-noise on channel dimension
        sigma = 0.05
        std_he2 = float(np.sqrt(2.0 / (out_ch_c1 * 9)))
        W2 = (rng.randn(out_ch_c2, out_ch_c1, 3, 3) * std_he2 * sigma).astype(np.float32)
        for c in range(min(out_ch_c1, out_ch_c2)):
            W2[c, c, 1, 1] += 1.0  # center-impulse identity
        net.conv2.weight.copy_(torch.from_numpy(W2))
        net.conv2.bias.zero_()

        # FC1, FC2: He init (non-square)
        for fc in [net.fc1, net.fc2]:
            fan_in = fc.weight.shape[1]
            W = (rng.randn(*fc.weight.shape) * np.sqrt(2.0 / fan_in)).astype(np.float32)
            fc.weight.copy_(torch.from_numpy(W))
            fc.bias.zero_()
    return net


# ============================================================
# Data
# ============================================================

def load_dataset(name):
    """Returns (x_train, y_train, x_test, y_test) numpy arrays.

    MNIST: shape (N, 1, 28, 28), normalized via train mean/std.
    CIFAR-10: shape (N, 3, 32, 32), normalized via train per-channel mean/std.
    """
    if name == 'mnist':
        train_ds = torchvision.datasets.MNIST(
            root=str(DATA_CACHE), train=True, download=True,
            transform=T.ToTensor())
        test_ds = torchvision.datasets.MNIST(
            root=str(DATA_CACHE), train=False, download=True,
            transform=T.ToTensor())
    elif name == 'cifar10':
        train_ds = torchvision.datasets.CIFAR10(
            root=str(DATA_CACHE), train=True, download=True,
            transform=T.ToTensor())
        test_ds = torchvision.datasets.CIFAR10(
            root=str(DATA_CACHE), train=False, download=True,
            transform=T.ToTensor())
    else:
        raise ValueError(name)

    x_train = torch.stack([train_ds[i][0] for i in range(len(train_ds))]).numpy()
    y_train = np.array([train_ds[i][1] for i in range(len(train_ds))], dtype=np.int64)
    x_test = torch.stack([test_ds[i][0] for i in range(len(test_ds))]).numpy()
    y_test = np.array([test_ds[i][1] for i in range(len(test_ds))], dtype=np.int64)

    # Normalize: per-channel mean/std on train set
    mean = x_train.mean(axis=(0, 2, 3), keepdims=True)
    std = x_train.std(axis=(0, 2, 3), keepdims=True) + 1e-7
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std
    return x_train.astype(np.float32), y_train, x_test.astype(np.float32), y_test


def cached_load(name):
    """Load and cache dataset numpy arrays at DATA_CACHE/<name>_norm.npz."""
    cache = DATA_CACHE / f"{name}_norm.npz"
    if cache.exists():
        d = np.load(cache)
        return d['x_train'], d['y_train'], d['x_test'], d['y_test']
    xt, yt, xs, ys = load_dataset(name)
    np.savez(cache, x_train=xt, y_train=yt, x_test=xs, y_test=ys)
    return xt, yt, xs, ys


# ============================================================
# Training (with per-epoch learning curves)
# ============================================================

def train_one(method, seed, dataset, x_train, y_train, x_test, y_test,
              epochs, lr, batch_size, patience, log_every, device):
    torch.manual_seed(seed + 12345)

    net = make_net(dataset).to(device)
    if method == 'he':
        he_init(net, seed)
    elif method == 'theory':
        theory_init(net, seed, dataset)
    elif method == 'orthogonal':
        orthogonal_init(net, seed)

    # 80/20 train/val split (deterministic via DATA_SEED)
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

    def eval_loss_acc(x, y, bs=1024):
        net.eval()
        L = 0.0; C = 0
        n_ = x.shape[0]
        with torch.no_grad():
            for s in range(0, n_, bs):
                logits = net(x[s:s + bs])
                L += F.cross_entropy(logits, y[s:s + bs], reduction='sum').item()
                C += (logits.argmax(1) == y[s:s + bs]).sum().item()
        return L / n_, C / n_

    init_test_loss, init_test_acc = eval_loss_acc(x_tst, y_tst)
    init_train_loss, init_train_acc = eval_loss_acc(x_trn, y_trn)

    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    g_batch = torch.Generator().manual_seed(seed + 1000)

    history = []
    best_val = float('inf'); best_epoch = 0; best_state = None
    t0 = time.time()
    epochs_done = 0
    for epoch in range(1, epochs + 1):
        net.train()
        perm_e = torch.randperm(x_trn.shape[0], generator=g_batch)
        train_loss_sum = 0.0; n_seen = 0
        for s in range(0, x_trn.shape[0], batch_size):
            idx = perm_e[s:s + batch_size]
            logits = net(x_trn[idx])
            loss = F.cross_entropy(logits, y_trn[idx])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            train_loss_sum += loss.item() * idx.shape[0]
            n_seen += idx.shape[0]
        train_loss_running = train_loss_sum / max(1, n_seen)

        if epoch % log_every == 0 or epoch == epochs:
            val_loss, val_acc = eval_loss_acc(x_val, y_val)
            test_loss, test_acc = eval_loss_acc(x_tst, y_tst)
            train_loss, train_acc = eval_loss_acc(x_trn, y_trn)
            history.append({
                'epoch': epoch,
                'train_loss': train_loss, 'train_acc': train_acc,
                'val_loss': val_loss, 'val_acc': val_acc,
                'test_loss': test_loss, 'test_acc': test_acc,
                'wall_s': time.time() - t0,
            })
            if val_loss < best_val:
                best_val = val_loss; best_epoch = epoch
                best_state = {k: v.detach().cpu().clone()
                              for k, v in net.state_dict().items()}
            if epoch - best_epoch >= patience:
                logger.info("    early stop at ep %d (best ep %d val=%.4f)",
                            epoch, best_epoch, best_val)
                epochs_done = epoch
                break
        epochs_done = epoch

    if best_state is not None:
        net.load_state_dict(best_state); net.to(device)
    final_test_loss, final_test_acc = eval_loss_acc(x_tst, y_tst)

    return {
        'state_dict_cpu': {k: v.cpu() for k, v in net.state_dict().items()},
        'init_test_loss': init_test_loss, 'init_test_acc': init_test_acc,
        'init_train_loss': init_train_loss, 'init_train_acc': init_train_acc,
        'best_val_loss': best_val, 'best_val_epoch': best_epoch,
        'final_test_loss': final_test_loss, 'final_test_acc': final_test_acc,
        'epochs_done': epochs_done, 'wall_s': time.time() - t0,
        'history': history,
        'n_params': count_params(net),
    }


def cmd_train(args):
    device = torch.device(args.device)
    methods = args.methods or METHODS
    seeds = args.seeds or DEFAULT_SEEDS
    dataset = args.dataset
    ckpt_dir = CKPT_DIR_MNIST if dataset == 'mnist' else CKPT_DIR_CIFAR

    logger.info("Loading %s...", dataset)
    x_train, y_train, x_test, y_test = cached_load(dataset)
    logger.info("  train=%s test=%s", x_train.shape, x_test.shape)

    n_total = len(methods) * len(seeds)
    n_done = 0
    summary = []
    for method in methods:
        for seed in seeds:
            ckpt_path = ckpt_dir / f"{dataset}_{method}_s{seed}.pt"
            if ckpt_path.exists() and not args.force:
                logger.info("  [%d/%d] %s/s%d EXISTS, skip", n_done + 1, n_total, method, seed)
                n_done += 1; continue
            logger.info("  [%d/%d] %s/s%d training...", n_done + 1, n_total, method, seed)
            r = train_one(method, seed, dataset,
                          x_train, y_train, x_test, y_test,
                          epochs=args.epochs, lr=args.lr,
                          batch_size=args.batch_size, patience=args.patience,
                          log_every=args.log_every, device=device)
            torch.save({
                'state_dict': r.pop('state_dict_cpu'),
                'metadata': {
                    'method': method, 'seed': seed, 'dataset': dataset,
                    'data_seed': DATA_SEED,
                    **{k: v for k, v in r.items() if k != 'history'},
                },
                'history': r['history'],
            }, ckpt_path)
            logger.info("    init_acc=%.3f best_val=%.4f final_test_acc=%.3f ep=%d %.1fs",
                        r['init_test_acc'], r['best_val_loss'],
                        r['final_test_acc'], r['epochs_done'], r['wall_s'])
            summary.append({'method': method, 'seed': seed,
                            **{k: v for k, v in r.items() if k != 'history'},
                            'history': r['history']})
            n_done += 1

    out = OUT_DIR / f"cnn_train_summary_{dataset}.json"
    with open(out, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("Saved → %s", out)


# ============================================================
# LMC analysis (re-uses v1 logic; both arches share permutation structure)
# ============================================================

def state_dict_to_tensors(sd):
    return {k: v.cpu().numpy().astype(np.float64) for k, v in sd.items()}

def tensors_to_state_dict(t, ref_sd):
    return {k: torch.from_numpy(np.asarray(v)).to(ref_sd[k].dtype) for k, v in t.items()}


def apply_perms_cnn(t, perms, dataset):
    out = {k: v.copy() for k, v in t.items()}
    P_c1 = perms['P_c1']; P_c2 = perms['P_c2']; P_f1 = perms['P_f1']
    fc1_in_ch = 16 if dataset == 'mnist' else 32
    spatial = 7 if dataset == 'mnist' else 8
    n_per = spatial * spatial

    out['conv1.weight'] = out['conv1.weight'][P_c1]
    out['conv1.bias'] = out['conv1.bias'][P_c1]
    out['conv2.weight'] = out['conv2.weight'][:, P_c1]
    out['conv2.weight'] = out['conv2.weight'][P_c2]
    out['conv2.bias'] = out['conv2.bias'][P_c2]
    Wfc1 = out['fc1.weight']
    n_out, n_in = Wfc1.shape
    Wfc1 = Wfc1.reshape(n_out, fc1_in_ch, n_per)[:, P_c2, :].reshape(n_out, n_in)
    Wfc1 = Wfc1[P_f1]
    out['fc1.weight'] = Wfc1
    out['fc1.bias'] = out['fc1.bias'][P_f1]
    out['fc2.weight'] = out['fc2.weight'][:, P_f1]
    return out


def _wm_total_cost(tA, tB, perms, dataset):
    bP = apply_perms_cnn(tB, perms, dataset)
    return float(sum(np.sum(tA[k] * bP[k]) for k in tA))


def _build_cost_layer(tA, tB, target, perms, dataset):
    fc1_in_ch = 16 if dataset == 'mnist' else 32
    spatial = 7 if dataset == 'mnist' else 8
    if target == 'P_c1':
        WA = tA['conv1.weight']; WB = tB['conv1.weight']
        cost = WA.reshape(WA.shape[0], -1) @ WB.reshape(WB.shape[0], -1).T
        cost += np.outer(tA['conv1.bias'], tB['conv1.bias'])
        WA2 = tA['conv2.weight']; WB2 = tB['conv2.weight']
        WA2_r = WA2.transpose(1, 0, 2, 3).reshape(WA2.shape[1], -1)
        WB2_r = WB2.transpose(1, 0, 2, 3).reshape(WB2.shape[1], -1)
        cost += WA2_r @ WB2_r.T
        return cost
    elif target == 'P_c2':
        WA = tA['conv2.weight']; WB = tB['conv2.weight']
        cost = WA.reshape(WA.shape[0], -1) @ WB.reshape(WB.shape[0], -1).T
        cost += np.outer(tA['conv2.bias'], tB['conv2.bias'])
        WA1 = tA['fc1.weight'].reshape(tA['fc1.weight'].shape[0], fc1_in_ch, spatial * spatial)
        WB1 = tB['fc1.weight'].reshape(tB['fc1.weight'].shape[0], fc1_in_ch, spatial * spatial)
        WA1_r = WA1.transpose(1, 0, 2).reshape(fc1_in_ch, -1)
        WB1_r = WB1.transpose(1, 0, 2).reshape(fc1_in_ch, -1)
        cost += WA1_r @ WB1_r.T
        return cost
    elif target == 'P_f1':
        WA = tA['fc1.weight']; WB = tB['fc1.weight']
        cost = WA @ WB.T
        cost += np.outer(tA['fc1.bias'], tB['fc1.bias'])
        WA2 = tA['fc2.weight']; WB2 = tB['fc2.weight']
        cost += WA2.T @ WB2
        return cost


def weight_matching_cnn(tA, tB, dataset, n_iter=20, n_restarts=5, rng=None, tol=1e-9):
    if rng is None: rng = np.random.RandomState(0)
    out_ch_c1 = 16 if dataset == 'mnist' else 32
    out_ch_c2 = 16 if dataset == 'mnist' else 32
    fc_dim = 64 if dataset == 'mnist' else 128
    sizes = {'P_c1': out_ch_c1, 'P_c2': out_ch_c2, 'P_f1': fc_dim}
    layer_names = ['P_c1', 'P_c2', 'P_f1']
    best_perms = None; best_cost = -np.inf
    for r in range(max(1, n_restarts)):
        perms = {k: (np.arange(sz) if r == 0 else rng.permutation(sz))
                 for k, sz in sizes.items()}
        last_cost = -np.inf
        for it in range(n_iter):
            order = list(layer_names); rng.shuffle(order)
            for ln in order:
                perms_other = dict(perms); perms_other[ln] = np.arange(sizes[ln])
                tB_other = apply_perms_cnn(tB, perms_other, dataset)
                cost = _build_cost_layer(tA, tB_other, ln, perms, dataset)
                _, col_ind = linear_sum_assignment(-cost)
                perms[ln] = col_ind.copy()
            new_cost = _wm_total_cost(tA, tB, perms, dataset)
            if new_cost - last_cost < tol: break
            last_cost = new_cost
        if last_cost > best_cost:
            best_cost = last_cost; best_perms = {k: v.copy() for k, v in perms.items()}
    return best_perms


def perm_distance(tA, tB):
    diff_sq = sum(np.sum((tA[k] - tB[k]) ** 2) for k in tA)
    norm_A = sum(np.sum(tA[k] ** 2) for k in tA)
    return float(np.sqrt(diff_sq)), float(np.sqrt(norm_A))


def interpolate(tA, tB, alpha):
    return {k: (1 - alpha) * tA[k] + alpha * tB[k] for k in tA}


def barrier_curve(net, tA, tB, x_eval, y_eval, n_alphas=21, device='cpu', bs=1024):
    alphas = np.linspace(0, 1, n_alphas)
    losses, accs = [], []
    ref_sd = net.state_dict()
    x_eval = x_eval.to(device); y_eval = y_eval.to(device)
    for alpha in alphas:
        sd = tensors_to_state_dict(interpolate(tA, tB, alpha), ref_sd)
        net.load_state_dict(sd); net.eval()
        L = 0.0; C = 0
        with torch.no_grad():
            for s in range(0, x_eval.shape[0], bs):
                logits = net(x_eval[s:s + bs])
                L += F.cross_entropy(logits, y_eval[s:s + bs], reduction='sum').item()
                C += (logits.argmax(1) == y_eval[s:s + bs]).sum().item()
        n = x_eval.shape[0]
        losses.append(L / n); accs.append(C / n)
    losses = np.array(losses)
    return float(losses.max() - 0.5 * (losses[0] + losses[-1])), losses.tolist(), accs, alphas.tolist()


def cmd_analyze(args):
    device = torch.device(args.device)
    methods = args.methods or METHODS
    seeds = args.seeds or DEFAULT_SEEDS
    dataset = args.dataset
    ckpt_dir = CKPT_DIR_MNIST if dataset == 'mnist' else CKPT_DIR_CIFAR

    logger.info("Loading %s...", dataset)
    _, _, x_test, y_test = cached_load(dataset)
    x_eval = torch.from_numpy(x_test); y_eval = torch.from_numpy(y_test)

    loaded = {}
    for method in methods:
        for seed in seeds:
            p = ckpt_dir / f"{dataset}_{method}_s{seed}.pt"
            if not p.exists():
                logger.warning("Missing %s", p); continue
            ckpt = torch.load(p, map_location='cpu', weights_only=False)
            loaded[(method, seed)] = {
                'tensors': state_dict_to_tensors(ckpt['state_dict']),
                'final_test_acc': ckpt['metadata'].get('final_test_acc'),
            }
    if not loaded:
        logger.error("No checkpoints"); return

    net_eval = make_net(dataset).to(device)
    pair_idx = [0]

    def eval_pair(name, mA, sA, mB, sB):
        rng = np.random.RandomState(42 + pair_idx[0]); pair_idx[0] += 1
        tA = loaded[(mA, sA)]['tensors']; tB = loaded[(mB, sB)]['tensors']
        nb, nc, na, alphas = barrier_curve(net_eval, tA, tB, x_eval, y_eval,
                                           n_alphas=args.n_alphas, device=device)
        nd, _ = perm_distance(tA, tB)
        perms = weight_matching_cnn(tA, tB, dataset, n_iter=args.match_iter,
                                    n_restarts=args.n_restarts, rng=rng)
        tB_a = apply_perms_cnn(tB, perms, dataset)
        ab, ac, aa, _ = barrier_curve(net_eval, tA, tB_a, x_eval, y_eval,
                                       n_alphas=args.n_alphas, device=device)
        ad, _ = perm_distance(tA, tB_a)
        id_opt = all(np.array_equal(perms[k], np.arange(len(perms[k]))) for k in perms)
        return {
            'pair_type': name, 'method_A': mA, 'seed_A': sA,
            'method_B': mB, 'seed_B': sB,
            'naive_barrier': nb, 'aligned_barrier': ab,
            'naive_dist': nd, 'aligned_dist': ad,
            'identity_optimal': id_opt,
            'naive_curve': nc, 'aligned_curve': ac,
            'alphas': alphas,
        }

    records = []
    for method in methods:
        avail = [s for s in seeds if (method, s) in loaded]
        for sA, sB in combinations(avail, 2):
            r = eval_pair(f"{method}-{method}", method, sA, method, sB)
            records.append(r)
            logger.info("  %s s%d-s%d  nb=%.4f ab=%.4f d_n=%.2f d_a=%.2f id=%s",
                        method, sA, sB, r['naive_barrier'], r['aligned_barrier'],
                        r['naive_dist'], r['aligned_dist'], r['identity_optimal'])

    if 'he' in methods and 'theory' in methods:
        for sA in [s for s in seeds if ('he', s) in loaded]:
            for sB in [s for s in seeds if ('theory', s) in loaded]:
                records.append(eval_pair("he-theory", 'he', sA, 'theory', sB))

    out = OUT_DIR / f"cnn_lmc_{dataset}.json"
    with open(out, 'w') as f:
        json.dump(records, f, indent=2, default=str)
    logger.info("Saved %d → %s", len(records), out)

    # Summary
    print(f"\n=== LMC Summary ({dataset}, median over within-scheme pairs) ===")
    print(f"{'Pair':12s} | n  | naive_bar | align_bar | d_naive | d_align | id_opt")
    for method in methods + ['he-theory']:
        recs = [r for r in records if r['pair_type'] == (method if '-' in method else f"{method}-{method}")]
        if not recs: continue
        nb = np.median([r['naive_barrier'] for r in recs])
        ab = np.median([r['aligned_barrier'] for r in recs])
        nd = np.median([r['naive_dist'] for r in recs])
        ad = np.median([r['aligned_dist'] for r in recs])
        id_c = sum(r['identity_optimal'] for r in recs)
        print(f"{method:12s} | {len(recs):2d} | {nb:9.4f} | {ab:9.4f} | {nd:7.2f} | {ad:7.2f} | {id_c}/{len(recs)}")


def main():
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)-7s: %(message)s',
                        datefmt='%H:%M:%S')
    parser = argparse.ArgumentParser()
    parser.add_argument('cmd', choices=['train', 'analyze'])
    parser.add_argument('--dataset', choices=['mnist', 'cifar10'], required=True)
    parser.add_argument('--methods', nargs='*', default=None)
    parser.add_argument('--seeds', nargs='*', type=int, default=None)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--log-every', type=int, default=1)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--n-alphas', type=int, default=21)
    parser.add_argument('--match-iter', type=int, default=20)
    parser.add_argument('--n-restarts', type=int, default=5)
    args = parser.parse_args()

    if args.cmd == 'train':
        cmd_train(args)
    else:
        cmd_analyze(args)


if __name__ == '__main__':
    main()
