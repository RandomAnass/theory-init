#!/usr/bin/env python3
"""LMC experiment on a small CNN (MNIST). Keras-based legacy variant.

Extends the theory-init pre-alignment study from small MLPs to a small
convolutional network on MNIST (~30k parameters). New runs should prefer
``lmc_cnn.py`` (torchvision-based, supports both MNIST and CIFAR-10); this
file is kept for reproducibility of the original MNIST CNN numbers.

Phases (subcommands):
  train    — train all (init, seed) nets, save state dicts
  analyze  — load checkpoints, compute naive + Git-Re-Basin-aligned barriers
             and permutation distances per pair-type

Architecture: Conv(1->16, 3x3) -> ReLU -> MaxPool -> Conv(16->16, 3x3)
              -> ReLU -> MaxPool -> Flatten -> FC(16*5*5->64) -> ReLU
              -> FC(64->10)  [~30k params]

Inits:
  - he         : standard PyTorch kaiming_normal
  - theory     : physics filters in Conv1, He + identity-like elsewhere; see
                 theory_init_cnn().
  - orthogonal : orthogonal init for FC layers, orthogonalized conv kernels.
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
from scipy.optimize import linear_sum_assignment

logger = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "results" / "lmc"
CKPT_DIR = OUT_DIR / "cnn_checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# Constants
DATA_SEED = 999
DEFAULT_SEEDS = [0, 1, 2, 3]
METHODS = ['he', 'theory', 'orthogonal']
N_PHYSICS = 8       # physics filters occupying first N output channels of conv1


# ============================================================
# Architecture
# ============================================================

class SmallCNN(nn.Module):
    """Small CNN for MNIST (~30k params).

    Conv(1->16, 3x3) -> ReLU -> MaxPool(2)
    Conv(16->16, 3x3) -> ReLU -> MaxPool(2)
    Flatten -> FC(16*5*5->64) -> ReLU -> FC(64->10)
    """

    def __init__(self, n_classes: int = 10, dtype=torch.float32):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1, dtype=dtype)
        self.conv2 = nn.Conv2d(16, 16, kernel_size=3, padding=1, dtype=dtype)
        # 28 -> 28 -> 14 -> 14 -> 7 ; with one extra conv stride: 7*7? we use kernel_size=3, padding=1, MaxPool 2x2 twice
        # 28 -> 28 (conv1 same) -> 14 (pool) -> 14 (conv2 same) -> 7 (pool)
        self.fc1 = nn.Linear(16 * 7 * 7, 64, dtype=dtype)
        self.fc2 = nn.Linear(64, n_classes, dtype=dtype)
        self._dtype = dtype

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def count_params(net):
    return sum(p.numel() for p in net.parameters())


# ============================================================
# Physics filters (theory neurons for first conv layer)
# ============================================================

def make_physics_filters_3x3():
    """Return 8 hand-crafted 3x3 physics filters (1 input channel) for Conv1.

    These are well-established edge / orientation detectors. Stack:
      0  Sobel-X
      1  Sobel-Y
      2  Laplacian
      3  Gaussian blur (low-pass)
      4  DoG-vertical (Difference-of-Gaussians, oriented)
      5  DoG-horizontal
      6  Diagonal +45 (cross-derivative)
      7  Diagonal -45

    Each kernel is normalized to have unit Frobenius norm (so they have
    similar magnitude to He-init kernels of std sqrt(2/9) for fan_in=9).
    """
    K = []
    # Sobel-X: vertical edges
    K.append(np.array([[-1, 0, 1],
                       [-2, 0, 2],
                       [-1, 0, 1]], dtype=np.float64))
    # Sobel-Y: horizontal edges
    K.append(np.array([[-1, -2, -1],
                       [ 0,  0,  0],
                       [ 1,  2,  1]], dtype=np.float64))
    # Laplacian: blob detector
    K.append(np.array([[ 0, -1,  0],
                       [-1,  4, -1],
                       [ 0, -1,  0]], dtype=np.float64))
    # Gaussian blur (low-pass) — zero-mean component for edge contrast
    g = np.array([[1, 2, 1],
                  [2, 4, 2],
                  [1, 2, 1]], dtype=np.float64) / 16.0
    K.append(g - g.mean())
    # DoG-vertical (oriented Gabor-like)
    K.append(np.array([[ 1,  0, -1],
                       [ 2,  0, -2],
                       [ 1,  0, -1]], dtype=np.float64))
    # DoG-horizontal
    K.append(np.array([[ 1,  2,  1],
                       [ 0,  0,  0],
                       [-1, -2, -1]], dtype=np.float64))
    # Diagonal +45 (cross-derivative)
    K.append(np.array([[ 0, -1, -1],
                       [ 1,  0, -1],
                       [ 1,  1,  0]], dtype=np.float64))
    # Diagonal -45
    K.append(np.array([[-1, -1,  0],
                       [-1,  0,  1],
                       [ 0,  1,  1]], dtype=np.float64))
    K = np.stack(K, axis=0)  # (8, 3, 3)
    # Normalize each kernel to Frobenius norm sqrt(2/9) (He-fan-in for 1*3*3=9)
    target = np.sqrt(2.0 / 9.0)
    norms = np.sqrt((K ** 2).sum(axis=(1, 2)))
    K = K * (target / norms)[:, None, None]
    return K  # shape (8, 3, 3)


# ============================================================
# Initializers
# ============================================================

def he_init(net, seed):
    """Standard PyTorch He / kaiming_normal. Sample on CPU then copy."""
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                if isinstance(m, nn.Conv2d):
                    fan_in = m.in_channels * m.kernel_size[0] * m.kernel_size[1]
                else:
                    fan_in = m.in_features
                std = (2.0 / fan_in) ** 0.5
                # Sample on CPU (deterministic via generator), then copy to layer
                w_cpu = torch.empty(m.weight.shape, dtype=m.weight.dtype) \
                    .normal_(0.0, std, generator=g)
                m.weight.copy_(w_cpu.to(m.weight.device))
                if m.bias is not None:
                    m.bias.zero_()
    return net


def orthogonal_init(net, seed):
    """Orthogonal init for both Conv (semi-orthogonal reshape) and Linear.

    Sample on CPU using a generator (for determinism across devices), then
    copy to the layer's actual device. Scale by sqrt(2/fan_in) to match He
    magnitude (so all three inits are comparable in scale).
    """
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, nn.Linear):
                W = torch.empty(m.weight.shape, dtype=m.weight.dtype) \
                    .normal_(0, 1, generator=g)
                if W.shape[0] >= W.shape[1]:
                    Q, _ = torch.linalg.qr(W)
                    out = Q[:W.shape[0], :W.shape[1]]
                else:
                    Q, _ = torch.linalg.qr(W.T)
                    out = Q[:W.shape[1], :W.shape[0]].T
                out = out * ((2.0 / m.in_features) ** 0.5)
                m.weight.copy_(out.to(m.weight.device))
                if m.bias is not None:
                    m.bias.zero_()
            elif isinstance(m, nn.Conv2d):
                fo, fi, kh, kw = m.weight.shape
                flat = torch.empty(fo, fi * kh * kw, dtype=m.weight.dtype) \
                    .normal_(0, 1, generator=g)
                if flat.shape[0] >= flat.shape[1]:
                    Q, _ = torch.linalg.qr(flat)
                    Q = Q[:fo, :fi * kh * kw]
                else:
                    Q_t, _ = torch.linalg.qr(flat.T)
                    Q = Q_t[:fi * kh * kw, :fo].T
                W = Q.view(fo, fi, kh, kw)
                W = W * ((2.0 / (fi * kh * kw)) ** 0.5)
                m.weight.copy_(W.to(m.weight.device))
                if m.bias is not None:
                    m.bias.zero_()
    return net


def theory_init(net, seed):
    """Theory-init for the small CNN.

    Conv1: first N_PHYSICS=8 output channels are hand-crafted physics filters
           (Sobel, Laplacian, DoG, ...); remaining 16-N_PHYSICS=8 channels get
           small He-random padding.
    Conv2: square (16->16) — uses identity-like init: structured to preserve
           the physics roles of Conv1 (block-identity over channels + small
           He noise). The 3x3 spatial kernel uses a center-impulse + small
           noise (analog of identity for spatial dim).
    FC1   : non-square (784 -> 64). He-init (no natural identity analog).
    FC2   : non-square (64 -> 10). He-init.

    Bias: zero throughout.

    Rationale: identity-plus-noise (I+Delta) directly applies only to square
    transforms. For non-square layers we use He-init (matching the MLP
    paper's protocol). The "theory" signature for CNNs is the physics-filter
    role-binding in Conv1 + the channel-identity preservation in Conv2.
    """
    rng = np.random.RandomState(int(seed))
    with torch.no_grad():
        # ---- Conv1 (1 -> 16, 3x3) ----
        physics = make_physics_filters_3x3()  # (8, 3, 3)
        W1 = np.zeros((16, 1, 3, 3), dtype=np.float32)
        # First N_PHYSICS channels: physics filters
        W1[:N_PHYSICS, 0] = physics.astype(np.float32)
        # Remaining channels: He random (std = sqrt(2/9))
        std_he = float(np.sqrt(2.0 / 9.0))
        W1[N_PHYSICS:, 0] = rng.randn(16 - N_PHYSICS, 3, 3).astype(np.float32) * std_he
        net.conv1.weight.copy_(torch.from_numpy(W1))
        net.conv1.bias.zero_()

        # ---- Conv2 (16 -> 16, 3x3) — channel-identity + small noise ----
        # Identity-preserving spatial kernel: center-impulse with sigma noise
        sigma = 0.05
        std_he2 = float(np.sqrt(2.0 / (16 * 9)))
        W2 = (rng.randn(16, 16, 3, 3) * std_he2 * sigma).astype(np.float32)
        # Center-impulse identity over channel dimension, scaled to match He magnitude
        # so that y_c ≈ x_c + small mixing.
        # We add identity at the center pixel for each channel.
        for c in range(16):
            W2[c, c, 1, 1] += 1.0  # impulse: passes channel through
        net.conv2.weight.copy_(torch.from_numpy(W2))
        net.conv2.bias.zero_()

        # ---- FC1 (16*7*7 = 784 -> 64) — He init (non-square) ----
        fan_in1 = 16 * 7 * 7
        Wfc1 = (rng.randn(64, fan_in1) * np.sqrt(2.0 / fan_in1)).astype(np.float32)
        net.fc1.weight.copy_(torch.from_numpy(Wfc1))
        net.fc1.bias.zero_()

        # ---- FC2 (64 -> 10) — He init (non-square) ----
        Wfc2 = (rng.randn(10, 64) * np.sqrt(2.0 / 64)).astype(np.float32)
        net.fc2.weight.copy_(torch.from_numpy(Wfc2))
        net.fc2.bias.zero_()
    return net


# ============================================================
# Data loading (MNIST via keras to a numpy cache)
# ============================================================

def load_mnist_numpy(cache_dir: Path):
    """Load MNIST into numpy arrays. Caches to cache_dir/mnist.npz on first call."""
    cache = cache_dir / 'mnist_cache.npz'
    if cache.exists():
        d = np.load(cache)
        return d['x_train'], d['y_train'], d['x_test'], d['y_test']
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    import warnings; warnings.filterwarnings('ignore')
    from keras.datasets import mnist
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = (x_train.astype(np.float32) / 255.0)[:, None, :, :]  # (N,1,28,28)
    x_test = (x_test.astype(np.float32) / 255.0)[:, None, :, :]
    y_train = y_train.astype(np.int64)
    y_test = y_test.astype(np.int64)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, x_train=x_train, y_train=y_train,
             x_test=x_test, y_test=y_test)
    return x_train, y_train, x_test, y_test


def normalize_mnist(x_train, x_test):
    """Subtract per-pixel mean computed on train, divide by global std."""
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std() + 1e-7
    return (x_train - mean) / std, (x_test - mean) / std


# ============================================================
# Training
# ============================================================

def train_one(method: str, seed: int, x_train, y_train, x_test, y_test,
              epochs=10, lr=1e-3, batch_size=128, patience=3, log_every=1,
              device='cuda:0'):
    """Standard cross-entropy training with early stopping."""
    torch.manual_seed(seed + 12345)

    net = SmallCNN().to(device)
    if method == 'he':
        he_init(net, seed)
    elif method == 'theory':
        theory_init(net, seed)
    elif method == 'orthogonal':
        orthogonal_init(net, seed)
    else:
        raise ValueError(method)

    # Train/val split: 80/20 of train
    n = x_train.shape[0]
    rng = np.random.RandomState(DATA_SEED + 9999)
    perm = rng.permutation(n)
    n_val = max(1, int(0.1 * n))
    val_idx, trn_idx = perm[:n_val], perm[n_val:]
    x_trn = torch.from_numpy(x_train[trn_idx]).to(device)
    y_trn = torch.from_numpy(y_train[trn_idx]).to(device)
    x_val = torch.from_numpy(x_train[val_idx]).to(device)
    y_val = torch.from_numpy(y_train[val_idx]).to(device)
    x_tst = torch.from_numpy(x_test).to(device)
    y_tst = torch.from_numpy(y_test).to(device)

    # Init metrics
    net.eval()
    with torch.no_grad():
        # batch eval to avoid OOM
        def eval_loss_acc(x, y, bs=512):
            losses = []
            correct = 0
            for s in range(0, x.shape[0], bs):
                logits = net(x[s:s + bs])
                losses.append(F.cross_entropy(logits, y[s:s + bs], reduction='sum').item())
                correct += (logits.argmax(1) == y[s:s + bs]).sum().item()
            n = x.shape[0]
            return sum(losses) / n, correct / n
        init_loss, init_acc = eval_loss_acc(x_tst, y_tst)

    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    bs = batch_size
    g_batch = torch.Generator().manual_seed(seed + 1000)

    best_val = float('inf')
    best_epoch = 0
    best_state = None
    t0 = time.time()
    epochs_done = 0

    for epoch in range(1, epochs + 1):
        net.train()
        perm_e = torch.randperm(x_trn.shape[0], generator=g_batch)
        for start in range(0, x_trn.shape[0], bs):
            idx = perm_e[start:start + bs]
            logits = net(x_trn[idx])
            loss = F.cross_entropy(logits, y_trn[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if epoch % log_every == 0 or epoch == epochs:
            net.eval()
            with torch.no_grad():
                val_loss, val_acc = eval_loss_acc(x_val, y_val)
            if val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone()
                              for k, v in net.state_dict().items()}
            if epoch - best_epoch >= patience:
                logger.info("    early stop at ep %d (best ep %d val=%.4f)",
                            epoch, best_epoch, best_val)
                epochs_done = epoch
                break
        epochs_done = epoch

    if best_state is not None:
        net.load_state_dict(best_state)
        net.to(device)
    net.eval()
    with torch.no_grad():
        final_loss, final_acc = eval_loss_acc(x_tst, y_tst)

    return {
        'state_dict_cpu': {k: v.cpu() for k, v in net.state_dict().items()},
        'init_loss': init_loss,
        'init_acc': init_acc,
        'best_val_loss': best_val,
        'final_test_loss': final_loss,
        'final_test_acc': final_acc,
        'best_epoch': best_epoch,
        'epochs_done': epochs_done,
        'wall_s': time.time() - t0,
        'n_params': count_params(net),
    }


# ============================================================
# Phase 1 — train all nets
# ============================================================

def cmd_train(args):
    device = torch.device(args.device)
    methods = args.methods or METHODS
    seeds = args.seeds or DEFAULT_SEEDS

    logger.info("Loading MNIST...")
    x_train, y_train, x_test, y_test = load_mnist_numpy(OUT_DIR)
    x_train, x_test = normalize_mnist(x_train, x_test)
    logger.info("  train=%s test=%s", x_train.shape, x_test.shape)

    n_total = len(methods) * len(seeds)
    n_done = 0
    summary = []

    for method in methods:
        for seed in seeds:
            ckpt_path = CKPT_DIR / f"mnist_cnn_{method}_s{seed}.pt"
            if ckpt_path.exists() and not args.force:
                logger.info("  [%d/%d] %s/s%d EXISTS, skipping",
                            n_done + 1, n_total, method, seed)
                n_done += 1
                continue
            logger.info("  [%d/%d] %s/s%d training...",
                        n_done + 1, n_total, method, seed)
            result = train_one(method, seed, x_train, y_train, x_test, y_test,
                               epochs=args.epochs, lr=args.lr,
                               batch_size=args.batch_size,
                               patience=args.patience,
                               log_every=args.log_every, device=device)
            torch.save({
                'state_dict': result.pop('state_dict_cpu'),
                'metadata': {
                    'method': method, 'seed': seed,
                    'data_seed': DATA_SEED,
                    **result,
                },
            }, ckpt_path)
            logger.info("    init_loss=%.4f init_acc=%.3f -> final_acc=%.3f (ep %d) %.1fs",
                        result['init_loss'], result['init_acc'],
                        result['final_test_acc'], result['epochs_done'],
                        result['wall_s'])
            summary.append({'method': method, 'seed': seed, **result})
            n_done += 1

    with open(OUT_DIR / 'cnn_train_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("Done.")


# ============================================================
# Phase 2 — Conv-aware weight matching, barriers, distances
# ============================================================

# Layer order in our CNN, for matching:
#   conv1.weight : (16, 1, 3, 3)        - permutable along axis 0 (output channels)
#   conv1.bias   : (16,)
#   conv2.weight : (16, 16, 3, 3)       - permutable along axis 0 (output) and axis 1 (input)
#   conv2.bias   : (16,)
#   fc1.weight   : (64, 16*7*7=784)     - axis 0 (output), axis 1 (input, but tied to conv2 channel via spatial layout)
#   fc1.bias     : (64,)
#   fc2.weight   : (10, 64)             - axis 1 (input) is permutable (axis 0 is class indices, FIXED)
#   fc2.bias     : (10,)
#
# Permutations (3 hidden layers):
#   P_c1 (size 16): permutes conv1 output channels -> input of conv2
#   P_c2 (size 16): permutes conv2 output channels -> input of fc1 (acts on
#                   blocks of 49=7*7 spatial positions in fc1's input).
#   P_f1 (size 64): permutes fc1 output -> input of fc2.

def state_dict_to_tensors(sd):
    """Return dict with numpy arrays."""
    return {k: v.cpu().numpy().astype(np.float64) for k, v in sd.items()}


def tensors_to_state_dict(t, ref_sd):
    """Convert numpy dict back to torch state_dict matching ref dtypes."""
    out = {}
    for k, v in t.items():
        out[k] = torch.from_numpy(np.asarray(v)).to(ref_sd[k].dtype)
    return out


def apply_perms_cnn(t, perms):
    """Apply layer-wise permutations to a CNN's tensor dict. Returns a new dict.

    perms = {'P_c1': ndarray(16), 'P_c2': ndarray(16), 'P_f1': ndarray(64)}.

    Conv1: perm output channels  by P_c1
    Conv2: perm input channels   by P_c1   AND  output channels by P_c2
    FC1  : perm input neurons by P_c2 expanded over 7*7 spatial positions,
           AND output neurons by P_f1.
    FC2  : perm input neurons by P_f1   (output is class index — fixed).
    """
    out = {k: v.copy() for k, v in t.items()}
    P_c1 = perms['P_c1']; P_c2 = perms['P_c2']; P_f1 = perms['P_f1']

    # Conv1 output
    out['conv1.weight'] = out['conv1.weight'][P_c1]
    out['conv1.bias']   = out['conv1.bias'][P_c1]

    # Conv2 input then output
    out['conv2.weight'] = out['conv2.weight'][:, P_c1]
    out['conv2.weight'] = out['conv2.weight'][P_c2]
    out['conv2.bias']   = out['conv2.bias'][P_c2]

    # FC1 input: input layout is (channel, h, w) flattened with channel as
    # outermost. So column index k corresponds to channel = k // 49.
    # We need to permute the channel groups of 49 columns by P_c2.
    Wfc1 = out['fc1.weight']  # shape (64, 16*7*7)
    n_out, n_in = Wfc1.shape
    n_per = 49  # spatial = 7*7
    # Reshape (64, 16, 49) -> permute axis 1 -> reshape back
    Wfc1 = Wfc1.reshape(n_out, 16, n_per)
    Wfc1 = Wfc1[:, P_c2, :]
    Wfc1 = Wfc1.reshape(n_out, n_in)
    # FC1 output
    Wfc1 = Wfc1[P_f1]
    out['fc1.weight'] = Wfc1
    out['fc1.bias']   = out['fc1.bias'][P_f1]

    # FC2 input
    out['fc2.weight'] = out['fc2.weight'][:, P_f1]
    # fc2.bias unchanged (output indices fixed)

    return out


def _wm_total_cost(tA, tB, perms):
    """Sum of <A_i, P_i B_i P_{i-1}^T> over all 3 hidden layers.

    Each term measures alignment of one (output-permutable) layer plus the
    contribution from how its input is permuted by the previous layer.
    Higher = better alignment.
    """
    bP = apply_perms_cnn(tB, perms)
    cost = 0.0
    for k in tA:
        if k.endswith('.weight') or k.endswith('.bias'):
            cost += float(np.sum(tA[k] * bP[k]))
    return cost


def _build_cost_layer(tA, tB_perm_so_far, target_layer, perms):
    """Build cost matrix for a single permutation variable.

    target_layer in {'P_c1', 'P_c2', 'P_f1'}.

    For layer P_c1 (size 16): rows=A's conv1 output channels, cols=B's.
      Contribution from conv1: sum over (in_ch=1, h, w) of W_A * W_B
        cost[i,j] = <W_A_conv1[i], W_B_conv1[j]> + b_A_conv1[i] * b_B_conv1[j]
      Contribution from conv2 (input side): for each (out_ch, h, w) sum over
        them: cost[i,j] += <W_A_conv2[:, i, :, :], W_B_conv2_perm_out[:, j]>
        where conv2_perm_out has its output channels already permuted by
        the current P_c2.

    For layer P_c2 (size 16): conv2 output and fc1 input.
      cost[i,j] = sum over (in_ch, h, w) <W_A_conv2[i], W_B_conv2_perm_in[j]>
                + b_A_conv2[i] * b_B_conv2[j]
                + sum over (out_neuron in 64, spatial 49) of <W_A_fc1_block_i, W_B_fc1_block_j_perm_out>

    For layer P_f1 (size 64): fc1 output and fc2 input.
      cost[i,j] = <W_A_fc1[i], W_B_fc1[j]_perm_input> + b_A_fc1[i]*b_B_fc1[j]
                + <W_A_fc2[:, i], W_B_fc2[:, j]>     (no bias dep since fc2 output is fixed)
    """
    P_c1, P_c2, P_f1 = perms['P_c1'], perms['P_c2'], perms['P_f1']

    if target_layer == 'P_c1':
        # conv1 output side
        WA = tA['conv1.weight']         # (16, 1, 3, 3)
        WB = tB_perm_so_far['conv1.weight']   # already permuted (no input perm for conv1)
        # cost_in[i,j] = sum_ {in,h,w} WA[i,in,h,w] * WB[j,in,h,w]
        WA_f = WA.reshape(16, -1)
        WB_f = WB.reshape(16, -1)
        cost = WA_f @ WB_f.T

        # bias
        bA, bB = tA['conv1.bias'], tB_perm_so_far['conv1.bias']
        cost += np.outer(bA, bB)

        # conv2 input side: WA_conv2 (16, 16, 3, 3) is unpermuted.
        # WB_conv2 has already had its output channels permuted by current P_c2
        # (we'll apply that during the iteration). So:
        #   conv2_in_cost[i, j] = sum_{out, h, w} WA_conv2[out, i, h, w] *
        #                         WB_conv2_perm_out[out, j, h, w]
        WA2 = tA['conv2.weight']                   # (16, 16, 3, 3)
        WB2 = tB_perm_so_far['conv2.weight'].copy()  # already permuted along axis 0 by P_c2
        # Sum over out (axis 0), kernel (axes 2,3): leave (in_A=i, in_B=j)
        # Reshape: (out*kh*kw, 16_in)
        WA2_r = WA2.transpose(1, 0, 2, 3).reshape(16, -1)  # (16, 16*9)
        WB2_r = WB2.transpose(1, 0, 2, 3).reshape(16, -1)  # (16, 16*9)
        cost += WA2_r @ WB2_r.T

        return cost

    elif target_layer == 'P_c2':
        # conv2 output side
        WA = tA['conv2.weight']                       # (16, 16, 3, 3)
        # tB_perm_so_far already has P_c1 applied to conv2 input axis (axis 1)
        WB = tB_perm_so_far['conv2.weight']
        WA_r = WA.reshape(16, -1)                     # (16_out, 16*9)
        WB_r = WB.reshape(16, -1)
        cost = WA_r @ WB_r.T
        # bias
        bA, bB = tA['conv2.bias'], tB_perm_so_far['conv2.bias']
        cost += np.outer(bA, bB)

        # fc1 input side: WA_fc1 (64, 16*49); WB_fc1 has its rows permuted by current P_f1
        # We treat fc1 input columns as 16 channel groups of 49 spatial positions.
        WA1 = tA['fc1.weight'].reshape(64, 16, 49)              # (64, 16, 49)
        WB1 = tB_perm_so_far['fc1.weight'].reshape(64, 16, 49)
        # cost_block[i, j] = sum_{out, spatial} WA1[out, i, sp] * WB1[out, j, sp]
        WA1_r = WA1.transpose(1, 0, 2).reshape(16, -1)  # (16, 64*49)
        WB1_r = WB1.transpose(1, 0, 2).reshape(16, -1)
        cost += WA1_r @ WB1_r.T

        return cost

    elif target_layer == 'P_f1':
        # fc1 output side
        WA = tA['fc1.weight']                       # (64, 784)
        WB = tB_perm_so_far['fc1.weight']           # input axis already permuted by P_c2 expansion
        cost = WA @ WB.T
        bA, bB = tA['fc1.bias'], tB_perm_so_far['fc1.bias']
        cost += np.outer(bA, bB)

        # fc2 input side
        WA2 = tA['fc2.weight']     # (10, 64)
        WB2 = tB_perm_so_far['fc2.weight']
        cost += WA2.T @ WB2
        return cost

    else:
        raise ValueError(target_layer)


def weight_matching_cnn(tA, tB, n_iter=20, n_restarts=5, rng=None, tol=1e-9):
    """Iterative weight matching for the SmallCNN. Returns best perms dict."""
    if rng is None:
        rng = np.random.RandomState(0)
    sizes = {'P_c1': 16, 'P_c2': 16, 'P_f1': 64}
    layer_names = ['P_c1', 'P_c2', 'P_f1']

    best_perms = None
    best_cost = -np.inf

    for r in range(max(1, n_restarts)):
        if r == 0:
            perms = {k: np.arange(sz) for k, sz in sizes.items()}
        else:
            perms = {k: rng.permutation(sz) for k, sz in sizes.items()}

        last_cost = -np.inf
        for it in range(n_iter):
            order = list(layer_names)
            rng.shuffle(order)
            for ln in order:
                # Apply current perms (excluding the one we're solving for)
                # Actually we apply ALL current perms, then build cost using
                # the partially-permuted tB. The cost matrix isolates the target
                # axis by indexing.
                tB_partial = apply_perms_cnn(tB, perms)
                # When solving for layer ln, we need the contribution of the
                # other axes to be fixed. The trick: we just need that perms
                # for the other layers are already applied so the alignment cost
                # for ln only depends on one assignment problem.
                # However apply_perms_cnn applies the OWN ln to tB too — we must
                # neutralize that for the target axis.
                # We re-apply: undo permutation of the target axis only.
                #   Equivalent: permute tB by the perms with target=identity.
                perms_other = dict(perms)
                perms_other[ln] = np.arange(sizes[ln])
                tB_other = apply_perms_cnn(tB, perms_other)
                cost = _build_cost_layer(tA, tB_other, ln, perms)
                _, col_ind = linear_sum_assignment(-cost)
                perms[ln] = col_ind.copy()
            new_cost = _wm_total_cost(tA, tB, perms)
            if new_cost - last_cost < tol:
                break
            last_cost = new_cost

        if last_cost > best_cost:
            best_cost = last_cost
            best_perms = {k: v.copy() for k, v in perms.items()}
    return best_perms


def perm_distance(tA, tB):
    """Frobenius distance between flat parameter vectors."""
    diff_sq = 0.0
    norm_A_sq = 0.0
    for k in tA:
        diff_sq += float(np.sum((tA[k] - tB[k]) ** 2))
        norm_A_sq += float(np.sum(tA[k] ** 2))
    return float(np.sqrt(diff_sq)), float(np.sqrt(norm_A_sq))


def interpolate_tensors(tA, tB, alpha):
    return {k: (1 - alpha) * tA[k] + alpha * tB[k] for k in tA}


def barrier_curve_cnn(net, tA, tB, x_eval, y_eval, n_alphas=21, device='cpu',
                      bs=1024):
    """Cross-entropy along the linear interpolation A -> B."""
    alphas = np.linspace(0, 1, n_alphas)
    losses = []
    accs = []
    ref_sd = {k: v for k, v in net.state_dict().items()}
    x_eval = x_eval.to(device)
    y_eval = y_eval.to(device)

    def eval_xent(net, x, y, bs=1024):
        net.eval()
        total_loss = 0.0
        total_correct = 0
        n = x.shape[0]
        with torch.no_grad():
            for s in range(0, n, bs):
                logits = net(x[s:s + bs])
                total_loss += F.cross_entropy(logits, y[s:s + bs], reduction='sum').item()
                total_correct += (logits.argmax(1) == y[s:s + bs]).sum().item()
        return total_loss / n, total_correct / n

    for alpha in alphas:
        interp = interpolate_tensors(tA, tB, alpha)
        sd = tensors_to_state_dict(interp, ref_sd)
        net.load_state_dict(sd)
        loss, acc = eval_xent(net, x_eval, y_eval, bs=bs)
        losses.append(loss); accs.append(acc)
    losses = np.array(losses)
    L_endpoints = (losses[0] + losses[-1]) / 2.0
    L_max = float(losses.max())
    return float(L_max - L_endpoints), losses.tolist(), accs, alphas.tolist()


def cmd_analyze(args):
    device = torch.device(args.device)
    methods = args.methods or METHODS
    seeds = args.seeds or DEFAULT_SEEDS

    logger.info("Loading MNIST...")
    x_train, y_train, x_test, y_test = load_mnist_numpy(OUT_DIR)
    x_train, x_test = normalize_mnist(x_train, x_test)
    x_eval = torch.from_numpy(x_test)
    y_eval = torch.from_numpy(y_test)

    # Load checkpoints
    loaded = {}
    for method in methods:
        for seed in seeds:
            ckpt_path = CKPT_DIR / f"mnist_cnn_{method}_s{seed}.pt"
            if not ckpt_path.exists():
                logger.warning("  Missing: %s", ckpt_path)
                continue
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            t = state_dict_to_tensors(ckpt['state_dict'])
            loaded[(method, seed)] = {
                'tensors': t, 'state_dict': ckpt['state_dict'],
                'final_test_acc': ckpt['metadata'].get('final_test_acc'),
                'final_test_loss': ckpt['metadata'].get('final_test_loss'),
            }

    if not loaded:
        logger.error("No checkpoints found.")
        return

    # Eval net
    net_eval = SmallCNN().to(device)

    pair_idx = [0]

    def evaluate_pair(name_pair, m_A, s_A, m_B, s_B):
        rng = np.random.RandomState(42 + pair_idx[0])
        pair_idx[0] += 1
        tA = loaded[(m_A, s_A)]['tensors']
        tB_naive = loaded[(m_B, s_B)]['tensors']

        t0 = time.time()
        # Naive
        naive_barrier, naive_curve, naive_accs, alphas = barrier_curve_cnn(
            net_eval, tA, tB_naive, x_eval, y_eval,
            n_alphas=args.n_alphas, device=device,
        )
        naive_dist, ref_norm = perm_distance(tA, tB_naive)

        # Aligned
        perms = weight_matching_cnn(tA, tB_naive,
                                    n_iter=args.match_iter,
                                    n_restarts=args.n_restarts, rng=rng)
        tB_aligned = apply_perms_cnn(tB_naive, perms)
        aligned_barrier, aligned_curve, aligned_accs, _ = barrier_curve_cnn(
            net_eval, tA, tB_aligned, x_eval, y_eval,
            n_alphas=args.n_alphas, device=device,
        )
        aligned_dist, _ = perm_distance(tA, tB_aligned)

        # Identity-Hungarian-optimal? = identity perm matches the Hungarian solution
        identity_optimal = all(
            np.array_equal(perms[k], np.arange(len(perms[k])))
            for k in perms
        )

        # Per-layer identity counts
        per_layer_id = {k: bool(np.array_equal(perms[k], np.arange(len(perms[k]))))
                        for k in perms}

        wall = time.time() - t0
        return {
            'pair_type': name_pair,
            'method_A': m_A, 'seed_A': s_A,
            'method_B': m_B, 'seed_B': s_B,
            'naive_barrier': naive_barrier,
            'aligned_barrier': aligned_barrier,
            'naive_curve': naive_curve,
            'aligned_curve': aligned_curve,
            'naive_accs': naive_accs,
            'aligned_accs': aligned_accs,
            'alphas': alphas,
            'naive_dist': naive_dist,
            'aligned_dist': aligned_dist,
            'ref_norm': ref_norm,
            'identity_optimal': identity_optimal,
            'per_layer_identity': per_layer_id,
            'wall_s': wall,
        }

    # Within-scheme pairs
    records = []
    for method in methods:
        avail = [s for s in seeds if (method, s) in loaded]
        for s_A, s_B in combinations(avail, 2):
            rec = evaluate_pair(f"{method}-{method}", method, s_A, method, s_B)
            records.append(rec)
            logger.info("  %s s%d-s%d  naive=%.4f  aligned=%.4f  d_naive=%.2f  d_aligned=%.2f  id_opt=%s",
                        method, s_A, s_B,
                        rec['naive_barrier'], rec['aligned_barrier'],
                        rec['naive_dist'], rec['aligned_dist'],
                        rec['identity_optimal'])

    # Cross-scheme he-theory (analogous to MLP)
    if 'he' in methods and 'theory' in methods:
        he_seeds = [s for s in seeds if ('he', s) in loaded]
        th_seeds = [s for s in seeds if ('theory', s) in loaded]
        for s_A in he_seeds:
            for s_B in th_seeds:
                rec = evaluate_pair("he-theory", 'he', s_A, 'theory', s_B)
                records.append(rec)
        logger.info("  Cross-scheme he-theory: %d pairs", len(he_seeds) * len(th_seeds))

    out_path = OUT_DIR / 'cnn_lmc.json'
    with open(out_path, 'w') as f:
        json.dump(records, f, indent=2, default=str)
    logger.info("Saved %d pair records -> %s", len(records), out_path)

    # Summary table
    print()
    print("Summary (median over within-scheme pairs):")
    print("Pair        | n  | naive_bar | align_bar | d_naive | d_align | id_opt")
    for method in methods:
        recs = [r for r in records if r['pair_type'] == f"{method}-{method}"]
        if not recs:
            continue
        nb = np.median([r['naive_barrier'] for r in recs])
        ab = np.median([r['aligned_barrier'] for r in recs])
        nd = np.median([r['naive_dist'] for r in recs])
        ad = np.median([r['aligned_dist'] for r in recs])
        id_count = sum(r['identity_optimal'] for r in recs)
        print(f"{method:11s} | {len(recs):2d} | {nb:9.4f} | {ab:9.4f} | {nd:7.3f} | {ad:7.3f} | {id_count}/{len(recs)}")
    cross = [r for r in records if r['pair_type'] == 'he-theory']
    if cross:
        nb = np.median([r['naive_barrier'] for r in cross])
        ab = np.median([r['aligned_barrier'] for r in cross])
        nd = np.median([r['naive_dist'] for r in cross])
        ad = np.median([r['aligned_dist'] for r in cross])
        id_count = sum(r['identity_optimal'] for r in cross)
        print(f"he-theory   | {len(cross):2d} | {nb:9.4f} | {ab:9.4f} | {nd:7.3f} | {ad:7.3f} | {id_count}/{len(cross)}")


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
    common.add_argument('--methods', nargs='*', default=None)
    common.add_argument('--seeds', nargs='*', type=int, default=None)
    common.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')

    p_train = sub.add_parser('train', parents=[common])
    p_train.add_argument('--epochs', type=int, default=10)
    p_train.add_argument('--lr', type=float, default=1e-3)
    p_train.add_argument('--batch-size', type=int, default=128)
    p_train.add_argument('--patience', type=int, default=3)
    p_train.add_argument('--log-every', type=int, default=1)
    p_train.add_argument('--force', action='store_true')

    p_an = sub.add_parser('analyze', parents=[common])
    p_an.add_argument('--n-alphas', type=int, default=21)
    p_an.add_argument('--match-iter', type=int, default=20)
    p_an.add_argument('--n-restarts', type=int, default=5)

    args = parser.parse_args()
    if args.cmd == 'train':
        cmd_train(args)
    elif args.cmd == 'analyze':
        cmd_analyze(args)


if __name__ == '__main__':
    main()
