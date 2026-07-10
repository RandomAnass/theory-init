"""Head permutation matching + linear-mode-connectivity barriers.

Symmetries we account for:
    * Per-layer head permutation: heads within a layer can be permuted
      arbitrarily (W_Q, W_K, W_V rows along head axis 0; W_O rows along
      head axis 0). This is the main symmetry that THEORY-INIT breaks.
    * (NOT accounted for): per-head subspace rotations (Q,K bilinear
      sym, V/O outer-product sym), MLP neuron permutation, etc.
      We deliberately limit to head permutation because that is the
      symmetry our HEAD-THEORY-INIT directly addresses.

The barrier is computed by linearly interpolating the *full* parameter
vector (token+position embeddings included). The two endpoints share
data and architecture; only init seed varies.
"""

from __future__ import annotations

import logging
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from .model import TinyTransformer

logger = logging.getLogger(__name__)


# ============================================================
# Parameter dict utilities
# ============================================================

def model_to_pdict(model: TinyTransformer) -> dict:
    """Return a deep-copied parameter dict, all tensors on CPU float32."""
    return {n: p.detach().cpu().float().clone() for n, p in model.named_parameters()}


def pdict_to_model(model: TinyTransformer, pdict: dict):
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in pdict:
                p.copy_(pdict[n].to(p.device, dtype=p.dtype))


def pdict_l2(p: dict) -> float:
    return float(sum((v ** 2).sum().item() for v in p.values()))


def pdict_diff_l2(a: dict, b: dict) -> float:
    return float(np.sqrt(sum(((a[k] - b[k]) ** 2).sum().item() for k in a)))


def pdict_interpolate(a: dict, b: dict, alpha: float) -> dict:
    return {k: (1 - alpha) * a[k] + alpha * b[k] for k in a}


# ============================================================
# Apply head permutation
# ============================================================

def apply_head_perm(pdict: dict, head_perms: list[np.ndarray]) -> dict:
    """Apply a list of per-layer head permutations to a parameter dict.

    head_perms[layer_i] is an array of length n_heads.
    Each W_{Q,K,V} has shape (H, D, dh); permuting head axis 0 by p:
        W_new[i] = W_old[p[i]]
    Each W_O has shape (H, dh, D); same permutation along axis 0.
    """
    out = {k: v.clone() for k, v in pdict.items()}
    for layer_i, perm in enumerate(head_perms):
        prefix = f"blocks.{layer_i}.attn"
        for w_name in ("W_Q", "W_K", "W_V", "W_O"):
            key = f"{prefix}.{w_name}"
            if key in out:
                out[key] = out[key][perm]
    return out


# ============================================================
# Head matching via linear assignment
# ============================================================

def head_cost_matrix_layer(pa: dict, pb: dict, layer_i: int) -> np.ndarray:
    """Compute (H, H) cost matrix C[i,j] = inner product of head i in A
    with head j in B across all four matrices Q, K, V, O.

    Higher cost = better match. For LSAP we negate.
    """
    prefix = f"blocks.{layer_i}.attn"
    Q_a = pa[f"{prefix}.W_Q"].numpy()  # (H, D, dh)
    K_a = pa[f"{prefix}.W_K"].numpy()
    V_a = pa[f"{prefix}.W_V"].numpy()
    O_a = pa[f"{prefix}.W_O"].numpy()
    Q_b = pb[f"{prefix}.W_Q"].numpy()
    K_b = pb[f"{prefix}.W_K"].numpy()
    V_b = pb[f"{prefix}.W_V"].numpy()
    O_b = pb[f"{prefix}.W_O"].numpy()
    H = Q_a.shape[0]
    # Flatten each head into a vector and compute pairwise dot products
    def flat(W):  # (H, ...)
        return W.reshape(H, -1)
    return (flat(Q_a) @ flat(Q_b).T
            + flat(K_a) @ flat(K_b).T
            + flat(V_a) @ flat(V_b).T
            + flat(O_a) @ flat(O_b).T)


def find_head_perms(pa: dict, pb: dict, n_layers: int,
                    n_restarts: int = 1, rng: np.random.Generator | None = None) -> list[np.ndarray]:
    """For each layer, solve LSAP independently to find the best head
    permutation matching B's heads to A's heads.

    head permutations are independent across layers (no inter-layer
    coupling for heads).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    perms = []
    for layer_i in range(n_layers):
        C = head_cost_matrix_layer(pa, pb, layer_i)
        # LSAP maximises sum of C[i, perm[i]] = trace(C @ P)
        # linear_sum_assignment minimises, so we negate
        row, col = linear_sum_assignment(-C)
        perms.append(col.astype(np.int64))
    return perms


def identity_match_rate(perms: list[np.ndarray]) -> float:
    """Fraction of head positions matched to identity across all layers."""
    total = sum(len(p) for p in perms)
    n_id = sum(int((p == np.arange(len(p))).sum()) for p in perms)
    return n_id / total if total > 0 else 1.0


# ============================================================
# Barrier curves
# ============================================================

@torch.no_grad()
def loss_at(model: TinyTransformer, pdict: dict, x: torch.Tensor, y: torch.Tensor,
            device, batch_size: int = 256) -> float:
    """Cross-entropy loss of model with parameters pdict on (x, y)."""
    pdict_to_model(model, pdict)
    model.eval()
    total = 0.0
    n = 0
    for start in range(0, x.shape[0], batch_size):
        xb = x[start:start + batch_size].to(device)
        yb = y[start:start + batch_size].to(device)
        out, _ = model(xb)
        loss = F.cross_entropy(out.reshape(-1, model.cfg.vocab_size),
                               yb.reshape(-1), reduction='sum')
        total += loss.item()
        n += yb.numel()
    return total / max(1, n)


def barrier_curve(model: TinyTransformer, pa: dict, pb: dict,
                  x: torch.Tensor, y: torch.Tensor, device,
                  n_alphas: int = 21, batch_size: int = 256):
    """Return naive barrier (max loss - mean of endpoints) and the curve."""
    alphas = np.linspace(0, 1, n_alphas)
    losses = []
    for alpha in alphas:
        p_alpha = pdict_interpolate(pa, pb, float(alpha))
        loss_a = loss_at(model, p_alpha, x, y, device, batch_size)
        losses.append(loss_a)
    losses = np.array(losses)
    L_endpoints = (losses[0] + losses[-1]) / 2.0
    L_max = float(losses.max())
    return float(L_max - L_endpoints), losses.tolist(), alphas.tolist()


__all__ = [
    'model_to_pdict', 'pdict_to_model', 'pdict_l2', 'pdict_diff_l2',
    'pdict_interpolate', 'apply_head_perm', 'find_head_perms',
    'head_cost_matrix_layer', 'identity_match_rate', 'loss_at',
    'barrier_curve',
]
