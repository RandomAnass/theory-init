"""Circuit-level diagnostics for the tiny transformer.

Each diagnostic returns a *per-head* score in [0, 1] (or a real number
that is naturally bounded). They are computed on a fixed evaluation
batch and aggregated via mean over batch and over query positions.

Diagnostics:

  * **Previous-token score**: for each head, the average attention mass
    placed on the immediately previous position (offset = -1). Heads
    that cleanly implement "previous token" attend ~1.0 there.

  * **Diagonal score**: average attention mass placed on the same
    position (offset = 0). The "current-token writer" head should score
    high here.

  * **Induction score**: for each head, the average attention mass
    placed on positions s such that token x[s-1] == token x[t]
    (the canonical induction-head pattern; Olsson et al. 2022, Bietti
    et al. 2023). Only computed when there is at least one such s.

  * **Copy score**: for each head, conditional on attending to position
    s, what fraction of the OV-circuit output increases the logit of
    token x[s]? We approximate this by W_O @ W_V projected onto the
    unembedding matrix; see Olsson et al. 2022 §3.4.

  * **Attention pattern entropy**: average Shannon entropy of the
    attention distribution per query position; lower = more focused.

  * **Ablation effect**: zero out one head's W_O column and measure
    the increase in next-token loss on the eval batch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .model import TinyTransformer


@dataclass
class DiagnosticOutput:
    """Per-(layer, head) diagnostics for one model on one batch."""
    prev_token: np.ndarray         # (n_layers, n_heads)
    diagonal: np.ndarray           # (n_layers, n_heads)
    induction: np.ndarray          # (n_layers, n_heads) raw mass
    induction_normed: np.ndarray   # (n_layers, n_heads) head mass / uniform mass
    copy_score: np.ndarray         # (n_layers, n_heads)
    pattern_entropy: np.ndarray    # (n_layers, n_heads)
    ablation_loss: np.ndarray      # (n_layers, n_heads)
    base_loss: float


@torch.no_grad()
def attention_pattern_scores(model: TinyTransformer, x: torch.Tensor) -> dict:
    """Compute per-head attention pattern statistics on batch x.

    x: (B, T) long tensor.
    Returns dict with prev_token, diagonal, induction, induction_normed,
    pattern_entropy each shaped (n_layers, n_heads).

    The plain ``induction`` value is the average attention mass placed
    on positions s such that x[s-1] == x[t]. For tokens that appear
    often this can be misleadingly high. ``induction_normed`` divides by
    the *uniform* mass on those positions (i.e. fraction of valid s in
    [1, t-1]) to get a heads-vs-uniform ratio: 1.0 = same as uniform,
    >>1 = head concentrates mass on induction positions.
    """
    model.eval()
    logits, patterns = model(x, return_patterns=True)
    L = len(patterns)
    H = patterns[0].shape[1]
    B, T = x.shape
    device = x.device

    prev_arr = np.zeros((L, H))
    diag_arr = np.zeros((L, H))
    ind_arr = np.zeros((L, H))
    ind_norm_arr = np.zeros((L, H))
    ent_arr = np.zeros((L, H))

    # induction mask: (B, T, T) — for each (q, k=s) position, is x[s-1] == x[t]?
    x_q = x.unsqueeze(2)                      # (B, T, 1)
    x_prev_k = torch.zeros_like(x)            # (B, T) — token at s-1
    x_prev_k[:, 1:] = x[:, :-1]
    x_prev_k_flat = x_prev_k.unsqueeze(1)     # (B, 1, T)
    induction_mask = (x_q == x_prev_k_flat).float()
    s_idx = torch.arange(T, device=device).view(1, 1, T).expand(B, T, T)
    t_idx = torch.arange(T, device=device).view(1, T, 1).expand(B, T, T)
    induction_mask = induction_mask * (s_idx >= 1).float() \
                                    * (s_idx < t_idx).float() \
                                    * (s_idx != t_idx).float()

    # Number of valid induction positions per (b, t)
    n_ind = induction_mask.sum(dim=2)         # (B, T)
    n_avail = (s_idx < t_idx).float().sum(dim=2)  # number of causal-valid positions
    # Uniform mass on induction positions = n_ind / n_avail (when n_avail > 0)
    uniform_mass = torch.where(
        n_avail > 0,
        n_ind / n_avail.clamp(min=1.0),
        torch.zeros_like(n_avail))

    valid_q = n_ind > 0

    for layer_i, P in enumerate(patterns):
        # P: (B, H, T, T) attention weights
        for h in range(H):
            Ph = P[:, h]  # (B, T, T)
            mass_prev = Ph.diagonal(offset=-1, dim1=1, dim2=2).mean().item()
            prev_arr[layer_i, h] = mass_prev
            mass_diag = Ph.diagonal(offset=0, dim1=1, dim2=2).mean().item()
            diag_arr[layer_i, h] = mass_diag
            # raw induction mass
            mass_ind_per_query = (Ph * induction_mask).sum(dim=2)  # (B, T)
            if valid_q.any():
                mass_ind = mass_ind_per_query[valid_q].mean().item()
                # normalised: head's mass on induction positions divided
                # by uniform mass on those positions; >1 means head
                # concentrates on the induction match.
                normed = (mass_ind_per_query[valid_q] /
                          uniform_mass[valid_q].clamp(min=1e-6)).mean().item()
            else:
                mass_ind = 0.0
                normed = 1.0
            ind_arr[layer_i, h] = mass_ind
            ind_norm_arr[layer_i, h] = normed
            P_clamp = Ph.clamp_min(1e-12)
            ent = -(P_clamp * P_clamp.log()).sum(dim=2).mean().item()
            ent_arr[layer_i, h] = ent

    return {
        'prev_token': prev_arr,
        'diagonal': diag_arr,
        'induction': ind_arr,
        'induction_normed': ind_norm_arr,
        'pattern_entropy': ent_arr,
    }


@torch.no_grad()
def head_ablation_loss(model: TinyTransformer, x: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    """Zero each (layer, head)'s W_O and measure delta cross-entropy.

    Returns (n_layers, n_heads) array of (loss_with_head_ablated - base_loss).
    """
    model.eval()
    L = model.cfg.n_layers
    H = model.cfg.n_heads
    base = F.cross_entropy(model(x)[0].reshape(-1, model.cfg.vocab_size),
                           y.reshape(-1)).item()
    out = np.zeros((L, H))
    for li in range(L):
        for h in range(H):
            saved = model.blocks[li].attn.W_O[h].clone()
            model.blocks[li].attn.W_O[h].zero_()
            try:
                ablated = F.cross_entropy(
                    model(x)[0].reshape(-1, model.cfg.vocab_size),
                    y.reshape(-1)
                ).item()
            finally:
                model.blocks[li].attn.W_O[h].copy_(saved)
            out[li, h] = ablated - base
    return out


@torch.no_grad()
def copy_score(model: TinyTransformer) -> np.ndarray:
    """OV-circuit copy score per head, following Olsson et al. 2022.

    For each head we compute   W_E . W_O^h . W_V^h . W_U  (a (V, V)
    matrix). The copy score is the fraction of *diagonal* entries that
    are higher than every off-diagonal entry in that row, i.e. how
    often the OV circuit uniquely up-weights the same token. This is a
    fast proxy: in the original, they require the diagonal to be in the
    top-5 percentile; we use top-1 for sharpness.
    """
    cfg = model.cfg
    W_E = model.tok_emb.weight  # (V, D)
    if model.unembed_W is None:
        W_U = model.tok_emb.weight.T  # (D, V) tied
    else:
        W_U = model.unembed_W
    L = cfg.n_layers
    H = cfg.n_heads
    out = np.zeros((L, H))
    for li in range(L):
        for h in range(H):
            W_V = model.blocks[li].attn.W_V[h]  # (D, dh)
            W_O = model.blocks[li].attn.W_O[h]  # (dh, D)
            OV = W_E @ W_V @ W_O @ W_U          # (V, V)
            # row-wise check: how often is the diagonal the argmax?
            row_argmax = OV.argmax(dim=1)
            diag_idx = torch.arange(OV.shape[0], device=OV.device)
            score = (row_argmax == diag_idx).float().mean().item()
            out[li, h] = score
    return out


def compute_all_diagnostics(model: TinyTransformer, x: torch.Tensor,
                            y: torch.Tensor, do_ablation: bool = True) -> DiagnosticOutput:
    """Compute the full diagnostic suite on (x, y)."""
    pat_stats = attention_pattern_scores(model, x)
    cs = copy_score(model)
    if do_ablation:
        ab = head_ablation_loss(model, x, y)
    else:
        ab = np.zeros_like(cs)
    base = F.cross_entropy(model(x)[0].reshape(-1, model.cfg.vocab_size),
                           y.reshape(-1)).item()
    return DiagnosticOutput(
        prev_token=pat_stats['prev_token'],
        diagonal=pat_stats['diagonal'],
        induction=pat_stats['induction'],
        induction_normed=pat_stats['induction_normed'],
        copy_score=cs,
        pattern_entropy=pat_stats['pattern_entropy'],
        ablation_loss=ab,
        base_loss=base,
    )


__all__ = [
    'DiagnosticOutput', 'attention_pattern_scores',
    'head_ablation_loss', 'copy_score', 'compute_all_diagnostics',
]
