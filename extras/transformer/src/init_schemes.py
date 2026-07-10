"""Three initialization schemes for the tiny transformer.

  1. ``random``  : stock PyTorch random init (Kaiming/Xavier-like).
  2. ``identity``: stability-preserving baseline. Token & position
                   embeddings random; *attention output is small*
                   (W_O scaled down) so the residual stream is
                   approximately preserved at t=0; MLP also small.
                   No head-role assignment.
  3. ``head_theory`` : prescribes per-head functional roles.

       Layer 1, head 0 = "previous-token" head:
           - W_Q maps the *position* component to a "look-back-by-one"
             query direction.
           - W_K maps the *position* component to a matching key direction
             so that softmax(Q K^T) = shifted-identity (each query
             attends to the previous position).
           - W_V is the identity on the token-embedding subspace
             so the value carries the token at position t-1.
           - W_O writes that into the residual stream.

       Layer 1, head 1 = "current-token-tag" head: writes a tag of the
           current token to a reserved subspace (acts like a "key
           preview" for the induction head).

       Layer 2, head 0 = "induction" head:
           - W_Q reads the current-token tag + current-position info,
           - W_K reads the previous-token tag (written by L1 H0) at every
             earlier position, so positions where the previous token
             matched the *current* query token light up,
           - W_V reads the current-token tag at those earlier positions
             (which is the token AFTER the previous occurrence of Q),
             so the attention copies the right answer.
           - W_O writes into the residual stream so the unembed picks
             up the copied token.

       All other heads = "padding": small random.

Soft variant: W = epsilon_random * W_random + (1 - epsilon_random) * W_theory.
We keep the theory backbone with small i.i.d. noise.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from .model import ModelConfig, TinyTransformer

logger = logging.getLogger(__name__)


# ============================================================
# Random / identity baselines
# ============================================================

def _kaiming_(t: torch.Tensor, scale: float = 1.0):
    fan_in = t.shape[-2] if t.ndim >= 2 else t.shape[-1]
    std = scale * math.sqrt(2.0 / fan_in)
    with torch.no_grad():
        t.normal_(0.0, std)


def _xavier_(t: torch.Tensor, scale: float = 1.0):
    fan_in = t.shape[-2] if t.ndim >= 2 else t.shape[-1]
    fan_out = t.shape[-1] if t.ndim >= 2 else t.shape[-1]
    std = scale * math.sqrt(2.0 / (fan_in + fan_out))
    with torch.no_grad():
        t.normal_(0.0, std)


def _normal_into_(target: torch.Tensor, std: float, generator: torch.Generator):
    """Sample a tensor on CPU with the given generator and copy into ``target``.

    This makes init device-agnostic: the generator stays on CPU but the
    target may be on CUDA.
    """
    with torch.no_grad():
        sample = torch.empty(target.shape, dtype=torch.float32)
        sample.normal_(0.0, std, generator=generator)
        target.copy_(sample.to(target.device, dtype=target.dtype))


def _fill_into_(target: torch.Tensor, value: float):
    with torch.no_grad():
        target.fill_(value)


def _zero_into_(target: torch.Tensor):
    with torch.no_grad():
        target.zero_()


def _copy_into_(target: torch.Tensor, source: torch.Tensor):
    with torch.no_grad():
        target.copy_(source.to(target.device, dtype=target.dtype))


def init_random(model: TinyTransformer, seed: int):
    """Stock random init. Kaiming for projection matrices, small embedding.

    All sampling is done with a CPU generator and then copied into the
    model parameters; this works regardless of whether the model lives on
    CPU or CUDA.
    """
    g = torch.Generator(device='cpu').manual_seed(seed)
    cfg = model.cfg

    _normal_into_(model.tok_emb.weight, 0.02, g)
    if model.pos_emb is not None:
        _normal_into_(model.pos_emb.weight, 0.02, g)
    for blk in model.blocks:
        for W in (blk.attn.W_Q, blk.attn.W_K, blk.attn.W_V):
            std = math.sqrt(2.0 / W.shape[1])
            _normal_into_(W, std, g)
        std_O = math.sqrt(2.0 / blk.attn.W_O.shape[1])
        _normal_into_(blk.attn.W_O, std_O, g)
        _zero_into_(blk.attn.b_O)
        if blk.mlp is not None:
            fc1, fc2 = blk.mlp.fc1, blk.mlp.fc2
            _normal_into_(fc1.weight, math.sqrt(2.0 / fc1.weight.shape[1]), g)
            _zero_into_(fc1.bias)
            _normal_into_(fc2.weight, math.sqrt(2.0 / fc2.weight.shape[1]), g)
            _zero_into_(fc2.bias)
        _fill_into_(blk.ln1.weight, 1.0); _zero_into_(blk.ln1.bias)
        if blk.ln2 is not None:
            _fill_into_(blk.ln2.weight, 1.0); _zero_into_(blk.ln2.bias)
    _fill_into_(model.ln_f.weight, 1.0); _zero_into_(model.ln_f.bias)
    if model.unembed_W is not None:
        _normal_into_(model.unembed_W, math.sqrt(2.0 / cfg.d_model), g)
    _zero_into_(model.unembed_b)


def init_identity(model: TinyTransformer, seed: int, sigma: float = 0.01):
    """'Identity-ish' init: residual stream approximately preserved at t=0.

    All attention output projections W_O and all MLP weights are scaled
    down to a tiny multiple, so each residual block adds a small noise
    perturbation only. No head-role assignment. The token+position
    embeddings still have to be random so the model has anything to
    work with.
    """
    g = torch.Generator(device='cpu').manual_seed(seed + 9001)
    cfg = model.cfg

    _normal_into_(model.tok_emb.weight, 0.02, g)
    if model.pos_emb is not None:
        _normal_into_(model.pos_emb.weight, 0.02, g)
    for blk in model.blocks:
        for W in (blk.attn.W_Q, blk.attn.W_K, blk.attn.W_V):
            _normal_into_(W, sigma, g)
        _normal_into_(blk.attn.W_O, sigma, g)
        _zero_into_(blk.attn.b_O)
        if blk.mlp is not None:
            fc1, fc2 = blk.mlp.fc1, blk.mlp.fc2
            _normal_into_(fc1.weight, sigma, g); _zero_into_(fc1.bias)
            _normal_into_(fc2.weight, sigma, g); _zero_into_(fc2.bias)
        _fill_into_(blk.ln1.weight, 1.0); _zero_into_(blk.ln1.bias)
        if blk.ln2 is not None:
            _fill_into_(blk.ln2.weight, 1.0); _zero_into_(blk.ln2.bias)
    _fill_into_(model.ln_f.weight, 1.0); _zero_into_(model.ln_f.bias)
    if model.unembed_W is not None:
        _normal_into_(model.unembed_W, math.sqrt(2.0 / cfg.d_model), g)
    _zero_into_(model.unembed_b)


# ============================================================
# Head-theory init
# ============================================================

@dataclass
class HeadTheoryConfig:
    epsilon: float = 0.05      # random perturbation strength on the theory
    pad_sigma: float = 0.02    # std of the small-random padding heads
    use_mlp_random: bool = True  # MLP gets random init regardless
    head_strength: float = 1.0   # scale on the theory weight columns
    role_assignment: str = 'standard'  # 'standard' | 'scrambled' | 'permuted'


def _split_d_model(d_model: int, n_blocks: int = 3):
    """Carve d_model into 3 contiguous bands: pos band, tok band, scratch.

    For head-theory init we use a structured embedding so we can write
    "positional" and "token-id" features into separate residual subspaces.
    """
    assert d_model >= 16
    pos_dim = d_model // 4
    tok_dim = d_model // 2
    scratch_dim = d_model - pos_dim - tok_dim
    return pos_dim, tok_dim, scratch_dim


def _structured_embeddings(model: TinyTransformer, g: torch.Generator):
    """Replace tok_emb and pos_emb with structured embeddings:

    pos_emb writes a unique signal into the *pos band* (sinusoidal).
    tok_emb writes a unique signal into the *tok band* (one-hot-like
       low-dimensional spread).
    The scratch band starts at zero and is used by the heads.

    Note: even with structured embeddings, the *padding heads* are small
    random — only the prescribed heads exploit the structure.
    """
    cfg = model.cfg
    D = cfg.d_model
    V = cfg.vocab_size
    T = cfg.seq_len
    pos_dim, tok_dim, scratch_dim = _split_d_model(D)

    # All math is done on CPU, then copied into the (possibly CUDA) parameters.
    tok_W = torch.zeros(V, D)
    tok_band = torch.empty(V, tok_dim).normal_(0.0, 1.0, generator=g)
    tok_band = tok_band / (tok_band.norm(dim=1, keepdim=True) + 1e-8)
    tok_W[:, pos_dim:pos_dim + tok_dim] = tok_band
    _copy_into_(model.tok_emb.weight, tok_W * 0.5)

    if model.pos_emb is not None:
        pos_W = torch.zeros(T, D)
        t = torch.arange(T, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, pos_dim, 2, dtype=torch.float32) *
                        -(math.log(10000.0) / pos_dim))
        pos_W[:, 0:pos_dim:2] = torch.sin(t * div)
        pos_W[:, 1:pos_dim:2] = torch.cos(t * div)
        _copy_into_(model.pos_emb.weight, pos_W * 0.5)

    return pos_dim, tok_dim, scratch_dim


def init_head_theory(
    model: TinyTransformer,
    seed: int,
    cfg_theory: HeadTheoryConfig | None = None,
):
    """Prescribe per-head roles in a 2-layer transformer.

    Convention used:
        Layer 0: head 0 = previous-token head; head 1 = current-tok writer;
                 heads 2..H-1 = small random padding.
        Layer 1: head 0 = induction head; heads 1..H-1 = small random padding.

    All sampling is done on CPU; the result is copied into model
    parameters (which may live on CUDA).
    """
    if cfg_theory is None:
        cfg_theory = HeadTheoryConfig()
    g = torch.Generator(device='cpu').manual_seed(seed + 12345)
    cfg = model.cfg
    assert cfg.n_layers >= 2, "head-theory init requires >=2 layers"

    # --- structured embeddings ---
    pos_dim, tok_dim, scratch_dim = _structured_embeddings(model, g)
    pos_band = slice(0, pos_dim)
    tok_band = slice(pos_dim, pos_dim + tok_dim)
    scratch_band = slice(pos_dim + tok_dim, cfg.d_model)

    D = cfg.d_model
    H = cfg.n_heads
    dh = cfg.d_head
    eps = cfg_theory.epsilon
    pad_sigma = cfg_theory.pad_sigma
    s = cfg_theory.head_strength

    # role assignment
    if cfg_theory.role_assignment == 'scrambled':
        # randomise WHICH head index gets which role (negative control)
        l1_perm = torch.randperm(H, generator=g).tolist()
        l2_perm = torch.randperm(H, generator=g).tolist()
        L1_PREV = l1_perm[0]
        L1_CURRENT = l1_perm[1] if H > 1 else l1_perm[0]
        L2_INDUCTION = l2_perm[0]
    else:
        L1_PREV = 0
        L1_CURRENT = 1
        L2_INDUCTION = 0

    # ============================================================
    # Layer 1 — build CPU tensors first
    # ============================================================
    blk1 = model.blocks[0]
    # Padding-noise initialisation for ALL heads on CPU
    L1_Q = torch.empty(H, D, dh).normal_(0, pad_sigma, generator=g)
    L1_K = torch.empty(H, D, dh).normal_(0, pad_sigma, generator=g)
    L1_V = torch.empty(H, D, dh).normal_(0, pad_sigma, generator=g)
    L1_O = torch.empty(H, dh, D).normal_(0, pad_sigma, generator=g)

    # ---- L1 head 0: previous-token head ----
    # We use the sinusoidal phase-shift trick: q_t = pos_{t-1} so that
    # <q_t, k_s> = cos(omega(t-1-s)) peaks at s = t-1.
    Q1 = torch.zeros(D, dh)
    K1 = torch.zeros(D, dh)
    V1 = torch.zeros(D, dh)
    n_pairs = min(dh // 2, pos_dim // 2)
    for p in range(n_pairs):
        col_sin = 2 * p
        col_cos = 2 * p + 1
        if col_cos >= pos_dim:
            break
        div = math.exp((2 * p) * -(math.log(10000.0) / pos_dim))
        phi = 1.0 * div
        K1[col_sin, 2 * p] = 1.0
        K1[col_cos, 2 * p + 1] = 1.0
        cphi, sphi = math.cos(phi), math.sin(phi)
        Q1[col_sin, 2 * p] =  cphi
        Q1[col_cos, 2 * p] = -sphi
        Q1[col_sin, 2 * p + 1] =  sphi
        Q1[col_cos, 2 * p + 1] =  cphi
    V1[tok_band, :] = torch.empty(tok_dim, dh).normal_(0.0, 1.0, generator=g)
    V1[tok_band, :] = V1[tok_band, :] / (V1[tok_band, :].norm() / math.sqrt(dh) + 1e-8)
    O1 = torch.zeros(dh, D)
    scratch_start = scratch_band.start
    scratch_end = scratch_band.stop
    scratch_w = scratch_end - scratch_start
    for k in range(min(dh, scratch_w)):
        O1[k, scratch_start + k] = 1.0

    # Soft-mix with random padding
    rndQ = torch.empty(D, dh).normal_(0, pad_sigma, generator=g)
    rndK = torch.empty(D, dh).normal_(0, pad_sigma, generator=g)
    rndV = torch.empty(D, dh).normal_(0, pad_sigma, generator=g)
    rndO = torch.empty(dh, D).normal_(0, pad_sigma, generator=g)
    L1_Q[L1_PREV] = (1 - eps) * (s * Q1) + eps * rndQ
    L1_K[L1_PREV] = (1 - eps) * (s * K1) + eps * rndK
    L1_V[L1_PREV] = (1 - eps) * (s * V1) + eps * rndV
    L1_O[L1_PREV] = (1 - eps) * (s * O1) + eps * rndO

    # ---- L1 head 1: current-token writer ----
    if H > 1:
        Q2 = torch.zeros(D, dh)
        K2 = torch.zeros(D, dh)
        V2 = torch.zeros(D, dh)
        for p in range(n_pairs):
            col_sin = 2 * p
            col_cos = 2 * p + 1
            if col_cos >= pos_dim:
                break
            Q2[col_sin, 2 * p] = 1.0
            Q2[col_cos, 2 * p + 1] = 1.0
            K2[col_sin, 2 * p] = 1.0
            K2[col_cos, 2 * p + 1] = 1.0
        V2[tok_band, :] = torch.empty(tok_dim, dh).normal_(0.0, 1.0, generator=g)
        V2[tok_band, :] = V2[tok_band, :] / (V2[tok_band, :].norm() / math.sqrt(dh) + 1e-8)
        O2 = torch.zeros(dh, D)
        second_start = scratch_start + dh
        for k in range(dh):
            if second_start + k < D:
                O2[k, second_start + k] = 1.0
        rndQ = torch.empty(D, dh).normal_(0, pad_sigma, generator=g)
        rndK = torch.empty(D, dh).normal_(0, pad_sigma, generator=g)
        rndV = torch.empty(D, dh).normal_(0, pad_sigma, generator=g)
        rndO = torch.empty(dh, D).normal_(0, pad_sigma, generator=g)
        L1_Q[L1_CURRENT] = (1 - eps) * (s * Q2) + eps * rndQ
        L1_K[L1_CURRENT] = (1 - eps) * (s * K2) + eps * rndK
        L1_V[L1_CURRENT] = (1 - eps) * (s * V2) + eps * rndV
        L1_O[L1_CURRENT] = (1 - eps) * (s * O2) + eps * rndO

    _copy_into_(blk1.attn.W_Q, L1_Q)
    _copy_into_(blk1.attn.W_K, L1_K)
    _copy_into_(blk1.attn.W_V, L1_V)
    _copy_into_(blk1.attn.W_O, L1_O)
    _zero_into_(blk1.attn.b_O)

    if blk1.mlp is not None and cfg_theory.use_mlp_random:
        _normal_into_(blk1.mlp.fc1.weight, math.sqrt(2.0 / blk1.mlp.fc1.weight.shape[1]), g)
        _zero_into_(blk1.mlp.fc1.bias)
        _normal_into_(blk1.mlp.fc2.weight, math.sqrt(2.0 / blk1.mlp.fc2.weight.shape[1]), g)
        _zero_into_(blk1.mlp.fc2.bias)
    _fill_into_(blk1.ln1.weight, 1.0); _zero_into_(blk1.ln1.bias)
    if blk1.ln2 is not None:
        _fill_into_(blk1.ln2.weight, 1.0); _zero_into_(blk1.ln2.bias)

    # ============================================================
    # Layer 2 — induction head
    # ============================================================
    blk2 = model.blocks[1]
    L2_Q = torch.empty(H, D, dh).normal_(0, pad_sigma, generator=g)
    L2_K = torch.empty(H, D, dh).normal_(0, pad_sigma, generator=g)
    L2_V = torch.empty(H, D, dh).normal_(0, pad_sigma, generator=g)
    L2_O = torch.empty(H, dh, D).normal_(0, pad_sigma, generator=g)

    Q3 = torch.zeros(D, dh)
    K3 = torch.zeros(D, dh)
    V3 = torch.zeros(D, dh)
    sb2_start = scratch_start + dh
    if sb2_start + dh > D:
        sb2_start = scratch_start
    for k in range(min(dh, D - sb2_start)):
        Q3[sb2_start + k, k] = 1.0
    for k in range(min(dh, D - scratch_start)):
        K3[scratch_start + k, k] = 1.0
    for k in range(min(dh, D - sb2_start)):
        V3[sb2_start + k, k] = 1.0
    O3 = torch.zeros(dh, D)
    proj = torch.empty(dh, tok_dim).normal_(0, 1.0, generator=g)
    proj = proj / (proj.norm() / math.sqrt(tok_dim) + 1e-8)
    O3[:, tok_band] = proj
    rndQ = torch.empty(D, dh).normal_(0, pad_sigma, generator=g)
    rndK = torch.empty(D, dh).normal_(0, pad_sigma, generator=g)
    rndV = torch.empty(D, dh).normal_(0, pad_sigma, generator=g)
    rndO = torch.empty(dh, D).normal_(0, pad_sigma, generator=g)
    L2_Q[L2_INDUCTION] = (1 - eps) * (s * Q3) + eps * rndQ
    L2_K[L2_INDUCTION] = (1 - eps) * (s * K3) + eps * rndK
    L2_V[L2_INDUCTION] = (1 - eps) * (s * V3) + eps * rndV
    L2_O[L2_INDUCTION] = (1 - eps) * (s * O3) + eps * rndO

    _copy_into_(blk2.attn.W_Q, L2_Q)
    _copy_into_(blk2.attn.W_K, L2_K)
    _copy_into_(blk2.attn.W_V, L2_V)
    _copy_into_(blk2.attn.W_O, L2_O)
    _zero_into_(blk2.attn.b_O)

    if blk2.mlp is not None and cfg_theory.use_mlp_random:
        _normal_into_(blk2.mlp.fc1.weight, math.sqrt(2.0 / blk2.mlp.fc1.weight.shape[1]), g)
        _zero_into_(blk2.mlp.fc1.bias)
        _normal_into_(blk2.mlp.fc2.weight, math.sqrt(2.0 / blk2.mlp.fc2.weight.shape[1]), g)
        _zero_into_(blk2.mlp.fc2.bias)
    _fill_into_(blk2.ln1.weight, 1.0); _zero_into_(blk2.ln1.bias)
    if blk2.ln2 is not None:
        _fill_into_(blk2.ln2.weight, 1.0); _zero_into_(blk2.ln2.bias)

    # ============================================================
    # Output head — random
    # ============================================================
    _fill_into_(model.ln_f.weight, 1.0); _zero_into_(model.ln_f.bias)
    if model.unembed_W is not None:
        _normal_into_(model.unembed_W, math.sqrt(2.0 / cfg.d_model), g)
    _zero_into_(model.unembed_b)


def init_model(model: TinyTransformer, scheme: str, seed: int,
               head_theory: HeadTheoryConfig | None = None):
    """Dispatch to the right init scheme."""
    if scheme == 'random':
        init_random(model, seed)
    elif scheme == 'identity':
        init_identity(model, seed)
    elif scheme == 'head_theory':
        init_head_theory(model, seed, head_theory)
    elif scheme == 'head_theory_scrambled':
        cfg_t = head_theory or HeadTheoryConfig()
        cfg_t = HeadTheoryConfig(**{**cfg_t.__dict__, 'role_assignment': 'scrambled'})
        init_head_theory(model, seed, cfg_t)
    else:
        raise ValueError(f"unknown init scheme: {scheme}")


__all__ = [
    'init_random', 'init_identity', 'init_head_theory', 'init_model',
    'HeadTheoryConfig',
]
