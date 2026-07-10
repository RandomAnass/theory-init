"""Tiny decoder-only transformer with explicit per-head matrices.

Design choices (kept deliberately simple to support clean diagnostics):

  * Pre-norm: y = x + Attn(LN(x)); y = y + MLP(LN(y))
  * Each head has its own (Q, K, V, O_h) matrices stored separately so
    we can ablate / swap individual heads.
  * Token + learned positional embeddings (sinusoidal optional).
  * Output is a tied or untied linear head over the vocabulary.

The forward pass exposes per-head attention patterns so we can compute
circuit diagnostics (previous-token score, induction score, etc.).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 33           # full alphabet (incl. BOS)
    seq_len: int = 64              # max sequence length
    d_model: int = 64
    n_heads: int = 4               # heads per layer
    d_head: int = 16               # = d_model // n_heads usually
    n_layers: int = 2
    use_mlp: bool = True
    mlp_mult: int = 4              # d_mlp = mlp_mult * d_model
    pos_embed: str = 'learned'     # 'learned' or 'sinusoidal'
    tie_unembed: bool = False      # if True, share W_E.T = W_U
    pre_norm: bool = True
    attn_dropout: float = 0.0
    resid_dropout: float = 0.0
    init_scale: float = 1.0        # scale on default random init
    layer_norm_eps: float = 1e-5


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with explicit per-head buffers.

    Stores W_Q, W_K, W_V as (n_heads, d_model, d_head) and W_O as
    (n_heads, d_head, d_model) so each head's role can be inspected
    or replaced individually.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_head * cfg.n_heads == cfg.d_model, (
            f"n_heads * d_head must equal d_model, got {cfg.n_heads}*{cfg.d_head} != {cfg.d_model}"
        )
        self.cfg = cfg
        # Default to small random; an init scheme will overwrite these.
        self.W_Q = nn.Parameter(torch.zeros(cfg.n_heads, cfg.d_model, cfg.d_head))
        self.W_K = nn.Parameter(torch.zeros(cfg.n_heads, cfg.d_model, cfg.d_head))
        self.W_V = nn.Parameter(torch.zeros(cfg.n_heads, cfg.d_model, cfg.d_head))
        self.W_O = nn.Parameter(torch.zeros(cfg.n_heads, cfg.d_head, cfg.d_model))
        self.b_O = nn.Parameter(torch.zeros(cfg.d_model))
        # Initialise to small Gaussian so the model is usable without an init pass
        with torch.no_grad():
            for W in (self.W_Q, self.W_K, self.W_V, self.W_O):
                W.normal_(0.0, 0.02)
        # Causal mask buffer.
        mask = torch.ones(cfg.seq_len, cfg.seq_len, dtype=torch.bool).tril()
        self.register_buffer('causal_mask', mask, persistent=False)
        self.attn_dropout = nn.Dropout(cfg.attn_dropout)
        self.resid_dropout = nn.Dropout(cfg.resid_dropout)

    def forward(self, x: torch.Tensor, return_patterns: bool = False):
        """x: (B, T, d_model). Returns (out, patterns_or_None).

        patterns: (B, n_heads, T, T) of softmax attention scores.
        """
        B, T, D = x.shape
        H, dh = self.cfg.n_heads, self.cfg.d_head
        # (B, T, H, dh)
        q = torch.einsum('btd,hdk->bhtk', x, self.W_Q)
        k = torch.einsum('btd,hdk->bhtk', x, self.W_K)
        v = torch.einsum('btd,hdk->bhtk', x, self.W_V)
        # attention scores
        scale = 1.0 / math.sqrt(dh)
        scores = torch.einsum('bhqk,bhsk->bhqs', q, k) * scale  # (B, H, T_q, T_k)
        mask = self.causal_mask[:T, :T]
        scores = scores.masked_fill(~mask, float('-inf'))
        patterns = F.softmax(scores, dim=-1)
        patterns = self.attn_dropout(patterns)
        # weighted values
        attn_out = torch.einsum('bhqs,bhsk->bhqk', patterns, v)  # (B, H, T, dh)
        # output projection per head + sum
        out = torch.einsum('bhqk,hkd->bqd', attn_out, self.W_O)
        out = out + self.b_O
        out = self.resid_dropout(out)
        if return_patterns:
            return out, patterns
        return out, None


class MLPBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d_mlp = cfg.mlp_mult * cfg.d_model
        self.fc1 = nn.Linear(cfg.d_model, d_mlp)
        self.fc2 = nn.Linear(d_mlp, cfg.d_model)
        self.act = nn.GELU()

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.ln1 = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.attn = CausalSelfAttention(cfg)
        if cfg.use_mlp:
            self.ln2 = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
            self.mlp = MLPBlock(cfg)
        else:
            self.ln2 = None
            self.mlp = None

    def forward(self, x, return_patterns=False):
        if self.cfg.pre_norm:
            attn_out, pat = self.attn(self.ln1(x), return_patterns=return_patterns)
            x = x + attn_out
            if self.mlp is not None:
                x = x + self.mlp(self.ln2(x))
        else:
            attn_out, pat = self.attn(x, return_patterns=return_patterns)
            x = self.ln1(x + attn_out)
            if self.mlp is not None:
                x = self.ln2(x + self.mlp(x))
        return x, pat


class TinyTransformer(nn.Module):
    """Tiny decoder-only transformer."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.pos_embed == 'learned':
            self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model)
        elif cfg.pos_embed == 'sinusoidal':
            pe = torch.zeros(cfg.seq_len, cfg.d_model)
            pos = torch.arange(0, cfg.seq_len).unsqueeze(1)
            div = torch.exp(torch.arange(0, cfg.d_model, 2) * -(math.log(10000.0) / cfg.d_model))
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer('pos_emb_buf', pe, persistent=True)
            self.pos_emb = None
        else:
            raise ValueError(cfg.pos_embed)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        if cfg.tie_unembed:
            self.unembed_W = None  # use tok_emb.T
            self.unembed_b = nn.Parameter(torch.zeros(cfg.vocab_size))
        else:
            self.unembed_W = nn.Parameter(torch.zeros(cfg.d_model, cfg.vocab_size))
            with torch.no_grad():
                self.unembed_W.normal_(0.0, 0.02)
            self.unembed_b = nn.Parameter(torch.zeros(cfg.vocab_size))

    def forward(self, x: torch.Tensor, return_patterns: bool = False):
        """x: (B, T) long. Returns logits (B, T, V) and optionally
        a list of (B, n_heads, T, T) per-layer attention patterns."""
        B, T = x.shape
        tok = self.tok_emb(x)
        if self.cfg.pos_embed == 'learned':
            pos_ids = torch.arange(T, device=x.device)
            pos = self.pos_emb(pos_ids).unsqueeze(0).expand(B, -1, -1)
        else:
            pos = self.pos_emb_buf[:T].unsqueeze(0).expand(B, -1, -1)
        h = tok + pos
        patterns = []
        for blk in self.blocks:
            h, pat = blk(h, return_patterns=return_patterns)
            if return_patterns:
                patterns.append(pat)
        h = self.ln_f(h)
        if self.cfg.tie_unembed:
            logits = h @ self.tok_emb.weight.T + self.unembed_b
        else:
            logits = h @ self.unembed_W + self.unembed_b
        if return_patterns:
            return logits, patterns
        return logits, None

    # ---- parameter helpers ----

    def to_param_dict(self):
        """Return a flat dict of all named parameter tensors as a dict."""
        return {n: p.detach().clone() for n, p in self.named_parameters()}

    def load_param_dict(self, d):
        with torch.no_grad():
            for n, p in self.named_parameters():
                if n in d:
                    p.copy_(d[n].to(p.device, dtype=p.dtype))

    def parameter_l2(self):
        return float(sum((p**2).sum().item() for p in self.parameters()))


def build_model(cfg: ModelConfig) -> TinyTransformer:
    return TinyTransformer(cfg)


__all__ = [
    'ModelConfig', 'CausalSelfAttention', 'MLPBlock', 'Block',
    'TinyTransformer', 'build_model',
]
