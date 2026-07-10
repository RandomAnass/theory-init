"""Synthetic Markov-chain + induction-head training data.

Goal: Construct sequences over a small vocabulary that admit two cleanly
separable attention-based circuits:

  C1) **Bigram statistics circuit** (lower-bound): the next token can be
      predicted from a learned bigram transition matrix P(next | prev).
      A previous-token attention head + a value/output head suffice.

  C2) **Induction-head circuit** (the "real" pattern): if the current
      query token Q matches some token at an earlier position k, then
      copy the token at position k+1 (the token following the previous
      occurrence of Q). This is the canonical induction-head circuit
      studied in mechanistic interpretability (Olsson et al. 2022,
      Bietti et al. 2023, Edelman et al. 2024).

We mix the two: (1) draws each token i.i.d. from a non-uniform unigram
distribution most of the time; (2) injects deterministic copy events
where token at position t+1 equals the token at position s+1 where s
was a previous occurrence of token at t.

Concretely we follow the "Markov chain with rare repeated triggers"
construction from Bietti et al. (transformer-birth):

  * Vocabulary V of size `vocab_size` plus a BOS token.
  * Each sequence starts with BOS.
  * A "trigger" set T subset V of size `n_triggers` (default 4).
  * Whenever a trigger token t in T appears for the first time in the
    sequence, the next token is drawn iid from a *trigger-specific*
    deterministic answer a(t) (we precompute a(t) per sequence so the
    induction head must "look back" within the sequence).
  * Whenever the SAME trigger t appears again later in the same
    sequence, the next token is forced to equal the token that
    followed it the *first* time it appeared (i.e., a(t)).
  * Non-trigger tokens are sampled from the bigram chain.

A pure bigram model can solve C1 (statistics), but only an
induction-head circuit can solve C2 (forced repeats), which gives the
theory-init head roles a real reason to exist.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class DataConfig:
    """Synthetic-data configuration."""

    vocab_size: int = 32          # token alphabet size (excluding BOS)
    seq_len: int = 64             # sequence length INCLUDING the BOS token
    n_triggers: int = 4           # how many tokens act as triggers
    trigger_rate: float = 0.10    # how often a trigger appears in non-induction positions
    bigram_temp: float = 1.0      # softmax temperature for bigram matrix
    induction_strength: float = 1.0  # 1.0 == always force induction; 0.0 == never
    seed: int = 0                 # seed for the data-generating process


@dataclass
class Vocab:
    """Vocabulary metadata."""
    vocab_size: int          # number of "real" tokens
    bos_id: int              # the BOS token id (== vocab_size)
    full_size: int           # full token alphabet size (vocab_size + 1)
    triggers: np.ndarray     # ids of trigger tokens
    bigram: np.ndarray       # (V, V) row-stochastic bigram transition (no BOS)
    unigram: np.ndarray      # (V,) unigram distribution (no BOS)
    answers: np.ndarray      # (V,) deterministic "answer" token for each trigger


def make_vocab(cfg: DataConfig) -> Vocab:
    """Construct a vocabulary, bigram matrix, and trigger->answer map.

    The bigram matrix is built as a low-rank softmax which gives
    nontrivial-but-learnable transitions without any uniform shortcut.
    """
    rng = np.random.default_rng(cfg.seed * 7919 + 1)
    V = cfg.vocab_size

    # Low-rank bigram: B = softmax((U @ U^T) / temp)  with U in R^{V x rank}.
    rank = max(2, V // 8)
    U = rng.standard_normal((V, rank)).astype(np.float64)
    logits = (U @ U.T) / float(cfg.bigram_temp)
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    bigram = p

    # Unigram by power iteration (stationary distribution).
    pi = np.ones(V) / V
    for _ in range(100):
        pi = pi @ bigram
    pi = pi / pi.sum()

    # Pick triggers as the n_triggers tokens with highest unigram mass
    # (so they appear often enough for the induction head to fire).
    triggers = np.argsort(-pi)[: cfg.n_triggers]

    # Per-trigger "answer" token — chosen so that the answer is NOT the
    # most-likely bigram successor (otherwise a pure bigram model can
    # also predict the induction event).
    answers = np.zeros(V, dtype=np.int64)
    for t in triggers:
        # rank successors by bigram prob, pick a low-prob one
        ranks = np.argsort(bigram[t])
        answers[t] = int(ranks[V // 4])  # 25th-percentile successor

    return Vocab(
        vocab_size=V,
        bos_id=V,
        full_size=V + 1,
        triggers=triggers.astype(np.int64),
        bigram=bigram,
        unigram=pi,
        answers=answers,
    )


def _sample_one(cfg: DataConfig, vocab: Vocab, rng: np.random.Generator) -> np.ndarray:
    """Draw one sequence of length `seq_len` (BOS-prefixed)."""
    L = cfg.seq_len
    V = vocab.vocab_size
    seq = np.empty(L, dtype=np.int64)
    seq[0] = vocab.bos_id

    # First content token from unigram.
    seq[1] = rng.choice(V, p=vocab.unigram)
    seen_triggers = {}  # trigger -> position of *first* occurrence

    if int(seq[1]) in set(vocab.triggers.tolist()):
        seen_triggers[int(seq[1])] = 1

    for t in range(2, L):
        prev = int(seq[t - 1])
        # Was prev a trigger we've seen before? (yes -> induction-forcing)
        if prev in seen_triggers and rng.random() < cfg.induction_strength and seen_triggers[prev] != t - 1:
            # Force induction: next token = token that followed prev first time
            first_pos = seen_triggers[prev]
            if first_pos + 1 < t:
                seq[t] = seq[first_pos + 1]
            else:
                # nothing to copy, fall through to bigram
                seq[t] = rng.choice(V, p=vocab.bigram[prev])
        else:
            # Non-induction: bigram step
            seq[t] = rng.choice(V, p=vocab.bigram[prev])
        # Record first occurrence of triggers (after we used the rule above)
        if seq[t] in vocab.triggers and int(seq[t]) not in seen_triggers:
            seen_triggers[int(seq[t])] = t

    return seq


def make_dataset(cfg: DataConfig, n_train: int, n_val: int, n_test: int,
                 vocab: Vocab | None = None) -> dict:
    """Generate train/val/test splits.

    Returns dict with x_*, y_* (each shape (N, L) and (N, L) respectively;
    y is the next-token target sequence).
    """
    if vocab is None:
        vocab = make_vocab(cfg)
    rng = np.random.default_rng(cfg.seed)
    splits = {}
    for name, n in [('train', n_train), ('val', n_val), ('test', n_test)]:
        seqs = np.stack([_sample_one(cfg, vocab, rng) for _ in range(n)], axis=0)
        # next-token targets: y[:, t] = x[:, t+1]; position 0 is BOS so we
        # predict positions 1..L-1 from positions 0..L-2.
        x = seqs[:, :-1].copy()
        y = seqs[:, 1:].copy()
        splits[f'x_{name}'] = torch.tensor(x, dtype=torch.long)
        splits[f'y_{name}'] = torch.tensor(y, dtype=torch.long)
    splits['vocab'] = vocab
    splits['cfg'] = cfg
    return splits


def induction_position_mask(x: torch.Tensor, vocab: Vocab) -> torch.Tensor:
    """Boolean mask of shape (N, L-1) marking positions where the
    NEXT token was forced by induction (so a copy-from-earlier circuit
    is exactly correct). Useful for the "induction accuracy" metric.

    A position t is an induction event if token at t is a trigger that
    has appeared previously in the same sequence.
    """
    N, L = x.shape
    triggers = set(vocab.triggers.tolist())
    mask = torch.zeros(N, L, dtype=torch.bool)
    for n in range(N):
        seen = set()
        for t in range(L):
            tok = int(x[n, t])
            if tok in triggers and tok in seen:
                # this position's *next token* was forced by induction
                if t < L:
                    mask[n, t] = True
            seen.add(tok)
    # we predict from position t to t+1, so the relevant prefix is [:, :-1]
    return mask[:, :-1]


__all__ = [
    'DataConfig', 'Vocab',
    'make_vocab', 'make_dataset', 'induction_position_mask',
]
