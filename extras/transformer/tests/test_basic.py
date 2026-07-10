"""Unit tests for the tiny-transformer THEORY-INIT pieces.

Run with:  pytest tests/  (or python -m pytest tests/)
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import DataConfig, make_vocab, make_dataset, induction_position_mask
from src.model import ModelConfig, build_model
from src.init_schemes import init_model, HeadTheoryConfig
from src.lmc import (
    model_to_pdict, pdict_diff_l2, apply_head_perm, find_head_perms,
    identity_match_rate, barrier_curve,
)
from src.circuit_diagnostics import compute_all_diagnostics


def _tiny_cfgs():
    dcfg = DataConfig(vocab_size=8, seq_len=16, n_triggers=2, seed=0)
    mcfg = ModelConfig(vocab_size=9, seq_len=15, d_model=32, n_heads=2, d_head=16,
                       n_layers=2, use_mlp=True, mlp_mult=2, pos_embed='learned')
    return dcfg, mcfg


def test_vocab_and_data():
    dcfg, _ = _tiny_cfgs()
    vocab = make_vocab(dcfg)
    assert vocab.vocab_size == 8
    assert vocab.full_size == 9
    assert vocab.bos_id == 8
    assert vocab.bigram.shape == (8, 8)
    assert np.allclose(vocab.bigram.sum(axis=1), 1.0)
    assert vocab.triggers.shape == (2,)
    assert vocab.unigram.shape == (8,)

    splits = make_dataset(dcfg, n_train=10, n_val=4, n_test=4, vocab=vocab)
    assert splits['x_train'].shape == (10, 15)
    assert splits['y_train'].shape == (10, 15)
    # First column should be BOS
    assert (splits['x_train'][:, 0] == vocab.bos_id).all()
    # Targets are the next-token shift
    # y[:, t] should be x[:, t+1] for the original (BOS-prefixed) sequence
    # Since we built x = seq[:, :-1] and y = seq[:, 1:], shapes line up.

    # Induction mask should be all-False rarely-True; mask is over
    # *next-token* positions so it has shape (N, L-1).
    mask = induction_position_mask(splits['x_train'], vocab)
    assert mask.shape == (10, 14), f"got {mask.shape}"


def test_model_forward():
    _, mcfg = _tiny_cfgs()
    m = build_model(mcfg)
    x = torch.randint(0, mcfg.vocab_size, (4, mcfg.seq_len))
    logits, patterns = m(x, return_patterns=True)
    assert logits.shape == (4, mcfg.seq_len, mcfg.vocab_size)
    assert len(patterns) == mcfg.n_layers
    # patterns should be (B, H, T, T) with rows summing to 1
    for P in patterns:
        assert P.shape == (4, mcfg.n_heads, mcfg.seq_len, mcfg.seq_len)
        # rows sum to 1 along causal valid entries
        sums = P.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-4)


def test_init_random_reproducible():
    _, mcfg = _tiny_cfgs()
    m1 = build_model(mcfg); init_model(m1, 'random', seed=42)
    m2 = build_model(mcfg); init_model(m2, 'random', seed=42)
    p1 = model_to_pdict(m1); p2 = model_to_pdict(m2)
    for k in p1:
        assert torch.allclose(p1[k], p2[k]), f"{k} not reproducible"


def test_init_random_different_seeds():
    _, mcfg = _tiny_cfgs()
    m1 = build_model(mcfg); init_model(m1, 'random', seed=0)
    m2 = build_model(mcfg); init_model(m2, 'random', seed=1)
    p1 = model_to_pdict(m1); p2 = model_to_pdict(m2)
    d = pdict_diff_l2(p1, p2)
    assert d > 0.1


def test_head_theory_pre_alignment():
    """Two HEAD-THEORY-init nets with different seeds should be much
    closer at t=0 than two random-init nets, because Stage-2-equivalent
    head roles are pinned to identical slots."""
    _, mcfg = _tiny_cfgs()
    ht = HeadTheoryConfig(epsilon=0.05, pad_sigma=0.02)
    # head-theory pair
    m1 = build_model(mcfg); init_model(m1, 'head_theory', seed=0, head_theory=ht)
    m2 = build_model(mcfg); init_model(m2, 'head_theory', seed=1, head_theory=ht)
    d_ht = pdict_diff_l2(model_to_pdict(m1), model_to_pdict(m2))
    # random pair
    m1r = build_model(mcfg); init_model(m1r, 'random', seed=0)
    m2r = build_model(mcfg); init_model(m2r, 'random', seed=1)
    d_rand = pdict_diff_l2(model_to_pdict(m1r), model_to_pdict(m2r))
    # head-theory should be markedly closer
    print(f"d_random={d_rand:.3f}  d_ht={d_ht:.3f}")
    assert d_ht < d_rand, "HEAD-THEORY init should produce closer init than random"


def test_apply_head_perm_inverse():
    """Applying a permutation and then its inverse should restore."""
    _, mcfg = _tiny_cfgs()
    m = build_model(mcfg); init_model(m, 'random', seed=7)
    p = model_to_pdict(m)
    H = mcfg.n_heads
    rng = np.random.default_rng(0)
    perms = [rng.permutation(H), rng.permutation(H)]
    perm_inv = [np.argsort(pi) for pi in perms]
    p_perm = apply_head_perm(p, perms)
    p_back = apply_head_perm(p_perm, perm_inv)
    for k in p:
        if k in p_back:
            assert torch.allclose(p[k], p_back[k], atol=1e-5), f"perm inversion failed for {k}"


def test_head_matching_finds_planted_perm():
    """If we permute net B's heads with a known perm, head matching
    should find it."""
    _, mcfg = _tiny_cfgs()
    m = build_model(mcfg); init_model(m, 'random', seed=3)
    pa = model_to_pdict(m)
    rng = np.random.default_rng(5)
    perms_planted = [rng.permutation(mcfg.n_heads) for _ in range(mcfg.n_layers)]
    pb = apply_head_perm(pa, perms_planted)
    # find the perm that re-aligns B to A. It should be the inverse of the planted perm.
    found = find_head_perms(pa, pb, n_layers=mcfg.n_layers)
    expected_inv = [np.argsort(pi) for pi in perms_planted]
    for f, e in zip(found, expected_inv):
        assert (f == e).all(), f"head matching failed: found={f} expected={e}"


def test_diagnostics_run():
    _, mcfg = _tiny_cfgs()
    m = build_model(mcfg); init_model(m, 'random', seed=0)
    x = torch.randint(0, mcfg.vocab_size, (8, mcfg.seq_len))
    y = torch.randint(0, mcfg.vocab_size, (8, mcfg.seq_len))
    out = compute_all_diagnostics(m, x, y, do_ablation=True)
    assert out.prev_token.shape == (mcfg.n_layers, mcfg.n_heads)
    assert out.diagonal.shape == (mcfg.n_layers, mcfg.n_heads)
    assert out.induction.shape == (mcfg.n_layers, mcfg.n_heads)
    assert out.copy_score.shape == (mcfg.n_layers, mcfg.n_heads)
    assert out.ablation_loss.shape == (mcfg.n_layers, mcfg.n_heads)
    # all probs in [0, 1]
    for arr in (out.prev_token, out.diagonal, out.induction):
        assert (arr >= 0).all() and (arr <= 1.001).all()


def test_barrier_curve_endpoints_match():
    _, mcfg = _tiny_cfgs()
    m = build_model(mcfg); init_model(m, 'random', seed=0)
    pa = model_to_pdict(m)
    init_model(m, 'random', seed=1)
    pb = model_to_pdict(m)
    x = torch.randint(0, mcfg.vocab_size, (16, mcfg.seq_len))
    y = torch.randint(0, mcfg.vocab_size, (16, mcfg.seq_len))
    naive_b, curve, alphas = barrier_curve(m, pa, pb, x, y, device='cpu',
                                            n_alphas=5, batch_size=16)
    assert len(curve) == 5
    assert alphas[0] == 0.0 and alphas[-1] == 1.0
    # endpoints are loss at A and B; barrier is max - mean(endpoints) >= 0
    assert curve[0] > 0 and curve[-1] > 0
    assert naive_b >= -1e-6


if __name__ == '__main__':
    test_vocab_and_data();             print("test_vocab_and_data OK")
    test_model_forward();               print("test_model_forward OK")
    test_init_random_reproducible();    print("test_init_random_reproducible OK")
    test_init_random_different_seeds(); print("test_init_random_different_seeds OK")
    test_head_theory_pre_alignment();   print("test_head_theory_pre_alignment OK")
    test_apply_head_perm_inverse();     print("test_apply_head_perm_inverse OK")
    test_head_matching_finds_planted_perm(); print("test_head_matching_finds_planted_perm OK")
    test_diagnostics_run();             print("test_diagnostics_run OK")
    test_barrier_curve_endpoints_match(); print("test_barrier_curve_endpoints_match OK")
    print("ALL TESTS PASSED")
