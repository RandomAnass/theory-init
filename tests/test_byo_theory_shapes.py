"""Shape, math, and edge-case tests for theory_rows_from_pwl.

These tests fix the contract that the BYOT pipeline relies on:
  - Layer 1: first N rows are exact theory rows (direction, -t_i)
  - Layer 1: remaining w-N rows are He-padding at scale
            (padding_scale * sqrt(2/d_in))
  - Middle layers: I + sigma_delta * N(0,1)
  - Output: sigma_out * N(0,1) with sigma_out = alpha_out * sqrt(2/w)
"""
import numpy as np
import pytest

from byo_theory import PWLSpec, theory_rows_from_pwl


def _spec(direction=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
           breakpoints=(-0.5, 0.0, 0.5)) -> PWLSpec:
    return PWLSpec(
        breakpoints=np.array(breakpoints, dtype=np.float64),
        values=np.zeros(len(breakpoints), dtype=np.float64),
        direction=np.array(direction, dtype=np.float64),
        padding_scale=0.1,
    )


# ---------------- shape contracts ---------------------------------------

def test_layer_count_matches_arch_depth():
    spec = _spec()
    arch = [6, 64, 64, 64, 1]
    weights = theory_rows_from_pwl(spec, arch, seed=0)
    assert len(weights) == len(arch) - 1


def test_per_layer_shapes_match_arch():
    spec = _spec()
    arch = [6, 32, 32, 32, 1]
    weights = theory_rows_from_pwl(spec, arch, seed=0)
    for i, (W, b) in enumerate(weights):
        assert W.shape == (arch[i + 1], arch[i]), \
            f"layer {i}: W shape {W.shape} != ({arch[i+1]}, {arch[i]})"
        assert b.shape == (arch[i + 1],), \
            f"layer {i}: b shape {b.shape} != ({arch[i+1]},)"


def test_single_hidden_layer_no_middle_layers():
    """arch = [d_in, w, d_out] (depth 2) — only first + output, no middle."""
    spec = _spec()
    weights = theory_rows_from_pwl(spec, [6, 16, 1], seed=0)
    assert len(weights) == 2
    (W1, _), (Wo, _) = weights
    assert W1.shape == (16, 6)
    assert Wo.shape == (1, 16)


def test_multi_dim_output():
    """arch supports d_out > 1."""
    spec = _spec()
    weights = theory_rows_from_pwl(spec, [6, 16, 16, 4], seed=0)
    Wout, bout = weights[-1]
    assert Wout.shape == (4, 16)
    assert bout.shape == (4,)


# ---------------- math invariants ---------------------------------------

def test_theory_rows_are_exact_direction():
    spec = _spec()
    arch = [6, 64, 1]
    (W1, b1), _ = theory_rows_from_pwl(spec, arch, seed=0)
    for i in range(len(spec.breakpoints)):
        np.testing.assert_allclose(W1[i], spec.direction, atol=1e-15)


def test_theory_biases_match_negative_breakpoints():
    spec = _spec()
    arch = [6, 64, 1]
    (_, b1), _ = theory_rows_from_pwl(spec, arch, seed=0)
    np.testing.assert_allclose(b1[:len(spec.breakpoints)],
                               -spec.breakpoints, atol=1e-15)


def test_padding_rows_have_correct_std():
    """Empirically: padding std should equal padding_scale * sqrt(2/d_in)."""
    spec = PWLSpec(
        breakpoints=np.array([0.0]),
        values=np.array([0.0]),
        direction=np.array([1.0] + [0.0] * 19),
        padding_scale=0.5,
    )
    arch = [20, 4096, 1]   # huge width so the empirical std is tight
    (W1, _), _ = theory_rows_from_pwl(spec, arch, seed=0)
    padding = W1[1:]
    expected_std = 0.5 * np.sqrt(2.0 / 20)
    # padding is rng.randn(...) * expected_std; empirical std should be close
    assert abs(padding.std() - expected_std) < 0.02 * expected_std


def test_sigma_delta_zero_gives_exact_identity_middle():
    spec = _spec()
    weights = theory_rows_from_pwl(spec, [6, 64, 64, 64, 1],
                                    seed=0, sigma_delta=0.0)
    # weights[1] and weights[2] are middle layers
    for k in (1, 2):
        Wmid, bmid = weights[k]
        np.testing.assert_allclose(Wmid, np.eye(64), atol=1e-15)
        np.testing.assert_allclose(bmid, 0.0, atol=1e-15)


def test_alpha_out_zero_gives_zero_output_layer():
    spec = _spec()
    weights = theory_rows_from_pwl(spec, [6, 16, 16, 1],
                                    seed=0, alpha_out=0.0)
    Wout, bout = weights[-1]
    np.testing.assert_allclose(Wout, 0.0, atol=1e-15)
    np.testing.assert_allclose(bout, 0.0, atol=1e-15)


def test_seed_determinism():
    spec = _spec()
    a = theory_rows_from_pwl(spec, [6, 32, 32, 1], seed=42)
    b = theory_rows_from_pwl(spec, [6, 32, 32, 1], seed=42)
    for (Wa, ba), (Wb, bb) in zip(a, b):
        np.testing.assert_allclose(Wa, Wb)
        np.testing.assert_allclose(ba, bb)


def test_different_seeds_differ_only_in_padding_and_random_layers():
    spec = _spec()
    a = theory_rows_from_pwl(spec, [6, 32, 32, 1], seed=0)
    b = theory_rows_from_pwl(spec, [6, 32, 32, 1], seed=1)
    # Layer 1 theory rows (first N=3) should be IDENTICAL.
    N = len(spec.breakpoints)
    np.testing.assert_allclose(a[0][0][:N], b[0][0][:N])
    np.testing.assert_allclose(a[0][1][:N], b[0][1][:N])
    # Layer 1 padding rows should differ.
    assert not np.allclose(a[0][0][N:], b[0][0][N:])
    # Middle layer should differ (random delta).
    assert not np.allclose(a[1][0], b[1][0])
    # Output layer should differ.
    assert not np.allclose(a[-1][0], b[-1][0])


def test_width_equals_N_no_padding():
    """When w = N exactly, every row of layer 1 is a theory row."""
    spec = PWLSpec(
        breakpoints=np.array([-1.0, 0.0, 1.0, 2.0]),
        values=np.array([0.0, 0.0, 0.0, 0.0]),
        direction=np.array([1.0, 0.0]),
        padding_scale=0.1,
    )
    arch = [2, 4, 4, 1]
    (W1, b1), _, _ = theory_rows_from_pwl(spec, arch, seed=0)
    for i in range(4):
        np.testing.assert_allclose(W1[i], [1.0, 0.0])
        assert b1[i] == -spec.breakpoints[i]


def test_empty_breakpoints_is_all_padding():
    """N=0 -> Layer 1 is purely He-padding (no theory rows)."""
    spec = PWLSpec(
        breakpoints=np.array([]),
        values=np.array([]),
        direction=np.array([1.0, 0.0]),
        padding_scale=0.1,
    )
    (W1, b1), _ = theory_rows_from_pwl(spec, [2, 16, 1], seed=0)
    assert W1.shape == (16, 2)
    # All biases are zero (He-padding mode)
    np.testing.assert_allclose(b1, 0.0)
    # The (16, 2) rows are random — none should equal direction exactly
    # (probability of equality is essentially 0)
    for i in range(16):
        assert not np.allclose(W1[i], [1.0, 0.0])


# ---------------- error paths -------------------------------------------

def test_arch_too_shallow_raises():
    spec = _spec()
    with pytest.raises(ValueError, match="at least input"):
        theory_rows_from_pwl(spec, [6, 1], seed=0)


def test_unequal_hidden_widths_raise():
    spec = _spec()
    with pytest.raises(ValueError, match="hidden widths"):
        theory_rows_from_pwl(spec, [6, 32, 16, 1], seed=0)


def test_direction_length_mismatch_raises():
    spec = _spec(direction=(1.0, 0.0))    # d_in = 2
    with pytest.raises(ValueError, match="direction has length"):
        theory_rows_from_pwl(spec, [6, 32, 1], seed=0)  # arch d_in=6


def test_breakpoints_exceed_width_raises():
    spec = PWLSpec(
        breakpoints=np.arange(10, dtype=np.float64),    # N=10
        values=np.zeros(10),
        direction=np.array([1.0, 0.0]),
        padding_scale=0.1,
    )
    with pytest.raises(ValueError, match="breakpoints exceeds width"):
        theory_rows_from_pwl(spec, [2, 4, 1], seed=0)  # width 4 < 10


def test_high_dim_direction(seed=0):
    """100-D direction goes through."""
    spec = PWLSpec(
        breakpoints=np.array([-0.5, 0.0, 0.5]),
        values=np.zeros(3),
        direction=np.array([1.0] + [0.0] * 99),
        padding_scale=0.1,
    )
    weights = theory_rows_from_pwl(spec, [100, 128, 128, 1], seed=seed)
    (W1, _), _, _ = weights
    assert W1.shape == (128, 100)
    np.testing.assert_allclose(W1[0], spec.direction)
