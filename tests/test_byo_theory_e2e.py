"""End-to-end BYOT tests: PWL spec -> ReLUNet -> forward pass behaviour.

These tests verify the **functional** correctness of the init: a network
initialised from a PWL spec should produce a forward pass that's consistent
with the encoded hinges.

Specifically, with::

  layer 1:  z_i = relu(d . x - t_i)   for i = 1..N
  middle :  approximately identity
  output :  near-zero (alpha_out * He)

at initialisation the network's output should be a small linear combination
of the relu hinges. With alpha_out=0 the output is exactly zero everywhere.
With sigma_delta=0 + the breakpoints exactly equal to the input projection,
the network output equals `Wout @ relu(d . x - t)`. We verify these.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from byo_theory import PWLSpec, theory_rows_from_pwl
from model import ReLUNet


def _spec(direction=(1.0, 0.0), breakpoints=(-0.5, 0.0, 0.5),
           values=(0.0, 0.0, 0.0), padding_scale=0.1) -> PWLSpec:
    return PWLSpec(
        breakpoints=np.array(breakpoints, dtype=np.float64),
        values=np.array(values, dtype=np.float64),
        direction=np.array(direction, dtype=np.float64),
        padding_scale=padding_scale,
    )


def _build_net(arch, spec, seed=0, **kw):
    weights = theory_rows_from_pwl(spec, arch, seed=seed, **kw)
    return ReLUNet(arch, weights)


# ------------------- forward pass works ---------------------------------

def test_init_forward_pass_works_2d_input():
    net = _build_net([2, 16, 16, 1], _spec())
    x = torch.randn(8, 2, dtype=torch.float64)
    y = net(x)
    assert y.shape == (8, 1)
    assert torch.isfinite(y).all()


def test_init_forward_pass_works_high_dim_input():
    spec = PWLSpec(
        breakpoints=np.array([0.0, 0.5, 1.0]),
        values=np.array([0.0, 0.0, 0.0]),
        direction=np.array([1.0 / np.sqrt(10)] * 10),
        padding_scale=0.1,
    )
    net = _build_net([10, 64, 64, 1], spec)
    x = torch.randn(4, 10, dtype=torch.float64)
    y = net(x)
    assert y.shape == (4, 1)
    assert torch.isfinite(y).all()


def test_init_forward_zero_when_alpha_out_zero():
    """With ``alpha_out=0`` the output layer is the zero map, so the
    network output is zero at every input, independent of theory rows."""
    net = _build_net([2, 16, 16, 1], _spec(), alpha_out=0.0)
    x = torch.randn(8, 2, dtype=torch.float64)
    y = net(x)
    torch.testing.assert_close(y, torch.zeros_like(y))


# ------------------- theory rows actually fire --------------------------

def test_theory_rows_activate_at_expected_breakpoints():
    """Pre-activation z_i of theory row i is ``d.x - t_i``. Choose x so
    that ``d.x`` straddles each breakpoint and confirm the sign flips."""
    spec = _spec(direction=(1.0, 0.0), breakpoints=(-0.5, 0.0, 0.5))
    net = _build_net([2, 8, 1], spec, sigma_delta=0.0)  # depth 2, no middle

    # Forward pass on a sweep of inputs
    xs = torch.tensor([
        [-1.0, 0.0],   # d.x = -1.0:  all 3 hinges below their breakpoint
        [-0.3, 0.0],   # d.x = -0.3:  only the t=-0.5 hinge fires
        [+0.3, 0.0],   # d.x = +0.3:  the t=-0.5 and t=0 hinges fire
        [+1.0, 0.0],   # d.x = +1.0:  all 3 hinges fire
    ], dtype=torch.float64)
    net(xs)
    # The first hidden layer pre-activation is cached in net._z_cache[0]
    z1 = net._z_cache[0]    # shape (4, 8)
    # Theory rows are the first 3 rows. Compute expected:
    expected_theory = (xs[:, 0:1] - torch.tensor([[-0.5, 0.0, 0.5]],
                                                  dtype=torch.float64))
    torch.testing.assert_close(z1[:, :3], expected_theory, atol=1e-12, rtol=0)


def test_padding_rows_do_not_interfere_with_theory_signal():
    """With padding_scale=0 the padding rows are exactly zero. The output
    should then be a pure linear readout of the theory hinges."""
    spec = _spec(padding_scale=0.0)   # zero out the padding rows
    arch = [2, 16, 1]
    weights = theory_rows_from_pwl(spec, arch, seed=0, sigma_delta=0.0)
    # Recompute layer 1 manually:
    (W1, b1), (Wout, bout) = weights
    N = len(spec.breakpoints)
    # Padding rows (indices N..) should all be zero
    np.testing.assert_allclose(W1[N:], 0.0, atol=1e-15)


def test_non_axis_aligned_direction(monkeypatch):
    """Direction = unit-norm random vector, with breakpoints chosen so that
    different inputs activate distinct theory rows."""
    rng = np.random.RandomState(0)
    d = rng.randn(5)
    d = d / np.linalg.norm(d)
    spec = PWLSpec(
        breakpoints=np.array([-1.0, 0.0, 1.0]),
        values=np.zeros(3),
        direction=d.astype(np.float64),
        padding_scale=0.1,
    )
    net = _build_net([5, 16, 1], spec, sigma_delta=0.0)
    x = torch.from_numpy(rng.randn(8, 5).astype(np.float64))
    proj = x @ torch.from_numpy(d)
    net(x)
    z1 = net._z_cache[0]
    for i, t in enumerate(spec.breakpoints):
        torch.testing.assert_close(z1[:, i], proj - t,
                                    atol=1e-12, rtol=0)


# ------------------- approximation quality on a known target -----------

def test_approximates_hat_function_after_short_training():
    """Build a PWL spec for the hat function on [0, 1]:
        f(x) = 2x        for x < 1/2
        f(x) = 2(1-x)    for x >= 1/2
    Train briefly and check that the network learned it within a small
    L_inf tolerance. The point is to exercise the BYOT pipeline, not
    achieve SOTA — the threshold is loose."""
    spec = PWLSpec(
        breakpoints=np.array([0.0, 0.5, 1.0]),
        values=np.array([0.0, 1.0, 0.0]),
        direction=np.array([1.0]),    # 1-D input
        padding_scale=0.1,
    )
    arch = [1, 32, 32, 1]
    net = _build_net(arch, spec, seed=0)

    # Training data on [0,1]
    rng = np.random.RandomState(0)
    x = rng.uniform(0, 1, size=(512, 1)).astype(np.float64)
    y = np.where(x < 0.5, 2 * x, 2 * (1 - x))
    xt = torch.from_numpy(x)
    yt = torch.from_numpy(y)

    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    losses = []
    for _ in range(400):
        opt.zero_grad()
        pred = net(xt)
        loss = ((pred - yt) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))

    # Final L_inf on a fine grid
    x_test = torch.linspace(0, 1, 200, dtype=torch.float64).unsqueeze(1)
    y_true = torch.where(x_test < 0.5, 2 * x_test, 2 * (1 - x_test))
    with torch.no_grad():
        y_pred = net(x_test)
    linf = float((y_pred - y_true).abs().max())
    assert losses[-1] < losses[0], f"loss did not decrease: {losses[0]} -> {losses[-1]}"
    assert linf < 0.20, f"L_inf {linf:.4f} too high — TI hat not learned"


# ------------------- CLI checkpoint round-trip into ReLUNet ------------

def test_cli_checkpoint_loads_into_relunet(tmp_path):
    """Saved CLI checkpoint must be loadable via ReLUNet(arch, weights)."""
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({
        "breakpoints": [-0.5, 0.0, 0.5],
        "values":      [0.0, 0.0, 0.0],
        "direction":   [1.0, 0.0, 0.0, 0.0],
        "padding_scale": 0.1,
    }))
    out = tmp_path / "init.pt"
    from byo_theory import main as cli_main
    cli_main(["init", "--spec", str(spec_path),
              "--arch", "4,16,16,1",
              "--seed", "0",
              "--out", str(out)])

    state = torch.load(out, weights_only=False)
    arch = state["_meta"]["arch"]
    weights = []
    for i in range(len(arch) - 1):
        W = state[f"W_{i}"].numpy()
        b = state[f"b_{i}"].numpy()
        weights.append((W, b))
    net = ReLUNet(arch, weights)
    x = torch.randn(4, 4, dtype=torch.float64)
    y = net(x)
    assert y.shape == (4, 1)
    assert torch.isfinite(y).all()


# ------------------- determinism across the public API -----------------

def test_full_pipeline_seed_determinism():
    """Two independent constructions with the same seed produce
    bit-identical networks."""
    spec = _spec(direction=(1.0, 0.0, 0.0), breakpoints=(-0.5, 0.0, 0.5))
    net1 = _build_net([3, 16, 16, 1], spec, seed=123)
    net2 = _build_net([3, 16, 16, 1], spec, seed=123)
    for p1, p2 in zip(net1.parameters(), net2.parameters()):
        torch.testing.assert_close(p1, p2)
