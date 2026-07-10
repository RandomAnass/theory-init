"""CLI-level tests for the theory-init CLI.

Exercises both subcommands (``init`` and ``train``) end-to-end on tiny
data, verifying:
  - the saved checkpoint contains a usable state dict;
  - the architecture metadata round-trips through the checkpoint;
  - re-running with the same seed produces a bit-identical init.

We invoke the CLI as Python (``cli_main(["init", ...])``) rather than
shelling out, so the tests run without requiring an editable install.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from byo_theory import main as cli_main


def _spec_json(tmp_path: Path, direction, breakpoints) -> Path:
    p = tmp_path / "spec.json"
    p.write_text(json.dumps({
        "breakpoints": list(breakpoints),
        "values":      [0.0] * len(breakpoints),
        "direction":   list(direction),
        "padding_scale": 0.1,
    }))
    return p


def _tiny_data_npz(tmp_path: Path, d_in: int, n: int = 64, seed: int = 0) -> Path:
    rng = np.random.RandomState(seed)
    x = rng.randn(n, d_in).astype(np.float64)
    y = (x[:, 0:1] ** 2)   # 1-D target
    p = tmp_path / "data.npz"
    np.savez(p, x=x, y=y)
    return p


# ----------------------------- init -----------------------------

def test_init_writes_checkpoint_with_expected_keys(tmp_path):
    spec = _spec_json(tmp_path, [1.0, 0.0, 0.0], [-0.5, 0.0, 0.5])
    out = tmp_path / "init.pt"
    rc = cli_main(["init", "--spec", str(spec), "--arch", "3,16,16,1",
                   "--out", str(out)])
    assert rc == 0
    state = torch.load(out, weights_only=False)
    # 3 layers => W_0,b_0,W_1,b_1,W_2,b_2
    for i in range(3):
        assert f"W_{i}" in state, state.keys()
        assert f"b_{i}" in state, state.keys()
    assert state["_meta"]["arch"] == [3, 16, 16, 1]
    assert state["_meta"]["N_theory"] == 3
    assert state["_meta"]["padding_scale"] == pytest.approx(0.1)


def test_init_seed_determinism(tmp_path):
    spec = _spec_json(tmp_path, [1.0, 0.0, 0.0], [-0.5, 0.0, 0.5])
    out1 = tmp_path / "a.pt"
    out2 = tmp_path / "b.pt"
    cli_main(["init", "--spec", str(spec), "--arch", "3,16,16,1",
              "--seed", "7", "--out", str(out1)])
    cli_main(["init", "--spec", str(spec), "--arch", "3,16,16,1",
              "--seed", "7", "--out", str(out2)])
    a = torch.load(out1, weights_only=False)
    b = torch.load(out2, weights_only=False)
    for k in ("W_0", "b_0", "W_1", "b_1", "W_2", "b_2"):
        torch.testing.assert_close(a[k], b[k])


def test_init_seed_difference(tmp_path):
    spec = _spec_json(tmp_path, [1.0, 0.0, 0.0], [-0.5, 0.0, 0.5])
    out1 = tmp_path / "a.pt"
    out2 = tmp_path / "b.pt"
    cli_main(["init", "--spec", str(spec), "--arch", "3,16,16,1",
              "--seed", "0", "--out", str(out1)])
    cli_main(["init", "--spec", str(spec), "--arch", "3,16,16,1",
              "--seed", "1", "--out", str(out2)])
    a = torch.load(out1, weights_only=False)
    b = torch.load(out2, weights_only=False)
    # Theory rows identical, the rest differs
    N = a["_meta"]["N_theory"]
    torch.testing.assert_close(a["W_0"][:N], b["W_0"][:N])
    assert not torch.allclose(a["W_1"], b["W_1"])


def test_init_arch_with_whitespace_accepted(tmp_path):
    """Python's int() strips leading/trailing whitespace, so ``--arch
    "2, 16, 16, 1"`` is parsed identically to ``--arch 2,16,16,1``.
    We document that here so a future change doesn't accidentally make
    the lenient parsing strict and break user shell quoting."""
    spec = _spec_json(tmp_path, [1.0, 0.0], [-0.5, 0.5])
    out = tmp_path / "init.pt"
    cli_main(["init", "--spec", str(spec),
              "--arch", "2, 16, 16, 1",
              "--out", str(out)])
    state = torch.load(out, weights_only=False)
    assert state["_meta"]["arch"] == [2, 16, 16, 1]


def test_init_arch_with_garbage_token_raises(tmp_path):
    spec = _spec_json(tmp_path, [1.0, 0.0], [-0.5, 0.5])
    out = tmp_path / "init.pt"
    with pytest.raises(ValueError):
        cli_main(["init", "--spec", str(spec),
                  "--arch", "2,xxx,16,1",
                  "--out", str(out)])


def test_init_missing_spec_raises(tmp_path):
    with pytest.raises(SystemExit):
        # required=True on --spec triggers SystemExit at argparse layer
        cli_main(["init", "--arch", "2,16,1", "--out", str(tmp_path / "x.pt")])


def test_init_with_alpha_out_zero_gives_zero_output(tmp_path):
    spec = _spec_json(tmp_path, [1.0, 0.0], [-0.5, 0.5])
    out = tmp_path / "init.pt"
    cli_main(["init", "--spec", str(spec), "--arch", "2,8,8,1",
              "--alpha-out", "0.0", "--out", str(out)])
    state = torch.load(out, weights_only=False)
    # Last layer is index 2 (W_0, W_1, W_2)
    torch.testing.assert_close(state["W_2"], torch.zeros_like(state["W_2"]))


# ----------------------------- train ----------------------------

def test_train_runs_to_completion(tmp_path):
    spec = _spec_json(tmp_path, [1.0, 0.0], [-0.5, 0.0, 0.5])
    data = _tiny_data_npz(tmp_path, d_in=2, n=32)
    out = tmp_path / "trained.pt"
    rc = cli_main(["train", "--spec", str(spec), "--data", str(data),
                   "--arch", "2,16,16,1",
                   "--epochs", "5", "--lr", "1e-2",
                   "--batch-size", "16",
                   "--out", str(out)])
    assert rc == 0
    ckpt = torch.load(out, weights_only=False)
    assert "state_dict" in ckpt
    assert ckpt["arch"] == [2, 16, 16, 1]


def test_train_reduces_loss_on_synthetic_data(tmp_path):
    """A short run on quadratic data should clearly reduce MSE; this catches
    obvious wiring bugs (e.g. zeroed gradients, wrong loss target)."""
    spec = _spec_json(tmp_path, [1.0, 0.0], [-0.5, 0.0, 0.5])
    # Quadratic target — TI should make solid progress in 30 epochs.
    rng = np.random.RandomState(0)
    n = 128
    x = rng.uniform(-1, 1, size=(n, 2)).astype(np.float64)
    y = (x[:, 0:1] ** 2).astype(np.float64)
    data = tmp_path / "data.npz"
    np.savez(data, x=x, y=y)
    out = tmp_path / "trained.pt"

    # Initial loss (no training)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from byo_theory import PWLSpec, theory_rows_from_pwl
    from model import ReLUNet
    s = PWLSpec.from_json(_spec_json(tmp_path, [1.0, 0.0], [-0.5, 0.0, 0.5]))
    w0 = theory_rows_from_pwl(s, [2, 16, 16, 1], seed=0)
    net0 = ReLUNet([2, 16, 16, 1], w0)
    with torch.no_grad():
        y_pred0 = net0(torch.from_numpy(x))
        init_loss = float(((y_pred0 - torch.from_numpy(y)) ** 2).mean())

    # Now train via CLI
    cli_main(["train", "--spec", str(spec), "--data", str(data),
              "--arch", "2,16,16,1", "--seed", "0",
              "--epochs", "200", "--lr", "1e-2",
              "--batch-size", "32", "--out", str(out)])
    ckpt = torch.load(out, weights_only=False)
    net = ReLUNet([2, 16, 16, 1])
    net.load_state_dict(ckpt["state_dict"])
    with torch.no_grad():
        y_pred = net(torch.from_numpy(x))
        final_loss = float(((y_pred - torch.from_numpy(y)) ** 2).mean())
    assert final_loss < init_loss * 0.5, \
        f"train loss did not drop appreciably: init={init_loss}, final={final_loss}"
