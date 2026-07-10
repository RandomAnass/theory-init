"""Smoke test for the bring-your-own-theory CLI module."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from byo_theory import PWLSpec, theory_rows_from_pwl, main as cli_main  # noqa: E402


def test_pwl_spec_normalises_direction(tmp_path):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({
        "breakpoints": [-0.5, 0.0, 0.5],
        "values":      [0.0, 0.0, 0.0],
        "direction":   [3.0, 4.0, 0.0],
        "padding_scale": 0.1,
    }))
    spec = PWLSpec.from_json(spec_path)
    np.testing.assert_allclose(np.linalg.norm(spec.direction), 1.0, atol=1e-12)


def test_theory_rows_shape_and_placement():
    spec = PWLSpec(
        breakpoints=np.array([-0.5, 0.0, 0.5]),
        values=np.array([0.0, 0.0, 0.0]),
        direction=np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        padding_scale=0.1,
    )
    arch = [6, 64, 64, 64, 1]
    weights = theory_rows_from_pwl(spec, arch, seed=0)

    assert len(weights) == 4
    (W1, b1), (W2, b2), (W3, b3), (W4, b4) = weights
    assert W1.shape == (64, 6)
    assert b1.shape == (64,)
    np.testing.assert_allclose(W1[0], spec.direction)
    np.testing.assert_allclose(b1[:3], -spec.breakpoints)
    np.testing.assert_allclose(np.linalg.norm(W2 - np.eye(64), ord='fro'), 0.0, atol=2.0)


def test_cli_init_roundtrip(tmp_path):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({
        "breakpoints": [-0.5, 0.0, 0.5],
        "values":      [0.0, 0.0, 0.0],
        "direction":   [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "padding_scale": 0.1,
    }))
    out_path = tmp_path / "init.pt"
    cli_main(["init", "--spec", str(spec_path),
              "--arch", "6,64,64,64,1",
              "--out", str(out_path)])
    state = torch.load(out_path, weights_only=False)
    assert "W_0" in state and "b_0" in state
    assert state["_meta"]["arch"] == [6, 64, 64, 64, 1]
    assert state["_meta"]["N_theory"] == 3
