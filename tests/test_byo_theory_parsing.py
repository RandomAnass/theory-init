"""PWL spec parsing tests for the BYOT CLI.

Focus: PWLSpec.from_json validates and normalises the JSON payload.
We exercise:
  - direction normalisation (any positive-norm vector -> unit vector)
  - padding_scale defaulting
  - lengths and types
  - silent passthrough of "values" (currently informational, but
    we don't want loading to silently drop it)
"""
import json
from pathlib import Path

import numpy as np
import pytest

from byo_theory import PWLSpec


def _write(tmp_path: Path, d: dict) -> Path:
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(d))
    return p


def test_direction_normalised_3_4_0(tmp_path):
    p = _write(tmp_path, {
        "breakpoints": [-0.5, 0.0, 0.5],
        "values":      [0.0, 0.0, 0.0],
        "direction":   [3.0, 4.0, 0.0],
    })
    spec = PWLSpec.from_json(p)
    np.testing.assert_allclose(spec.direction, np.array([0.6, 0.8, 0.0]),
                               atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(spec.direction), 1.0, atol=1e-12)


def test_direction_normalised_unit_already(tmp_path):
    p = _write(tmp_path, {
        "breakpoints": [0.0], "values": [0.0],
        "direction":   [0.0, 1.0, 0.0],
    })
    spec = PWLSpec.from_json(p)
    np.testing.assert_allclose(spec.direction, [0.0, 1.0, 0.0], atol=1e-12)


def test_padding_scale_default(tmp_path):
    p = _write(tmp_path, {
        "breakpoints": [0.0], "values": [0.0], "direction": [1.0, 0.0],
    })
    spec = PWLSpec.from_json(p)
    assert spec.padding_scale == pytest.approx(0.1)


def test_padding_scale_respected(tmp_path):
    p = _write(tmp_path, {
        "breakpoints": [0.0], "values": [0.0], "direction": [1.0, 0.0],
        "padding_scale": 0.42,
    })
    spec = PWLSpec.from_json(p)
    assert spec.padding_scale == pytest.approx(0.42)


def test_values_preserved(tmp_path):
    """Even though theory_rows_from_pwl only reads breakpoints, we want the
    'values' field to survive parsing so future versions can use it."""
    p = _write(tmp_path, {
        "breakpoints": [-1.0, 0.0, 1.0],
        "values":      [-2.0, 0.0, 3.5],
        "direction":   [1.0],
    })
    spec = PWLSpec.from_json(p)
    np.testing.assert_allclose(spec.values, [-2.0, 0.0, 3.5], atol=1e-12)


def test_breakpoints_dtype_float64(tmp_path):
    p = _write(tmp_path, {
        "breakpoints": [0, 1, 2],   # ints
        "values":      [0, 0, 0],
        "direction":   [1, 0],       # ints
    })
    spec = PWLSpec.from_json(p)
    assert spec.breakpoints.dtype == np.float64
    assert spec.direction.dtype == np.float64


def test_zero_direction_left_as_zero(tmp_path):
    """A zero-direction is a degenerate spec; from_json doesn't normalise
    it (would divide by zero). It survives parsing so the user sees the
    real error when theory_rows_from_pwl tries to embed it."""
    p = _write(tmp_path, {
        "breakpoints": [0.0], "values": [0.0], "direction": [0.0, 0.0],
    })
    spec = PWLSpec.from_json(p)
    # Norm clamped at 1e-12 in from_json => direction stays at 0 (1/1e-12 * 0)
    np.testing.assert_allclose(spec.direction, [0.0, 0.0], atol=1e-12)


def test_missing_direction_key_raises(tmp_path):
    p = _write(tmp_path, {
        "breakpoints": [0.0], "values": [0.0],
    })
    with pytest.raises(KeyError):
        PWLSpec.from_json(p)


def test_missing_breakpoints_key_raises(tmp_path):
    p = _write(tmp_path, {
        "values": [0.0], "direction": [1.0],
    })
    with pytest.raises(KeyError):
        PWLSpec.from_json(p)


def test_missing_values_key_raises(tmp_path):
    p = _write(tmp_path, {
        "breakpoints": [0.0], "direction": [1.0],
    })
    with pytest.raises(KeyError):
        PWLSpec.from_json(p)


def test_extra_unknown_keys_are_silently_ignored(tmp_path):
    p = _write(tmp_path, {
        "breakpoints": [0.0], "values": [0.0], "direction": [1.0],
        "future_thingy": "not_yet_implemented",
        "comment": "this should not crash parsing",
    })
    spec = PWLSpec.from_json(p)
    assert spec.padding_scale == pytest.approx(0.1)


def test_negative_breakpoints_preserved_in_order(tmp_path):
    """User can supply breakpoints in any order — we don't auto-sort."""
    p = _write(tmp_path, {
        "breakpoints": [0.5, -0.5, 0.0],
        "values":      [0.0, 0.0, 0.0],
        "direction":   [1.0],
    })
    spec = PWLSpec.from_json(p)
    np.testing.assert_allclose(spec.breakpoints, [0.5, -0.5, 0.0])


def test_empty_breakpoints_list(tmp_path):
    """N=0 (all-padding init) parses cleanly."""
    p = _write(tmp_path, {
        "breakpoints": [], "values": [], "direction": [1.0, 0.0],
    })
    spec = PWLSpec.from_json(p)
    assert len(spec.breakpoints) == 0
    assert len(spec.values) == 0
