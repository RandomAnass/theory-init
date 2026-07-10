"""Exact-command tests for the README's 'Bring your own theory' section.

If a public user copies the exact commands from README.md, they should
work. This test runs the workflow programmatically with the same inputs:
  - the spec.json shown in the README;
  - the same --arch;
  - the same flag names (the README does not pass --seed/--lr, so we use
    the defaults).

If somebody changes a flag name (or removes a default), this test fails
loudly rather than the README silently going stale.
"""
import json
from pathlib import Path

import numpy as np
import torch

from byo_theory import main as cli_main


# Exactly the JSON shown in README.md "Bring your own theory" subsection.
README_SPEC = {
    "breakpoints":   [-0.5, 0.0, 0.5],
    "values":        [0.0, 0.0, 0.0],
    "direction":     [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "padding_scale": 0.1,
}


def test_readme_init_command(tmp_path):
    """Run the README's `theory-init init` command."""
    spec = tmp_path / "my_spec.json"
    spec.write_text(json.dumps(README_SPEC))
    out = tmp_path / "init.pt"
    rc = cli_main(["init", "--spec", str(spec),
                   "--arch", "6,64,64,64,1",
                   "--out", str(out)])
    assert rc == 0
    state = torch.load(out, weights_only=False)
    assert state["_meta"]["arch"] == [6, 64, 64, 64, 1]
    assert state["_meta"]["N_theory"] == 3


def test_readme_train_command(tmp_path):
    """Run the README's `theory-init train` command on a tiny dataset.

    We override --epochs to 5 (the README uses 3000) so the test stays
    fast; the rest of the flags match."""
    spec = tmp_path / "my_spec.json"
    spec.write_text(json.dumps(README_SPEC))

    rng = np.random.RandomState(0)
    x = rng.randn(64, 6).astype(np.float64)
    y = (x[:, 0:1] ** 2).astype(np.float64)
    data = tmp_path / "my_data.npz"
    np.savez(data, x=x, y=y)

    out = tmp_path / "trained.pt"
    rc = cli_main(["train", "--spec", str(spec), "--data", str(data),
                   "--arch", "6,64,64,64,1",
                   "--epochs", "5",
                   "--out", str(out)])
    assert rc == 0
    ckpt = torch.load(out, weights_only=False)
    assert "state_dict" in ckpt
    assert ckpt["arch"] == [6, 64, 64, 64, 1]


def test_readme_python_api(tmp_path):
    """README states: `from byo_theory import PWLSpec, theory_rows_from_pwl`.
    Verify that import works and produces a usable result."""
    from byo_theory import PWLSpec, theory_rows_from_pwl
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(README_SPEC))
    spec = PWLSpec.from_json(spec_path)
    weights = theory_rows_from_pwl(spec, [6, 64, 64, 64, 1], seed=0)
    assert len(weights) == 4
    assert weights[0][0].shape == (64, 6)


def test_readme_molecular_install_extra():
    """README states there is a [molecular] extra installable. Verify that
    the pyproject.toml has the extra declared; we don't actually install it
    here (that would require network)."""
    import tomllib   # py311+
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    cfg = tomllib.loads(pyproject.read_text())
    extras = cfg.get("project", {}).get("optional-dependencies", {})
    assert "molecular" in extras, \
        "README advertises [molecular] extra but pyproject does not declare it"
    assert "test" in extras, \
        "README advertises [test] extra but pyproject does not declare it"


def test_readme_console_script_registered():
    """README advertises ``theory-init`` as a console script. Verify
    pyproject declares the entry point."""
    import tomllib
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    cfg = tomllib.loads(pyproject.read_text())
    scripts = cfg.get("project", {}).get("scripts", {})
    assert "theory-init" in scripts, \
        f"theory-init console script not declared in pyproject.toml; scripts={list(scripts)}"
