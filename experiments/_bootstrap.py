"""Path bootstrap for the experiment scripts.

The experiment scripts import the core method as TOP-LEVEL modules
(``from model import ReLUNet``, ``import initializers``, ``from configs import
DEVICE``). Those modules live in ``../src`` and are exposed as top-level imports
by the installed ``theory-init`` package (see ``pyproject.toml``:
``package-dir = {"" = "src"}`` + ``py-modules = [...]``).

Importing this module makes the scripts runnable in BOTH situations:
  1. after ``pip install -e .`` (the documented path) — ``../src`` is on the
     path via the editable install; this bootstrap is then a harmless no-op;
  2. straight from a source checkout WITHOUT installing — we add ``../src`` to
     ``sys.path`` so the top-level imports still resolve.

It also puts this ``experiments/`` directory on ``sys.path`` so the scripts can
import helpers from each other (e.g. ``from run_benchmarks import ...``)
regardless of the current working directory.

Usage (at the top of an experiment script, before the project imports)::

    import _bootstrap  # noqa: F401  (sets up sys.path)
"""
import sys
from pathlib import Path

_EXP_DIR = Path(__file__).resolve().parent
_SRC_DIR = _EXP_DIR.parent / "src"

for _p in (str(_EXP_DIR), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
