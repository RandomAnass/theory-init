"""Test configuration: add ``src`` to ``sys.path`` so tests can import
the top-level package modules (``byo_theory``, ``model``, ``initializers``)
without requiring an editable install.

This mirrors how the experiment scripts use ``_bootstrap.py``.
"""
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
