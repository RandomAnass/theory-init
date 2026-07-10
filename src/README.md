# `src/` — the method

| File | Role |
|---|---|
| `initializers.py` | **THEORY-INIT**: builds `(arch, weights)` from a domain prior via a piecewise-linear "physics-neuron" construction (Taylor / Chebyshev). |
| `model.py` | `ReLUNet` — float64 feed-forward ReLU MLP that loads theory-derived weights; plus diagnostics (param count, dead-ReLU fraction, effective rank). |
| `trainer.py` | training loop. |
| `targets.py` | target functions / domain priors. |
| `configs.py` | experiment configurations. |
| `analysis.py` | result tables/plots helpers (the LMC / barrier / Git-Re-Basin code lives in `experiments/`). |

Quick check: `python ../tests/test_smoke.py` (or `pytest ../tests`).
