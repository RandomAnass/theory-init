# `extras/` — supplementary code referenced in the paper

The main paper's experiments live in `../experiments/`. This folder holds
the pieces that are *cited* by the paper but not strictly necessary to
reproduce its headline numbers.

## What's here

| Subfolder        | Paper location             | What it does |
|------------------|----------------------------|--------------|
| `transformer/`   | future-directions appendix | Tiny decoder-only transformer pilot. Q/K/V/O head-permutation symmetry, 5-size scale sweep, continuous Q/K/V/O Procrustes probe. Self-contained: `pytest tests/` then `python run_experiment.py --config configs/smoke.yaml`. |
