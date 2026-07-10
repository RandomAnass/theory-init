# Tiny-Transformer THEORY-INIT

Extension of the ICML 2026 WSS paper *Breaking Random-Init Symmetry*
to a tiny decoder-only transformer with prescribed attention-head
roles.

## What this experiment does

Trains a 2-layer transformer (4 heads, d_model=64) on synthetic
Markov-chain + induction-head data under five initialisation schemes:

1. `random` — Kaiming-style stock random init
2. `identity` — small-Gaussian everywhere; residual stream preserved
3. `head_theory_strong` (epsilon = 0.05) — prescribes
   * L0 H0 = previous-token head
   * L0 H1 = current-token writer
   * L1 H0 = induction head
4. `head_theory_moderate` (epsilon = 0.20)
5. `head_theory_scrambled` — same construction but role assigned to
   random head index per seed (negative control)

Then measures, for 6 within-scheme pairs per scheme:

* init-time and trained-time Frobenius distance
* naive and head-permutation-aligned barriers (21 alphas)
* identity head-match rate (per-layer LSAP)
* per-head circuit diagnostics (prev-token, diagonal, induction
  normed mass, OV copy score, attention pattern entropy, head
  ablation effect)

## Headline result (no-MLP regime)

* HEAD-THEORY-init nets are 3.7x closer at t=0 than random
* Naive barrier 1.10-1.36 vs random 2.19 (40-50% smaller)
* Identity head-match rate 0.50-0.60 vs random 0.23
* Prescribed prev-token role at L0 H0: 0.43 +/- 0.03 across seeds
  (vs 0.10 +/- 0.04 random, 0.16 +/- 0.16 scrambled)
## Reproduction

```bash
# From the top-level `theory-init` env (see ../../README.md) the
# dependencies are already satisfied; this experiment only adds a YAML loader.

# unit tests
python tests/test_basic.py

# Experiment 1 (with MLP)
python run_experiment.py all --config configs/base.yaml

# Experiment 2 (attention-only -- the cleaner regime)
python run_experiment.py all --config configs/no_mlp.yaml
```

Each `all` runs train -> analyze -> figures and writes everything
under `results/<name>/` and `figures/<name>/`. About 5 minutes per
experiment on a single GPU.

## Code layout

```
src/
    data.py                   -- synthetic Markov + induction-head data
    model.py                  -- 2-layer transformer with explicit per-head W_Q/W_K/W_V/W_O
    init_schemes.py           -- random / identity / head_theory(_scrambled) inits
    train.py                  -- AdamW + grad clip training loop
    lmc.py                    -- head-permutation matching, barrier curves
    circuit_diagnostics.py    -- prev-token, diagonal, induction, copy, ablation, entropy
    make_figures.py           -- 4-panel summary, barrier curves, diagnostic heatmaps
    role_consistency_figure.py -- per-head bars across schemes, init vs final

configs/
    base.yaml                 -- with-MLP, 4 seeds, 5 init schemes
    no_mlp.yaml               -- attention-only (cleanest signal)
    smoke.yaml                -- tiny pipeline smoke test

tests/
    test_basic.py             -- pipeline-level unit tests

run_experiment.py             -- CLI: train | analyze | figures | all
```

## Configuration

All hyperparameters live in YAML under `configs/`. To change
architecture / training / init details, edit a yaml and pass it to
`run_experiment.py`. Magic constants in code are limited to
`init_schemes.py` (which has well-commented inline constants for the
sinusoidal phase-shift trick used to construct the prev-token head).

## Determinism

* `torch.use_deterministic_algorithms(True)` and
  `torch.backends.cudnn.deterministic = True`
* `CUBLAS_WORKSPACE_CONFIG=:4096:8` set in `run_experiment.py`
* `OMP_NUM_THREADS` and `MKL_NUM_THREADS` capped via `--max_threads`
* Per-(scheme, seed) deterministic seeding in `cmd_train`

The unit test `test_init_random_reproducible` exercises this end-to-end.

## Logs

`logs/<experiment_name>/experiment.log` accumulates everything for
each phase. `results/<experiment_name>/env.json` snapshots the host
environment + git SHA + package versions.
