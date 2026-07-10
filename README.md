# Theory-Init: Theory-Informed Initialization for Neural Networks

Inject what you already know about a problem, a theoretical prior like a physical law, a closed-form approximation, a domain model etc directly into a network's weights at **initialization**, instead of starting from classical random initialization.

> **TL;DR.** `theory-init` builds the first layers of a ReLU network from a **domain prior**
> (Froude scaling for hull resistance, Crippen group contributions for molecular LogP,
> hand-crafted physics filters for images) instead of random weights. Two consequences:
> **(1)** better accuracy / sample-efficiency when the prior is informative; **(2)** it breaks
> the *permutation symmetry* of random init — two seeds start an order of magnitude closer in
> weight space, with lower linear-mode-connectivity barriers and near-identity weight matching.

<p align="center">
  <img src="assets/method_schematic.png" width="820" alt="Three-stage construction: extract a domain approximation, write it into fixed first-layer slots, embed through near-identity depth"/>
</p>
<p align="center"><em>The construction: extract a domain approximation f&#770; &rarr; write its pieces into fixed
first-layer slots (+ small He padding) &rarr; carry them through near-identity middle layers. Two
seeds land at the <strong>same</strong> orbit representative instead of two that must be aligned.</em></p>

<p align="center">
  <img src="assets/fig_lmc_barriers.png" width="720" alt="Init distance, trained distance, and loss barrier for He / Orthogonal / Theory-Init across Yacht, Energy, LogP"/>
</p>
<p align="center"><em>Theory-Init pairs start <strong>13&ndash;14&times;</strong> closer at init, keep a
smaller trained-time distance, and have the lowest naive linear-mode-connectivity barrier.</em></p>

**Paper:** [Breaking Random-Init Symmetry: Theory-Informed Initialization for ReLU Networks](https://openreview.net/forum?id=6HWPQVqio1), ICML 2026 Workshop on Weight-Space Symmetries (WSS).

## Installation
```bash
conda create -n theory-init python=3.10 -y && conda activate theory-init
pip install -e ".[test]"
# the molecular LogP experiment also needs RDKit:
pip install -e ".[test,molecular]"
```

## Data
- **UCI**: Yacht, Airfoil, Concrete, Energy, Kin8nm
- **MoleculeNet Lipophilicity** (LogP)
- **MNIST / CIFAR-10**

Everything is downloaded automatically into `experiments/data/` on first run.
Details in [`experiments/README.md`](experiments/README.md).

## Quickstart
```bash
python -m pytest tests/ -q          # smoke-test the core method
python experiments/lmc_experiment.py --help
```

## Bring your own theory

If you have a domain prior, the `theory-init` CLI builds a Theory-Init network
from a small JSON spec without editing source:

```bash
cat > my_spec.json <<EOF
{
  "breakpoints":   [-0.5, 0.0, 0.5],
  "values":        [0.0, 0.0, 0.0],
  "direction":     [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  "padding_scale": 0.1
}
EOF

theory-init init --spec my_spec.json --arch 6,64,64,64,1 --out init.pt
theory-init train --spec my_spec.json --data my_data.npz --arch 6,64,64,64,1 --out trained.pt
```

For now the spec covers priors expressed as a 1-D projection of the input;
generalizing to multi-dimensional outputs is planned.
Python API: `from byo_theory import PWLSpec, theory_rows_from_pwl`.

## Reproducing the paper
```bash
python experiments/lmc_experiment.py train   # main LMC experiment
python experiments/run_benchmarks.py         # UCI benchmarks
python experiments/run_molecular.py          # molecular LogP
python experiments/lmc_ablations.py          # ablations
```
More scripts and options in [`experiments/README.md`](experiments/README.md).

## Citation
```bibtex
@inproceedings{alammiri2026theoryinit,
  title     = {Breaking Random-Init Symmetry: Theory-Informed Initialization for ReLU Networks},
  author    = {Al Ammiri, Anass},
  booktitle = {ICML 2026 Workshop on Weight-Space Symmetries (WSS)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=6HWPQVqio1},
  note      = {Workshop paper (non-archival)}
}
```

## License
MIT.

## Acknowledgements
Builds on the linear-mode-connectivity / weight-symmetry line of work (Git Re-Basin, REPAIR, and related).
