# Experiments

Paper-producing scripts only. Canonical outputs that back the paper's tables/figures are in `results/`.

## Setup
From the repo root, `pip install -e .` (exposes `model`, `initializers`, `configs`, … as top-level imports). The scripts also run straight from a source checkout without installing — `_bootstrap.py` adds `../src` and this directory to `sys.path`.

Run a script directly: `python experiments/<script>.py` (each script puts itself and `../src` on the path, so the working directory does not matter). Scripts with a CLI accept `--help` (see the "invocation" column below); the others run their full pipeline on execution.

## Data
Each script downloads/caches what it needs into `experiments/data/` (and `experiments/data/vision_datasets/` for images) on first run.

| Dataset | Used by | Mechanism | Cache |
|---|---|---|---|
| UCI Yacht (#243) | `run_benchmarks`, `lmc_experiment`, `run_init_comparison` | auto-download from `archive.ics.uci.edu` (`_download_uci_csv`) | `data/yacht_hydrodynamics.data` |
| UCI Airfoil (#291) | `run_benchmarks`, `run_init_comparison` | auto-download from `archive.ics.uci.edu` | `data/airfoil_self_noise.dat` |
| UCI Concrete (#165) | `run_benchmarks`, `lmc_experiment`, `run_init_comparison` | auto-download `.xls` (needs `pandas`+`openpyxl`/`xlrd`) | `data/concrete_data.csv` |
| UCI Energy (#242) | `run_benchmarks`, `lmc_experiment`, `run_init_comparison` | auto-download `.xlsx` (needs `pandas`+`openpyxl`) | `data/energy_efficiency.csv` |
| Friedman #1 | `run_benchmarks`, `run_init_comparison` | generated in-code (`seed=42`) | — |
| Kin8nm | `run_init_comparison` (B6) | auto-download from OpenML CSV | `data/kin8nm.csv` |
| MoleculeNet Lipophilicity (LogP) | `run_molecular`, `lmc_experiment` (e2_logp) | `deepchem.molnet.load_lipo()` if `deepchem` installed, else direct download from `deepchemdata.s3-us-west-1.amazonaws.com/.../Lipophilicity.csv`. **Requires RDKit** to featurize (Crippen atom-type counts) | `data/lipophilicity.csv` |
| MNIST / CIFAR-10 | `lmc_cnn`, `lmc_cnn_perchannel` | `torchvision.datasets` with `download=True` | `data/vision_datasets/` |
| MNIST (legacy v1) | `lmc_cnn_mnist` | `keras.datasets.mnist.load_data()` — **requires `keras`/TensorFlow** (not a declared dep). Prefer `lmc_cnn.py` (torchvision). | `results/lmc/mnist_cache.npz` |

Notes:
- Each UCI loader tries the current `archive.ics.uci.edu/static/public/<id>` zip first, then the legacy `/ml/machine-learning-databases/` mirror; if a download fails, place the file at the cache path manually.
- `run_molecular.py` needs RDKit: `pip install -e ".[molecular]"`.

## Conventions
- **float64** throughout; the MLP-LMC computation is hardware-deterministic.
- **Validation split:** a single *shared* split using seed `DATA_SEED + 9999` (not a per-seed split); use it to match the published numbers.
- **Aligned barrier `B_al`** is a max over the interpolation path and is the most environment-sensitive quantity. The deterministic columns (`B_nv`, `d_0`, `d_nv`, `d_al`) reproduce exactly; `B_al` cells are point estimates.

## Main commands
```bash
python lmc_experiment.py train        # main LMC experiment (then: analyze / plot)
python run_benchmarks.py              # UCI benchmarks
python run_init_comparison.py         # 9-method init comparison
python run_molecular.py               # molecular LogP
python lmc_cnn.py train               # CNN barriers (MNIST / CIFAR-10)
python lmc_ablations.py               # N-scan, tiny-He, regression ablations
```
`lmc_sigma_sweep.py`, `lmc_defenses.py`, `lmc_frozen.py`, `lmc_cnn_perchannel.py`, and
`lmc_weight_viz.py` run their whole pipeline on execution; they consume checkpoints from
`lmc_experiment.py train` / `lmc_cnn.py train`, so run those first. Every script accepts
`--help` where it has options. Outputs land under `results/`.

