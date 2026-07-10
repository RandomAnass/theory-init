#!/usr/bin/env python3
"""run_benchmarks.py — Real-world benchmark experiments.

Four datasets with an injectable domain theory:
  B1: Airfoil Self-Noise   (UCI #291, 5 features, 1503 samples)
  B2: Concrete Strength    (UCI #165, 8 features, 1030 samples)
  B3: Friedman #1          (synthetic, 10 features, configurable)
  B4: Yacht Hydrodynamics  (UCI #243, 6 features, 308 samples)

Each benchmark has a partial-knowledge f_approx that encodes known physics
for some features. Theory-init encodes f_approx as ReLU weights; remaining
neurons are He-initialized. We compare against He, Xavier, Orthogonal, LSUV,
and data-dependent init.

Usage:
    python run_benchmarks.py                        # run all 4 benchmarks
    python run_benchmarks.py --benchmarks B1 B3     # subset
    python run_benchmarks.py --seeds 5 --quick      # fast mode
    python run_benchmarks.py --device cuda           # GPU
"""
import argparse, json, os, sys, time, logging
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

logger = logging.getLogger(__name__)

import _bootstrap  # noqa: F401  (puts ../src and this dir on sys.path)
from model import ReLUNet
import initializers
from configs import DEVICE

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ============================================================
# DATA LOADING
# ============================================================

def _download(urls, cache_path: Path, member: str = None) -> Path:
    """Fetch a dataset from the first working URL into cache_path.

    `urls` is tried in order, so we prefer the current UCI
    `static/public/<id>` archive and fall back to the legacy mirror. A `.zip`
    URL is fetched and `member` is extracted from it. There is NO synthetic
    fallback: if every source fails this raises, so a run can never silently
    train on fabricated data.
    """
    cache_path = Path(cache_path)
    if cache_path.exists():
        logger.info("Using cached %s", cache_path)
        return cache_path
    if isinstance(urls, str):
        urls = [urls]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    import urllib.request, io, zipfile
    errors = []
    for url in urls:
        try:
            logger.info("Downloading %s → %s", url, cache_path)
            if url.lower().endswith(".zip"):
                raw = urllib.request.urlopen(url, timeout=60).read()
                zf = zipfile.ZipFile(io.BytesIO(raw))
                names = [n for n in zf.namelist() if not n.endswith("/")]
                if member is None:
                    pick = names[0]
                else:
                    pick = next((n for n in names
                                 if Path(n).name.lower() == member.lower()), None)
                    if pick is None:
                        raise FileNotFoundError("%s not in zip %s" % (member, names))
                with zf.open(pick) as src, open(cache_path, "wb") as dst:
                    dst.write(src.read())
            else:
                urllib.request.urlretrieve(url, cache_path)
            return cache_path
        except Exception as e:  # noqa: BLE001 - try the next mirror
            errors.append("%s: %s" % (url, e))
            logger.warning("Download failed (%s); trying next source", e)
    raise RuntimeError(
        "Could not download real dataset to %s; all sources failed. Fix the "
        "URL or place the file manually -- we do NOT substitute synthetic "
        "data. Errors:\n%s" % (cache_path, "\n".join(errors)))


def load_airfoil() -> dict:
    """Load Airfoil Self-Noise dataset (UCI #291).
    Features: frequency, angle_of_attack, chord_length, velocity, displacement_thickness
    Target: sound_pressure_level (dB)
    """
    cache = Path(__file__).parent / "data" / "airfoil_self_noise.dat"
    urls = ["https://archive.ics.uci.edu/static/public/291/airfoil+self+noise.zip",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/00291/airfoil_self_noise.dat"]
    _download(urls, cache, member="airfoil_self_noise.dat")
    data = np.loadtxt(cache, dtype=np.float64)
    X = data[:, :5]  # frequency, angle, chord, velocity, thickness
    y = data[:, 5:6]  # sound pressure level
    return {'X': X, 'y': y, 'feature_names': [
        'frequency', 'angle_of_attack', 'chord_length', 'velocity', 'displacement_thickness'],
        'target_name': 'sound_pressure_level', 'name': 'airfoil'}


def load_concrete() -> dict:
    """Load Concrete Compressive Strength dataset (UCI #165).
    Features: cement, slag, fly_ash, water, superplasticizer, coarse_agg, fine_agg, age
    Target: compressive_strength (MPa)
    """
    cache = Path(__file__).parent / "data" / "concrete_data.csv"
    urls = ["https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/concrete/compressive/Concrete_Data.xls"]
    cache_xls = Path(__file__).parent / "data" / "Concrete_Data.xls"

    if cache.exists():
        data = np.loadtxt(cache, delimiter=',', skiprows=1, dtype=np.float64)
    elif cache_xls.exists():
        import pandas as pd
        df = pd.read_excel(cache_xls)
        data = df.values.astype(np.float64)
        np.savetxt(cache, data, delimiter=',',
                   header=','.join(df.columns), comments='')
    else:
        if not cache_xls.exists():
            _download(urls, cache_xls, member="Concrete_Data.xls")
        import pandas as pd
        df = pd.read_excel(cache_xls)
        data = df.values.astype(np.float64)
        np.savetxt(cache, data, delimiter=',',
                   header=','.join(df.columns), comments='')

    X = data[:, :8]
    y = data[:, 8:9]
    return {'X': X, 'y': y, 'feature_names': [
        'cement', 'slag', 'fly_ash', 'water', 'superplasticizer',
        'coarse_agg', 'fine_agg', 'age'],
        'target_name': 'compressive_strength', 'name': 'concrete'}


def load_yacht() -> dict:
    """Load Yacht Hydrodynamics dataset (UCI #243).
    Features:
      [0] longitudinal_position  — longitudinal position of center of buoyancy
      [1] prismatic_coefficient  — prismatic coefficient
      [2] length_displacement    — length–displacement ratio
      [3] beam_draught           — beam–draught ratio
      [4] length_beam             — length–beam ratio
      [5] froude_number           — Froude number
    Target: residuary_resistance (per unit weight of displacement)

    308 samples.  The Froude number is the dominant factor in wave-making
    resistance (naval architecture textbook knowledge).
    """
    cache = Path(__file__).parent / "data" / "yacht_hydrodynamics.data"
    urls = ["https://archive.ics.uci.edu/static/public/243/yacht+hydrodynamics.zip",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/00243/yacht_hydrodynamics.data"]
    _download(urls, cache, member="yacht_hydrodynamics.data")
    # File is whitespace-separated, may have trailing blanks
    data = np.loadtxt(cache, dtype=np.float64)
    X = data[:, :6]
    y = data[:, 6:7]
    return {
        'X': X, 'y': y,
        'feature_names': [
            'longitudinal_position', 'prismatic_coefficient',
            'length_displacement', 'beam_draught',
            'length_beam', 'froude_number'],
        'target_name': 'residuary_resistance',
        'name': 'yacht',
    }


def load_friedman1(n_samples=2000, noise=1.0, seed=42) -> dict:
    """Generate Friedman #1 dataset.
    y = 10*sin(pi*x1*x2) + 20*(x3-0.5)^2 + 10*x4 + 5*x5 + noise
    x6...x10 are irrelevant noise features.
    """
    rng = np.random.RandomState(seed)
    X = rng.uniform(0, 1, (n_samples, 10))
    y = (10 * np.sin(np.pi * X[:, 0] * X[:, 1])
         + 20 * (X[:, 2] - 0.5)**2
         + 10 * X[:, 3]
         + 5 * X[:, 4]
         + noise * rng.randn(n_samples))
    return {'X': X, 'y': y[:, None], 'feature_names': [f'x{i+1}' for i in range(10)],
            'target_name': 'y', 'name': 'friedman1'}


def load_energy() -> dict:
    """Load Energy Efficiency dataset (UCI #242).

    Features (Tsanas & Xifara, 2012):
      [0] relative_compactness   (surface/volume ratio)
      [1] surface_area            (m²)
      [2] wall_area               (m²)
      [3] roof_area               (m²)
      [4] overall_height           (m, 3.5 or 7.0)
      [5] orientation              (2,3,4,5 → N,E,S,W)
      [6] glazing_area             (fraction 0–0.4)
      [7] glazing_area_distribution (0–5)

    Target: Y1 = heating load (kWh/m²).  Y2 (cooling load) is dropped
    following the Hernández-Lobato / Gal benchmark standard.

    768 samples.
    """
    cache = Path(__file__).parent / "data" / "energy_efficiency.csv"
    cache_xlsx = Path(__file__).parent / "data" / "ENB2012_data.xlsx"
    urls = ["https://archive.ics.uci.edu/static/public/242/energy+efficiency.zip",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"]

    if cache.exists():
        data = np.loadtxt(cache, delimiter=',', skiprows=1, dtype=np.float64)
    elif cache_xlsx.exists():
        import pandas as pd
        df = pd.read_excel(cache_xlsx)
        data = df.dropna().values.astype(np.float64)
        np.savetxt(cache, data, delimiter=',',
                   header=','.join(df.columns), comments='')
    else:
        if not cache_xlsx.exists():
            _download(urls, cache_xlsx, member="ENB2012_data.xlsx")
        import pandas as pd
        df = pd.read_excel(cache_xlsx)
        data = df.dropna().values.astype(np.float64)
        np.savetxt(cache, data, delimiter=',',
                   header=','.join(df.columns), comments='')

    X = data[:, :8]
    y = data[:, 8:9]  # Y1 = heating load only
    return {
        'X': X, 'y': y,
        'feature_names': [
            'relative_compactness', 'surface_area', 'wall_area',
            'roof_area', 'overall_height', 'orientation',
            'glazing_area', 'glazing_area_distribution'],
        'target_name': 'heating_load', 'name': 'energy',
    }


def load_kin8nm() -> dict:
    """Load Kin8nm dataset (forward kinematics of 8-link robot arm).

    Features: 8 joint angles (θ₁ … θ₈).
    Target: distance of end-effector to a fixed target point.

    8192 samples.  Non-linear variant with medium non-linearity.
    Standard Hernández-Lobato / Gal benchmark dataset.
    """
    cache = Path(__file__).parent / "data" / "kin8nm.csv"
    urls = ["https://www.openml.org/data/get_csv/3626/dataset_2175_kin8nm.arff",
            "https://api.openml.org/data/v1/download/3626/kin8nm.arff"]

    if not cache.exists():
        _download(urls, cache)
    # OpenML ARFF CSV has a header line
    data = np.loadtxt(cache, delimiter=',', skiprows=1, dtype=np.float64)

    X = data[:, :8]
    y = data[:, 8:9]
    return {
        'X': X, 'y': y,
        'feature_names': [f'theta{i+1}' for i in range(8)],
        'target_name': 'y', 'name': 'kin8nm',
    }


# ============================================================
# NORMALISATION
# ============================================================

def normalise_data(X, y, seed=0, test_frac=0.2):
    """Normalise features to [-1,1], targets to zero mean unit variance.
    Returns train/test split with normalisation parameters."""
    rng = np.random.RandomState(seed)
    n = X.shape[0]
    idx = rng.permutation(n)
    n_test = int(n * test_frac)
    train_idx, test_idx = idx[n_test:], idx[:n_test]

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Feature normalisation: [-1, 1]
    x_min = X_train.min(axis=0)
    x_max = X_train.max(axis=0)
    x_range = np.maximum(x_max - x_min, 1e-12)
    X_train_n = 2 * (X_train - x_min) / x_range - 1
    X_test_n = 2 * (X_test - x_min) / x_range - 1

    # Target normalisation: zero mean, unit variance
    y_mean = y_train.mean()
    y_std = max(y_train.std(), 1e-12)
    y_train_n = (y_train - y_mean) / y_std
    y_test_n = (y_test - y_mean) / y_std

    return {
        'x_train': X_train_n, 'y_train': y_train_n,
        'x_test': X_test_n, 'y_test': y_test_n,
        'x_min': x_min, 'x_max': x_max, 'x_range': x_range,
        'y_mean': y_mean, 'y_std': y_std,
        'train_idx': train_idx, 'test_idx': test_idx,
    }


# ============================================================
# PARTIAL-KNOWLEDGE THEORY INIT
# ============================================================

def _theory_init_airfoil(arch, seed=0):
    """Build theory-init weights for Airfoil: encode BPM scaling laws.

    Physics subnetwork (2 neurons):
      n0: computes velocity^5 proxy → 5 * x_velocity (in normalised coords)
      n1: computes Strouhal proxy → x_freq - x_velocity + x_thickness

    Features (normalised to [-1,1]):
      [0] frequency, [1] angle_of_attack, [2] chord_length,
      [3] velocity, [4] displacement_thickness
    """
    d_in = arch[0]
    assert d_in == 5

    rng = np.random.RandomState(seed + 8888)
    L = len(arch) - 1  # number of layers
    weights = []

    # Layer 1: 2 physics neurons + rest He-random
    h1 = arch[1]
    W1 = np.zeros((h1, d_in), dtype=np.float64)
    b1 = np.zeros((h1,), dtype=np.float64)

    # Physics neuron 0: velocity power-law (5 * log(v) proxy, which in
    # normalised linear space is just a strong weight on velocity feature)
    W1[0, 3] = 5.0   # velocity feature gets large weight
    b1[0] = 0.0

    # Physics neuron 1: Strouhal number proxy (f * δ* / U)
    # In normalised space: x_freq + x_thickness - x_velocity
    W1[1, 0] = 1.0    # frequency
    W1[1, 4] = 1.0    # displacement thickness
    W1[1, 3] = -1.0   # inverse velocity
    b1[1] = 0.0

    # Remaining neurons: small He-random
    if h1 > 2:
        he_std = np.sqrt(2.0 / d_in) * 0.1
        W1[2:, :] = rng.randn(h1 - 2, d_in) * he_std
        b1[2:] = 0.0
    weights.append((W1, b1))

    # Middle layers: identity + small perturbation
    for li in range(1, L - 1):
        ni, no = arch[li], arch[li + 1]
        W = np.zeros((no, ni), dtype=np.float64)
        k = min(ni, no)
        W[:k, :k] = np.eye(k, dtype=np.float64)
        noise = rng.randn(no, ni) * 0.01
        W += noise
        b = np.zeros((no,), dtype=np.float64)
        weights.append((W, b))

    # Output layer: small random (the ridge regression or training will set this)
    ni, no = arch[-2], arch[-1]
    W_out = rng.randn(no, ni) * np.sqrt(2.0 / ni) * 0.1
    b_out = np.zeros((no,), dtype=np.float64)
    weights.append((W_out, b_out))

    return weights


def _theory_init_concrete(arch, seed=0):
    """Build theory-init weights for Concrete: encode Abrams' law.

    Physics subnetwork (2 neurons):
      n0: cement/water ratio proxy → x_cement - x_water
      n1: log(age) proxy → x_age (with positive bias to keep ReLU active)

    Features (normalised to [-1,1]):
      [0] cement, [1] slag, [2] fly_ash, [3] water,
      [4] superplasticizer, [5] coarse_agg, [6] fine_agg, [7] age
    """
    d_in = arch[0]
    assert d_in == 8

    rng = np.random.RandomState(seed + 9999)
    L = len(arch) - 1
    weights = []

    h1 = arch[1]
    W1 = np.zeros((h1, d_in), dtype=np.float64)
    b1 = np.zeros((h1,), dtype=np.float64)

    # Physics neuron 0: cement/water ratio (Abrams' dominant variable)
    W1[0, 0] = 2.0    # cement (positive: more cement → stronger)
    W1[0, 3] = -2.0   # water (negative: more water → weaker)
    b1[0] = 1.0        # bias to keep ReLU active in the useful range

    # Physics neuron 1: age effect (log-like, positive)
    W1[1, 7] = 3.0    # age gets strong weight
    b1[1] = 1.0        # keep in active ReLU regime

    # Remaining neurons: small He-random
    if h1 > 2:
        he_std = np.sqrt(2.0 / d_in) * 0.1
        W1[2:, :] = rng.randn(h1 - 2, d_in) * he_std
        b1[2:] = 0.0
    weights.append((W1, b1))

    # Middle layers
    for li in range(1, L - 1):
        ni, no = arch[li], arch[li + 1]
        W = np.eye(no, ni, dtype=np.float64) if no <= ni else np.zeros((no, ni), dtype=np.float64)
        if no <= ni:
            pass  # identity already set
        else:
            k = min(ni, no)
            W[:k, :k] = np.eye(k, dtype=np.float64)
        W += rng.randn(no, ni) * 0.01
        b = np.zeros((no,), dtype=np.float64)
        weights.append((W, b))

    # Output layer
    ni, no = arch[-2], arch[-1]
    W_out = rng.randn(no, ni) * np.sqrt(2.0 / ni) * 0.1
    b_out = np.zeros((no,), dtype=np.float64)
    weights.append((W_out, b_out))

    return weights


def _theory_init_friedman(arch, seed=0):
    """Build theory-init weights for Friedman #1.

    We pretend to know: 20*(x3-0.5)^2 + 10*x4 + 5*x5
    We DON'T know: 10*sin(pi*x1*x2)

    Physics subnetwork (3 neurons for the known part):
      n0: x3 feature (for squaring)
      n1: x4 feature (linear)
      n2: x5 feature (linear)
      n3: -(x3-0.5) feature (for ReLU-based squaring approx)

    For the x3^2 term, we use a ReLU approximation:
      x^2 ≈ ReLU(x) * scale in hidden layer, refined by training.
      More precisely: init neurons sensitive to x3 with spread biases.

    Features (normalised to [-1,1]):
      [0] x1, [1] x2, [2] x3, [3] x4, [4] x5, [5-9] noise
    """
    d_in = arch[0]
    assert d_in == 10

    rng = np.random.RandomState(seed + 7654)
    L = len(arch) - 1
    weights = []

    h1 = arch[1]
    W1 = np.zeros((h1, d_in), dtype=np.float64)
    b1 = np.zeros((h1,), dtype=np.float64)

    # Physics neuron 0: x4 (linear term, coefficient 10)
    W1[0, 3] = 3.0    # strong weight on x4
    b1[0] = 0.5

    # Physics neuron 1: x5 (linear term, coefficient 5)
    W1[1, 4] = 2.0    # strong weight on x5
    b1[1] = 0.5

    # Physics neurons 2-5: spread neurons for x3 (to approximate squaring)
    for k in range(4):
        W1[2 + k, 2] = 2.0 * (1 if k < 2 else -1)  # ±x3
        b1[2 + k] = -0.5 + 0.5 * k  # spread biases

    # Physics neurons 6-7: zero weight on noise features x6-x10
    # (This is automatic since W1 is zero-initialized for noise features)

    # Remaining neurons: small He-random (for learning sin(pi*x1*x2))
    n_physics = 6
    if h1 > n_physics:
        he_std = np.sqrt(2.0 / d_in) * 0.1
        W1[n_physics:, :] = rng.randn(h1 - n_physics, d_in) * he_std
        # Give some of these neurons access to x1, x2 (the unknown interaction)
        n_x1x2 = min(8, h1 - n_physics)
        for j in range(n_x1x2):
            W1[n_physics + j, 0] = rng.randn() * 0.5  # x1
            W1[n_physics + j, 1] = rng.randn() * 0.5  # x2
        b1[n_physics:] = 0.0
    weights.append((W1, b1))

    # Middle layers
    for li in range(1, L - 1):
        ni, no = arch[li], arch[li + 1]
        W = np.zeros((no, ni), dtype=np.float64)
        k = min(ni, no)
        W[:k, :k] = np.eye(k, dtype=np.float64)
        W += rng.randn(no, ni) * 0.01
        b = np.zeros((no,), dtype=np.float64)
        weights.append((W, b))

    # Output layer
    ni, no = arch[-2], arch[-1]
    W_out = rng.randn(no, ni) * np.sqrt(2.0 / ni) * 0.1
    b_out = np.zeros((no,), dtype=np.float64)
    weights.append((W_out, b_out))

    return weights


def _theory_init_yacht(arch, seed=0):
    """Build theory-init weights for Yacht Hydrodynamics.

    Naval architecture domain knowledge:
      - Residuary resistance is dominated by wave-making resistance.
      - Wave-making resistance scales roughly as Fr^4 below hull speed (Fr<0.4)
        and increases sharply above hull speed.
      - The Froude number (feature 5) is BY FAR the most important variable.
      - Prismatic coefficient (feature 1) modulates wave-making resistance.

    Physics subnetwork (4 neurons):
      n0: Strong positive weight on Froude number (captures main scaling)
      n1: Negative Froude + positive bias → captures low-Fr regime via ReLU
      n2: Prismatic × Froude interaction proxy
      n3: Froude^2 approximation via spread bias

    Features (normalised to [-1,1]):
      [0] longitudinal_position, [1] prismatic_coefficient,
      [2] length_displacement, [3] beam_draught,
      [4] length_beam, [5] froude_number
    """
    d_in = arch[0]
    assert d_in == 6

    rng = np.random.RandomState(seed + 6543)
    L = len(arch) - 1
    weights = []

    h1 = arch[1]
    W1 = np.zeros((h1, d_in), dtype=np.float64)
    b1 = np.zeros((h1,), dtype=np.float64)

    # Physics neuron 0: main Froude scaling (strong positive)
    W1[0, 5] = 5.0    # Froude number gets dominant weight
    b1[0] = 0.5        # bias to keep active across normalised range

    # Physics neuron 1: low-Froude regime (negative Froude → active only at low Fr)
    W1[1, 5] = -3.0
    b1[1] = 1.5         # ReLU active when Froude < ~0.5 (in normalised coords)

    # Physics neuron 2: prismatic coefficient × Froude interaction
    W1[2, 1] = 2.0    # prismatic coefficient
    W1[2, 5] = 2.0    # Froude number
    b1[2] = 0.0

    # Physics neuron 3: Froude spread neuron (for approximating nonlinear scaling)
    W1[3, 5] = 4.0
    b1[3] = -1.0       # only active at high Froude

    # Remaining neurons: small He-random
    n_physics = 4
    if h1 > n_physics:
        he_std = np.sqrt(2.0 / d_in) * 0.1
        W1[n_physics:, :] = rng.randn(h1 - n_physics, d_in) * he_std
        b1[n_physics:] = 0.0
    weights.append((W1, b1))

    # Middle layers: identity + small perturbation
    for li in range(1, L - 1):
        ni, no = arch[li], arch[li + 1]
        W = np.zeros((no, ni), dtype=np.float64)
        k = min(ni, no)
        W[:k, :k] = np.eye(k, dtype=np.float64)
        W += rng.randn(no, ni) * 0.01
        b = np.zeros((no,), dtype=np.float64)
        weights.append((W, b))

    # Output layer
    ni, no = arch[-2], arch[-1]
    W_out = rng.randn(no, ni) * np.sqrt(2.0 / ni) * 0.1
    b_out = np.zeros((no,), dtype=np.float64)
    weights.append((W_out, b_out))

    return weights


def _theory_init_energy(arch, seed=0):
    """Build theory-init weights for Energy Efficiency: encode ISO 13790 priors.

    Domain knowledge (building physics, no data leakage):
      - Heating load ∝ heat loss through envelope surfaces.
      - Q_H ∝ U_wall · A_wall + U_roof · A_roof + U_glass · A_glass.
      - Glass has ~10× higher U-value than wall (U_glass ≈ 5.0, U_wall ≈ 0.5).
      - Higher compactness (X0) → lower surface/volume → lower heat loss.
      - Orientation (X5) has near-zero effect on heating load.
      - Overall height (X4) correlates with number of floors (3.5m = 1, 7m = 2).

    Physics subnetwork (3 neurons):
      n0: wall area loss proxy → positive weight on wall_area
      n1: glazing loss proxy  → strong weight on glazing_area (higher U-value)
      n2: compactness benefit → negative compactness (lower → less loss)

    Features (normalised to [-1,1]):
      [0] relative_compactness, [1] surface_area, [2] wall_area,
      [3] roof_area, [4] overall_height, [5] orientation,
      [6] glazing_area, [7] glazing_area_distribution
    """
    d_in = arch[0]
    assert d_in == 8

    rng = np.random.RandomState(seed + 5555)
    L = len(arch) - 1
    weights = []

    h1 = arch[1]
    W1 = np.zeros((h1, d_in), dtype=np.float64)
    b1 = np.zeros((h1,), dtype=np.float64)

    # Physics neuron 0: envelope loss ∝ wall_area + roof_area
    W1[0, 2] = 2.0    # wall_area
    W1[0, 3] = 1.5    # roof_area
    b1[0] = 1.0        # keep ReLU active

    # Physics neuron 1: glazing dominates heat loss (U_glass >> U_wall)
    W1[1, 6] = 5.0    # glazing_area (fraction) — strongest driver
    W1[1, 1] = 1.0    # surface_area (total envelope)
    b1[1] = 0.5

    # Physics neuron 2: compactness benefit (negative → more compact = less loss)
    W1[2, 0] = -3.0   # relative_compactness (higher = less heat loss)
    W1[2, 4] = 1.5    # overall_height (taller = more surface = more loss)
    b1[2] = 1.0

    # Orientation (X5) has near-zero effect — leave weights at 0
    # Remaining neurons: small He-random
    n_physics = 3
    if h1 > n_physics:
        he_std = np.sqrt(2.0 / d_in) * 0.1
        W1[n_physics:, :] = rng.randn(h1 - n_physics, d_in) * he_std
        b1[n_physics:] = 0.0
    weights.append((W1, b1))

    # Middle layers: identity + small perturbation
    for li in range(1, L - 1):
        ni, no = arch[li], arch[li + 1]
        W = np.zeros((no, ni), dtype=np.float64)
        k = min(ni, no)
        W[:k, :k] = np.eye(k, dtype=np.float64)
        W += rng.randn(no, ni) * 0.01
        b = np.zeros((no,), dtype=np.float64)
        weights.append((W, b))

    # Output layer: small random
    ni, no = arch[-2], arch[-1]
    W_out = rng.randn(no, ni) * np.sqrt(2.0 / ni) * 0.1
    b_out = np.zeros((no,), dtype=np.float64)
    weights.append((W_out, b_out))

    return weights


def _theory_init_kin8nm(arch, seed=0):
    """Build theory-init weights for Kin8nm: encode forward kinematics priors.

    Domain knowledge (robotics, no data leakage):
      - 8 joint angles → end-effector distance.
      - Cumulative angle structure: φᵢ = Σⱼ≤ᵢ θⱼ (lower triangular).
      - For a planar arm: x = Σ lᵢ cos(φᵢ), y = Σ lᵢ sin(φᵢ).
      - Near-zero angles: cos(φ) ≈ 1 - φ²/2, sin(φ) ≈ φ.
      - First joints (θ₁,θ₂) dominate since errors propagate outward.

    Physics subnetwork (3 neurons):
      n0: cumulative sum → lower-triangular weighting (proximal joints)
      n1: negative cumulative sum → captures opposing direction
      n2: proximal joint dominance → strong weight on θ₁, θ₂

    Features (normalised to [-1,1]):
      [0] θ₁, [1] θ₂, …, [7] θ₈
    """
    d_in = arch[0]
    assert d_in == 8

    rng = np.random.RandomState(seed + 4444)
    L = len(arch) - 1
    weights = []

    h1 = arch[1]
    W1 = np.zeros((h1, d_in), dtype=np.float64)
    b1 = np.zeros((h1,), dtype=np.float64)

    # Physics neuron 0: cumulative sum (lower-triangular)
    # φᵢ = Σⱼ≤ᵢ θⱼ  →  weight decays for distal joints
    for j in range(8):
        W1[0, j] = (8 - j) / 8.0   # proximal joints contribute more
    b1[0] = 0.5

    # Physics neuron 1: negative cumulative (opposing arm configuration)
    for j in range(8):
        W1[1, j] = -(8 - j) / 8.0
    b1[1] = 0.5

    # Physics neuron 2: proximal joint dominance (θ₁, θ₂ matter most)
    W1[2, 0] = 3.0   # θ₁ — largest lever arm
    W1[2, 1] = 2.0   # θ₂ — second largest
    b1[2] = 0.5

    # Remaining neurons: small He-random
    n_physics = 3
    if h1 > n_physics:
        he_std = np.sqrt(2.0 / d_in) * 0.1
        W1[n_physics:, :] = rng.randn(h1 - n_physics, d_in) * he_std
        b1[n_physics:] = 0.0
    weights.append((W1, b1))

    # Middle layers: identity + small perturbation
    for li in range(1, L - 1):
        ni, no = arch[li], arch[li + 1]
        W = np.zeros((no, ni), dtype=np.float64)
        k = min(ni, no)
        W[:k, :k] = np.eye(k, dtype=np.float64)
        W += rng.randn(no, ni) * 0.01
        b = np.zeros((no,), dtype=np.float64)
        weights.append((W, b))

    # Output layer: small random
    ni, no = arch[-2], arch[-1]
    W_out = rng.randn(no, ni) * np.sqrt(2.0 / ni) * 0.1
    b_out = np.zeros((no,), dtype=np.float64)
    weights.append((W_out, b_out))

    return weights


THEORY_INIT_FUNCS = {
    'airfoil': _theory_init_airfoil,
    'concrete': _theory_init_concrete,
    'friedman1': _theory_init_friedman,
    'yacht': _theory_init_yacht,
    'energy': _theory_init_energy,
    'kin8nm': _theory_init_kin8nm,
}


# ============================================================
# SINGLE RUN
# ============================================================

def run_single_benchmark(bench_name, data_dict, method, arch, seed,
                         epochs, lr, log_every, device,
                         return_predictions=False):
    """Run a single benchmark experiment."""
    norm = normalise_data(data_dict['X'], data_dict['y'], seed=seed)

    # Convert to format expected by trainer
    data = {
        'x_train': norm['x_train'],
        'y_train': norm['y_train'],
        'x_test': norm['x_test'],
        'y_test': norm['y_test'],
    }

    d_in = arch[0]

    if method == 'theory':
        # Build partial-knowledge theory-init weights
        init_func = THEORY_INIT_FUNCS[bench_name]
        weights_list = init_func(arch, seed=seed)
        # Create network
        net = ReLUNet(arch, weights_list).to(device)
    elif method == 'data_dependent':
        # He-init + ridge regression output layer
        net = ReLUNet(arch).to(device)
        x_t = torch.tensor(data['x_train'], dtype=torch.float64, device=device)
        y_t = torch.tensor(data['y_train'], dtype=torch.float64, device=device)
        initializers.data_dependent_init(net, x_t, y_t)
    elif method == 'lsuv':
        weights_list = initializers._random_init(arch, seed, mode='orthogonal')
        net = ReLUNet(arch, weights_list).to(device)
        x_t = torch.tensor(data['x_train'][:512], dtype=torch.float64, device=device)
        initializers.lsuv_init(net, x_t)
    else:
        # he, xavier, orthogonal, lecun
        weights_list = initializers._random_init(arch, seed, mode=method)
        net = ReLUNet(arch, weights_list).to(device)

    # Convert data to tensors
    x_train = torch.tensor(data['x_train'], dtype=torch.float64, device=device)
    y_train = torch.tensor(data['y_train'], dtype=torch.float64, device=device)
    x_test = torch.tensor(data['x_test'], dtype=torch.float64, device=device)
    y_test = torch.tensor(data['y_test'], dtype=torch.float64, device=device)

    # Init MSE
    net.eval()
    with torch.no_grad():
        init_pred = net(x_test)
        init_mse = float(nn.functional.mse_loss(init_pred, y_test))
        init_pred_train = net(x_train)
        init_train_mse = float(nn.functional.mse_loss(init_pred_train, y_train))

    # Train
    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    bs = min(4096 if 'cuda' in str(device) else 256, x_train.shape[0])
    n_train = x_train.shape[0]

    # Seeded generator for reproducible shuffling (matches trainer.py convention)
    gen = torch.Generator(device='cpu')  # randperm generator always on CPU
    gen.manual_seed(seed + 1000)

    logs = []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        # Mini-batch SGD
        perm = torch.randperm(n_train, generator=gen)
        if 'cuda' in str(device):
            perm = perm.to(device)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n_train, bs):
            idx = perm[start:start + bs]
            xb, yb = x_train[idx], y_train[idx]
            pred = net(xb)
            loss = nn.functional.mse_loss(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        if epoch % log_every == 0 or epoch == epochs:
            net.eval()
            with torch.no_grad():
                test_pred = net(x_test)
                test_mse = float(nn.functional.mse_loss(test_pred, y_test))
                train_pred = net(x_train)
                train_mse = float(nn.functional.mse_loss(train_pred, y_train))
            net.train()
            logs.append({
                'epoch': epoch,
                'train_mse': train_mse,
                'test_mse': test_mse,
                'wall_time_s': time.time() - t0,
            })

    # Final
    net.eval()
    with torch.no_grad():
        final_pred = net(x_test)
        final_mse = float(nn.functional.mse_loss(final_pred, y_test))
        final_train = net(x_train)
        final_train_mse = float(nn.functional.mse_loss(final_train, y_train))

    total_time = time.time() - t0

    # Epochs to thresholds (on test MSE); -1 means not reached
    epochs_to_1 = -1
    epochs_to_01 = -1
    epochs_to_001 = -1
    for l in logs:
        if l['test_mse'] < 1.0 and epochs_to_1 < 0:
            epochs_to_1 = l['epoch']
        if l['test_mse'] < 0.1 and epochs_to_01 < 0:
            epochs_to_01 = l['epoch']
        if l['test_mse'] < 0.01 and epochs_to_001 < 0:
            epochs_to_001 = l['epoch']

    result = {
        'benchmark': bench_name,
        'method': method,
        'arch': arch,
        'seed': seed,
        'n_params': sum(p.numel() for p in net.parameters()),
        'n_train': n_train,
        'n_test': x_test.shape[0],
        'init_mse': init_mse,
        'init_train_mse': init_train_mse,
        'final_mse': final_mse,
        'final_train_mse': final_train_mse,
        'total_time_s': total_time,
        'epochs': epochs,
        'epochs_to_1': epochs_to_1,
        'epochs_to_01': epochs_to_01,
        'epochs_to_001': epochs_to_001,
        'logs': logs,
    }

    if return_predictions:
        y_std = norm['y_std']
        y_mean = norm['y_mean']
        result['y_pred_test'] = (final_pred.cpu().numpy().ravel() * y_std + y_mean).tolist()
        result['y_true_test'] = (y_test.cpu().numpy().ravel() * y_std + y_mean).tolist()
        result['init_pred_test'] = (init_pred.cpu().numpy().ravel() * y_std + y_mean).tolist()
        result['test_idx'] = norm['test_idx'].tolist()

    return result


# ============================================================
# MAIN
# ============================================================

BENCHMARK_LOADERS = {
    'B1': ('airfoil', load_airfoil),
    'B2': ('concrete', load_concrete),
    'B3': ('friedman1', load_friedman1),
    'B4': ('yacht', load_yacht),
    'B5': ('energy', load_energy),
    'B6': ('kin8nm', load_kin8nm),
}

ALL_METHODS = ['theory', 'he', 'xavier', 'orthogonal', 'lsuv', 'data_dependent']


def save_results(results, filename):
    """Save results as JSON."""
    path = RESULTS_DIR / filename
    with open(path, 'w') as f:
        json.dump(results, f, indent=1, default=str)
    logger.info("Saved %d results → %s", len(results), path)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)-8s %(name)s: %(message)s',
        datefmt='%H:%M:%S',
    )

    parser = argparse.ArgumentParser(description="Real-World Benchmark Experiments")
    parser.add_argument('--benchmarks', nargs='+', default=['B1', 'B2', 'B3', 'B4', 'B5', 'B6'],
                        choices=['B1', 'B2', 'B3', 'B4', 'B5', 'B6'])
    parser.add_argument('--methods', nargs='+', default=ALL_METHODS)
    parser.add_argument('--seeds', type=int, default=20)
    parser.add_argument('--epochs', type=int, default=3000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--device', type=str, default=DEVICE)
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode: 3 seeds, 500 epochs')
    parser.add_argument('--out', type=str, default=None)
    args = parser.parse_args()

    if args.quick:
        args.seeds = 3
        args.epochs = 500

    torch.manual_seed(0)
    np.random.seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    all_results = []

    for bench_key in args.benchmarks:
        bench_name, loader = BENCHMARK_LOADERS[bench_key]

        logger.info("=" * 60)
        logger.info("BENCHMARK %s: %s", bench_key, bench_name)
        logger.info("=" * 60)

        # Load data
        data_dict = loader() if bench_name != 'friedman1' else loader(n_samples=2000)
        d_in = data_dict['X'].shape[1]
        n_samples = data_dict['X'].shape[0]
        arch = [d_in, 64, 64, 64, 1]

        logger.info("  Dataset: %d samples × %d features", n_samples, d_in)
        logger.info("  Architecture: %s (%d params)",
                     arch, sum((arch[i]+1)*arch[i+1] for i in range(len(arch)-1)))
        logger.info("  Methods: %s", args.methods)
        logger.info("  Seeds: %d, Epochs: %d", args.seeds, args.epochs)

        total_runs = len(args.methods) * args.seeds
        done = 0
        t0 = time.time()

        for seed in range(args.seeds):
            for method in args.methods:
                done += 1
                tag = f"[{done}/{total_runs}] {bench_name}/{method}/s{seed}"
                try:
                    r = run_single_benchmark(
                        bench_name, data_dict, method, arch, seed,
                        args.epochs, args.lr, args.log_every, args.device)
                    all_results.append(r)
                    elapsed = time.time() - t0
                    eta = elapsed / done * (total_runs - done)
                    logger.info("%s: init=%.2e final=%.2e [%.0fs, ~%.0fs left]",
                                tag, r['init_mse'], r['final_mse'], elapsed, eta)
                except Exception as e:
                    logger.error("%s: FAILED — %s", tag, e)
                    import traceback
                    traceback.print_exc()

        # Save per-benchmark results
        save_results([r for r in all_results if r['benchmark'] == bench_name],
                     f"benchmark_{bench_name}_{timestamp}.json")

    # Save combined
    fname = args.out or f"benchmarks_all_{timestamp}.json"
    save_results(all_results, fname)
    logger.info("Done! %d total results across %d benchmarks.", len(all_results), len(args.benchmarks))


if __name__ == '__main__':
    main()
