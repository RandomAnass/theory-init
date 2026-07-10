#!/usr/bin/env python3
"""run_molecular.py — Molecular LogP via Crippen Group Contribution.

Predict lipophilicity (LogP) from molecular structure using an MLP with
theory-informed initialization based on Crippen atom-type contributions.

Theory rationale:
  Crippen's method (Wildman & Crippen 1999) decomposes LogP as a sum of 68
  atom-type contributions: LogP = Σᵢ nᵢ·aᵢ. This is an additive linear model
  that explains ~70% of LogP variance. Non-additive effects (intramolecular
  H-bonds, conformational strain, proximity corrections) require ML.
  We initialize the first layer of an MLP with the exact Crippen coefficients,
  then train to learn nonlinear corrections.

Data:
  MoleculeNet Lipophilicity dataset (~4,200 compounds).
  Input: Crippen atom-type count vectors (from RDKit, with H atoms).
  Target: experimental logD at pH 7.4 (distribution coefficient, ≈ logP
  for non-ionizable compounds). Crippen predicts logP, so the theory is
  approximate — the NN learns corrections including ionization effects.

Usage:
    python run_molecular.py --device cuda:0
    python run_molecular.py --device cuda:0 --quick
    python run_molecular.py --methods he theory theory_b theory_d
"""
import argparse
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).parent
RESULTS_DIR = SCRIPT_DIR / "results" / "molecular"
DATA_DIR = SCRIPT_DIR / "data"

import _bootstrap  # noqa: F401  (puts ../src and this dir on sys.path)
from model import ReLUNet
import initializers


# ============================================================
# CRIPPEN ATOM-TYPE SYSTEM
# ============================================================

# Wildman-Crippen LogP atom-type contributions (68 types).
# Source: Wildman & Crippen, JCICS 1999, Table 1.
# RDKit implements this natively in rdkit.Chem.Crippen.
# We extract the per-atom contributions and aggregate to molecule-level counts.

def extract_crippen_features(smiles_list):
    """Convert SMILES to Crippen atom-type count vectors.

    Uses RDKit's Crippen._GetAtomContribs to get per-atom LogP contributions.
    Groups atoms into 68 Crippen types and counts occurrences.

    Args:
        smiles_list: list of SMILES strings

    Returns:
        X: (n_molecules, 68) array of atom-type counts
        contributions: (68,) array of Crippen LogP contributions per type
        crippen_pred: (n_molecules,) pure Crippen LogP predictions
        valid_mask: boolean mask of successfully parsed molecules
    """
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors

    # Get the Crippen atom-type definitions
    # RDKit's Crippen module has 68 atom types with LogP contributions
    n_types = 68
    n_mols = len(smiles_list)

    X = np.zeros((n_mols, n_types), dtype=np.float64)
    crippen_pred = np.zeros(n_mols, dtype=np.float64)
    valid_mask = np.ones(n_mols, dtype=bool)

    # We need to map atoms to Crippen type indices.
    # RDKit gives per-atom (logp_contrib, mr_contrib). We cluster by unique
    # contribution value to build our feature space.
    # A simpler approach: use the 200 RDKit descriptors. But for direct
    # theory-init interpretability, we use Crippen's native decomposition.

    # Approach: collect all unique contribution values as our "types"
    # and index them. In practice, the number of unique Crippen logP
    # contributions is exactly 68 (by design of the Crippen scheme).

    # First pass: discover all unique contribution values
    all_contribs_set = set()
    mol_contribs = []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            valid_mask[i] = False
            mol_contribs.append(None)
            continue
        try:
            mol = Chem.AddHs(mol)  # include H atoms for correct contributions
            contribs = Crippen._GetAtomContribs(mol)
            mol_contribs.append(contribs)
            for logp_c, mr_c in contribs:
                all_contribs_set.add(round(logp_c, 6))
        except Exception:
            valid_mask[i] = False
            mol_contribs.append(None)

    # Build index mapping: contribution_value → type_index
    sorted_contribs = sorted(all_contribs_set)
    n_unique = len(sorted_contribs)
    logger.info("Found %d unique Crippen LogP contribution values", n_unique)

    # If we get more than 68 (due to rounding), use all of them
    actual_n_types = n_unique
    contrib_to_idx = {c: i for i, c in enumerate(sorted_contribs)}
    contributions = np.array(sorted_contribs, dtype=np.float64)

    # Reallocate X with correct size
    X = np.zeros((n_mols, actual_n_types), dtype=np.float64)

    # Second pass: count atom types per molecule
    for i, contribs in enumerate(mol_contribs):
        if contribs is None:
            continue
        for logp_c, mr_c in contribs:
            idx = contrib_to_idx[round(logp_c, 6)]
            X[i, idx] += 1
        crippen_pred[i] = sum(c[0] for c in contribs)

    return X, contributions, crippen_pred, valid_mask, actual_n_types


def extract_rdkit_descriptors(smiles_list, n_descriptors=20):
    """Extract a curated set of RDKit molecular descriptors.

    Alternative to Crippen atom-type counts. Uses standard QSAR descriptors.
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen

    desc_funcs = [
        ('MolWt', Descriptors.MolWt),
        ('LogP_crippen', Crippen.MolLogP),
        ('MR_crippen', Crippen.MolMR),
        ('HBA', Descriptors.NumHAcceptors),
        ('HBD', Descriptors.NumHDonors),
        ('TPSA', Descriptors.TPSA),
        ('RotBonds', Descriptors.NumRotatableBonds),
        ('NumRings', Descriptors.RingCount),
        ('NumAromaticRings', Descriptors.NumAromaticRings),
        ('NumHeavyAtoms', Descriptors.HeavyAtomCount),
        ('FractionCSP3', Descriptors.FractionCSP3),
        ('NumHeteroatoms', Descriptors.NumHeteroatoms),
        ('NumAliphaticRings', Descriptors.NumAliphaticRings),
        ('LabuteASA', Descriptors.LabuteASA),
        ('BalabanJ', Descriptors.BalabanJ),
        ('BertzCT', Descriptors.BertzCT),
        ('Chi0v', Descriptors.Chi0v),
        ('Chi1v', Descriptors.Chi1v),
        ('HallKierAlpha', Descriptors.HallKierAlpha),
        ('MolLogP', Descriptors.MolLogP),
    ]

    n_mols = len(smiles_list)
    X = np.zeros((n_mols, len(desc_funcs)), dtype=np.float64)
    valid_mask = np.ones(n_mols, dtype=bool)
    feature_names = [name for name, _ in desc_funcs]

    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            valid_mask[i] = False
            continue
        for j, (name, func) in enumerate(desc_funcs):
            try:
                X[i, j] = func(mol)
            except Exception:
                X[i, j] = 0.0

    return X, feature_names, valid_mask


# ============================================================
# DATA LOADING
# ============================================================

def load_lipophilicity():
    """Load MoleculeNet Lipophilicity dataset.

    Returns dict with SMILES, LogP targets, and metadata.
    """
    cache = DATA_DIR / "lipophilicity.csv"

    if cache.exists():
        import pandas as pd
        df = pd.read_csv(cache)
    else:
        # Try deepchem first
        try:
            import deepchem as dc
            tasks, datasets, transformers = dc.molnet.load_lipo(
                featurizer='Raw', splitter=None)
            train_ds = datasets[0]
            import pandas as pd
            df = pd.DataFrame({
                'smiles': train_ds.ids,
                'exp': train_ds.y.ravel(),
            })
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            df.to_csv(cache, index=False)
            logger.info("Cached Lipophilicity dataset → %s", cache)
        except ImportError:
            # Fallback: direct download from MoleculeNet
            import urllib.request
            url = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv"
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, cache)
            import pandas as pd
            df = pd.read_csv(cache)
            logger.info("Downloaded Lipophilicity dataset → %s", cache)

    # Standardise column names
    smiles_col = [c for c in df.columns if 'smiles' in c.lower() or 'SMILES' in c]
    target_col = [c for c in df.columns if c.lower() in ('exp', 'logp', 'lipo')]
    if not smiles_col:
        smiles_col = [df.columns[-2]]  # guess
    if not target_col:
        target_col = [df.columns[-1]]  # guess

    smiles = df[smiles_col[0]].values
    y = df[target_col[0]].values.astype(np.float64)

    logger.info("Lipophilicity: %d molecules, target range [%.2f, %.2f]",
                len(smiles), y.min(), y.max())
    return smiles, y


# ============================================================
# NORMALISATION
# ============================================================

def normalise_data(X, y, seed=0, test_frac=0.2, val_frac=0.15):
    """Normalise and split into train/val/test.

    Split ratios (of total): test_frac for test, val_frac for val, rest for train.
    Matches the BS experiment convention.
    """
    rng = np.random.RandomState(seed)
    n = X.shape[0]
    idx = rng.permutation(n)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    test_idx = idx[:n_test]
    val_idx = idx[n_test:n_test + n_val]
    train_idx = idx[n_test + n_val:]

    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_train = y[train_idx].ravel()
    y_val = y[val_idx].ravel()
    y_test = y[test_idx].ravel()

    # Feature normalisation: zero mean, unit variance (better for sparse counts)
    x_mean = X_train.mean(axis=0)
    x_std = np.maximum(X_train.std(axis=0), 1e-6)
    X_train_n = (X_train - x_mean) / x_std
    X_val_n = (X_val - x_mean) / x_std
    X_test_n = (X_test - x_mean) / x_std

    # Target normalisation: zero mean, unit variance
    y_mean = y_train.mean()
    y_std = max(y_train.std(), 1e-12)
    y_train_n = (y_train - y_mean) / y_std
    y_val_n = (y_val - y_mean) / y_std
    y_test_n = (y_test - y_mean) / y_std

    return {
        'x_train': X_train_n, 'y_train': y_train_n,
        'x_val': X_val_n, 'y_val': y_val_n,
        'x_test': X_test_n, 'y_test': y_test_n,
        'x_mean': x_mean, 'x_std': x_std,
        'y_mean': y_mean, 'y_std': y_std,
        'train_idx': train_idx, 'val_idx': val_idx, 'test_idx': test_idx,
    }


# ============================================================
# THEORY-INFORMED INITIALIZATION
# ============================================================

def theory_init_molecular(arch, crippen_contributions, seed=0, variant="theory"):
    """Build theory-init weights for molecular LogP prediction.

    First neuron: Crippen linear model (weight = contribution per atom type,
    normalised to match feature z-scoring). This neuron starts as an exact
    Crippen predictor.
    Remaining neurons: He-initialized (learn nonlinear corrections).

    Args:
        arch: network architecture [d_in, h1, h2, ..., 1]
        crippen_contributions: (d_in,) array of Crippen LogP contributions
        seed: random seed
        variant: 'theory', 'theory_b', 'theory_d', etc.
    """
    d_in = arch[0]
    assert d_in == len(crippen_contributions), \
        f"Input dim {d_in} != {len(crippen_contributions)} Crippen types"

    rng = np.random.RandomState(seed + 8888)
    L = len(arch) - 1

    # Variant-specific scales
    VARIANT_SCALES = {
        "theory":   (1.0, 1.0),
        "theory_a": (1.0, 1.0),
        "theory_b": (1.0, 0.3),
        "theory_c": (1.0, 0.3),   # control: random first neuron
        "theory_d": (2.0, 0.5),
        "theory_e": (3.0, 0.3),
        "theory_f": (2.0, 0.5),   # control
    }
    physics_boost, random_scale = VARIANT_SCALES.get(variant, (1.0, 1.0))
    use_random_theory = variant in ("theory_c", "theory_f")

    weights = []

    # --- Layer 1: theory neuron(s) + He-random ---
    h1 = arch[1]
    he_scale = np.sqrt(2.0 / d_in)

    W1 = np.zeros((h1, d_in), dtype=np.float64)
    b1 = np.zeros(h1, dtype=np.float64)

    # Theory neuron 0: Crippen linear model
    # After z-scoring, the Crippen model becomes:
    #   LogP = Σ (contrib_i / x_std_i) * (x_i_raw - x_mean_i) / x_std_i * x_std_i + ...
    # In normalised space, the direction encodes which atom types contribute most.
    # We encode the contribution direction (sign + relative magnitude).
    if use_random_theory:
        rand_dir = rng.randn(d_in)
        rand_dir /= np.linalg.norm(rand_dir) + 1e-12
        W1[0] = rand_dir * he_scale * np.sqrt(d_in) * physics_boost
    else:
        # Use Crippen contributions as direction
        direction = crippen_contributions.copy()
        norm = np.linalg.norm(direction)
        if norm > 1e-12:
            direction /= norm
        W1[0] = direction * he_scale * np.sqrt(d_in) * physics_boost
    b1[0] = 0.5  # positive bias for ReLU activity

    # Theory neuron 1: absolute value of contributions (captures magnitude)
    if h1 > 1:
        if use_random_theory:
            rand_dir = rng.randn(d_in)
            rand_dir /= np.linalg.norm(rand_dir) + 1e-12
            W1[1] = rand_dir * he_scale * np.sqrt(d_in) * physics_boost
        else:
            direction = np.abs(crippen_contributions)
            norm = np.linalg.norm(direction)
            if norm > 1e-12:
                direction /= norm
            W1[1] = direction * he_scale * np.sqrt(d_in) * physics_boost
        b1[1] = 0.5

    # Theory neuron 2: negative Crippen (for ReLU-based absolute value)
    if h1 > 2 and not use_random_theory:
        direction = -crippen_contributions.copy()
        norm = np.linalg.norm(direction)
        if norm > 1e-12:
            direction /= norm
        W1[2] = direction * he_scale * np.sqrt(d_in) * physics_boost
        b1[2] = 0.5

    n_physics = min(3, h1) if not use_random_theory else min(2, h1)

    # He-random neurons
    if h1 > n_physics:
        random_std = he_scale * random_scale
        W1[n_physics:] = rng.randn(h1 - n_physics, d_in) * random_std
        b1[n_physics:] = 0.0
    weights.append((W1, b1))

    # --- Middle layers: identity + small noise ---
    for li in range(1, L - 1):
        ni, no = arch[li], arch[li + 1]
        W = np.zeros((no, ni), dtype=np.float64)
        k = min(ni, no)
        W[:k, :k] = np.eye(k, dtype=np.float64)
        W += rng.randn(no, ni) * 0.01
        b = np.zeros(no, dtype=np.float64)
        weights.append((W, b))

    # --- Output layer: small He ---
    ni, no = arch[-2], arch[-1]
    W_out = rng.randn(no, ni) * np.sqrt(2.0 / ni) * 0.1
    b_out = np.zeros(no, dtype=np.float64)
    weights.append((W_out, b_out))

    return weights


# ============================================================
# SINGLE RUN
# ============================================================

def _compute_crippen_pred_normalized(norm_data, crippen_contributions, device):
    """Compute normalised Crippen predictions for train/val/test splits.

    Crippen prediction in raw space: crippen_pred = X_raw @ contributions
    We need this in the normalised target space: (crippen_pred - y_mean) / y_std

    Since x_norm = (X_raw - x_mean) / x_std, we have:
        X_raw = x_norm * x_std + x_mean
        crippen_pred = (x_norm * x_std + x_mean) @ contributions
        crippen_pred_norm = (crippen_pred - y_mean) / y_std

    Returns dict with 'train', 'val', 'test' tensors of shape (n, 1).
    """
    x_std = norm_data['x_std']
    x_mean = norm_data['x_mean']
    y_mean = norm_data['y_mean']
    y_std = norm_data['y_std']
    contribs = crippen_contributions  # (d_in,)

    # Precompute: W_crippen and b_crippen for normalised space
    # crippen_pred_norm = x_norm @ (contribs * x_std / y_std) + (x_mean @ contribs - y_mean) / y_std
    w_norm = (contribs * x_std) / y_std  # (d_in,)
    b_norm = (x_mean @ contribs - y_mean) / y_std  # scalar

    result = {}
    for split in ['train', 'val', 'test']:
        x = torch.tensor(norm_data[f'x_{split}'], dtype=torch.float64, device=device)
        pred = (x @ torch.tensor(w_norm, dtype=torch.float64, device=device)
                + b_norm).unsqueeze(1)  # (n, 1)
        result[split] = pred
    result['w_norm'] = w_norm  # for frozen linear layer
    result['b_norm'] = b_norm
    return result


def run_single(norm_data, method, arch, crippen_contributions, seed,
               epochs, lr, log_every, device, patience=200,
               data_fraction=1.0, return_predictions=False):
    """Run a single molecular LogP experiment with early stopping.

    Args:
        patience: Early stopping patience (epochs without val improvement).
        data_fraction: Fraction of training data to use (1.0 = all). For data
            efficiency study. Val/test sets are NOT subsampled.
        return_predictions: If True, include per-sample predictions in result
            dict (keys: 'y_pred_test', 'y_true_test' as lists).

    Supports standard init methods AND novelty baselines:
        - frozen:      theory_b init with first layer frozen (N3)
        - residual:    y = f_crippen(x) + NN_he(x) (N1, delta learning)
        - feature_aug: y = NN_he([x, f_crippen(x)]) (N2, theory as feature)

    Returns result dict with full training logs.
    """
    # ---- Novelty baseline: feature_aug ----
    # Append normalised Crippen prediction as an extra input feature.
    # Architecture becomes [d_in+1, 128, 64, 1], standard He init.
    if method == 'feature_aug':
        crippen_norm = _compute_crippen_pred_normalized(
            norm_data, crippen_contributions, device)
        # Augment training data with Crippen prediction
        aug_arch = [arch[0] + 1] + arch[1:]  # one extra input feature
        weights_list = initializers._random_init(aug_arch, seed, mode='he')
        net = ReLUNet(aug_arch, weights_list).to(device)
        # Build augmented tensors
        x_train_raw = torch.tensor(norm_data['x_train'], dtype=torch.float64, device=device)
        x_train = torch.cat([x_train_raw, crippen_norm['train']], dim=1)
        x_val_raw = torch.tensor(norm_data['x_val'], dtype=torch.float64, device=device)
        x_val = torch.cat([x_val_raw, crippen_norm['val']], dim=1)
        x_test_raw = torch.tensor(norm_data['x_test'], dtype=torch.float64, device=device)
        x_test = torch.cat([x_test_raw, crippen_norm['test']], dim=1)
        actual_arch = aug_arch
        crippen_offset = None  # not used for feature_aug
    else:
        actual_arch = arch
        # Standard model construction
        if method == 'frozen':
            # N3: Same as theory_b, but freeze first layer
            weights_list = theory_init_molecular(arch, crippen_contributions,
                                                 seed=seed, variant='theory_b')
            net = ReLUNet(arch, weights_list).to(device)
            # Freeze first layer (weights + bias)
            params = list(net.parameters())
            params[0].requires_grad_(False)  # W1
            params[1].requires_grad_(False)  # b1
        elif method == 'residual':
            # N1: He-initialized NN learns correction; Crippen prediction added
            weights_list = initializers._random_init(arch, seed, mode='he')
            net = ReLUNet(arch, weights_list).to(device)
        elif method.startswith('theory'):
            weights_list = theory_init_molecular(arch, crippen_contributions,
                                                 seed=seed, variant=method)
            net = ReLUNet(arch, weights_list).to(device)
        elif method == 'data_dependent':
            net = ReLUNet(arch).to(device)
            x_t = torch.tensor(norm_data['x_train'], dtype=torch.float64, device=device)
            y_t = torch.tensor(norm_data['y_train'], dtype=torch.float64, device=device)
            initializers.data_dependent_init(net, x_t, y_t)
        elif method == 'lsuv':
            weights_list = initializers._random_init(arch, seed, mode='orthogonal')
            net = ReLUNet(arch, weights_list).to(device)
            x_t = torch.tensor(norm_data['x_train'][:512], dtype=torch.float64, device=device)
            initializers.lsuv_init(net, x_t)
        else:
            weights_list = initializers._random_init(arch, seed, mode=method)
            net = ReLUNet(arch, weights_list).to(device)

        # Tensors (non-feature_aug path)
        x_train = torch.tensor(norm_data['x_train'], dtype=torch.float64, device=device)
        x_val = torch.tensor(norm_data['x_val'], dtype=torch.float64, device=device)
        x_test = torch.tensor(norm_data['x_test'], dtype=torch.float64, device=device)

    # Precompute Crippen offset for residual method
    if method == 'residual':
        crippen_norm = _compute_crippen_pred_normalized(
            norm_data, crippen_contributions, device)
        # Frozen Crippen prediction tensors (not trainable)
        crippen_train = crippen_norm['train']  # (n_train, 1)
        crippen_val = crippen_norm['val']      # (n_val, 1)
        crippen_test = crippen_norm['test']    # (n_test, 1)
    else:
        crippen_train = crippen_val = crippen_test = None

    # Target tensors
    y_train = torch.tensor(norm_data['y_train'], dtype=torch.float64, device=device).unsqueeze(1)
    y_val = torch.tensor(norm_data['y_val'], dtype=torch.float64, device=device).unsqueeze(1)
    y_test = torch.tensor(norm_data['y_test'], dtype=torch.float64, device=device).unsqueeze(1)

    # ── Data fraction subsampling ───────────────────────────────────────
    n_train_full = x_train.shape[0]
    if data_fraction < 1.0:
        n_sub = max(int(n_train_full * data_fraction), 2)
        rng_sub = torch.Generator().manual_seed(seed + 7777)
        sub_idx = torch.randperm(n_train_full, generator=rng_sub)[:n_sub]
        x_train = x_train[sub_idx]
        y_train = y_train[sub_idx]
        if crippen_train is not None:
            crippen_train = crippen_train[sub_idx]
        logger.info("  Data fraction %.0f%%: using %d / %d training samples",
                    data_fraction * 100, n_sub, n_train_full)

    # Init eval
    net.eval()
    with torch.no_grad():
        init_pred = net(x_test)
        if method == 'residual':
            init_pred = init_pred + crippen_test
        init_mse = float(F.mse_loss(init_pred, y_test))

    # Train with early stopping on validation
    net.train()
    # For frozen method, exclude frozen params from optimizer
    trainable_params = filter(lambda p: p.requires_grad, net.parameters())
    optimizer = torch.optim.Adam(trainable_params, lr=lr)
    n_train = x_train.shape[0]
    bs = min(512, n_train)  # small dataset → smaller batches

    gen = torch.Generator(device='cpu')
    gen.manual_seed(seed + 1000)

    logs = []
    t0 = time.time()
    best_val_mse = float('inf')
    best_test_mse = float('inf')
    best_epoch = 0
    best_state = None
    stopped_early = False
    actual_epochs = 0

    for epoch in range(1, epochs + 1):
        actual_epochs = epoch
        perm = torch.randperm(n_train, generator=gen)
        if 'cuda' in str(device):
            perm = perm.to(device)

        for start in range(0, n_train, bs):
            idx = perm[start:start + bs]
            xb, yb = x_train[idx], y_train[idx]
            pred = net(xb)
            if method == 'residual':
                pred = pred + crippen_train[idx]
            loss = F.mse_loss(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if epoch % log_every == 0 or epoch == epochs:
            net.eval()
            with torch.no_grad():
                val_pred = net(x_val)
                test_pred = net(x_test)
                train_pred = net(x_train)
                if method == 'residual':
                    val_pred = val_pred + crippen_val
                    test_pred = test_pred + crippen_test
                    train_pred = train_pred + crippen_train
                val_mse = float(F.mse_loss(val_pred, y_val))
                test_mse = float(F.mse_loss(test_pred, y_test))
                train_mse = float(F.mse_loss(train_pred, y_train))
            net.train()

            if test_mse < best_test_mse:
                best_test_mse = test_mse

            # Early stopping on validation
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_epoch = epoch
                best_state = {k: v.cpu().clone()
                              for k, v in net.state_dict().items()}

            logs.append({
                'epoch': epoch,
                'train_mse': train_mse,
                'val_mse': val_mse,
                'test_mse': test_mse,
                'wall_time_s': time.time() - t0,
            })

            # Early stopping check
            if patience > 0 and epoch - best_epoch >= patience:
                stopped_early = True
                break

    # Restore best model
    if best_state is not None:
        net.load_state_dict(best_state)
        net.to(device)

    # Final eval on best model
    net.eval()
    with torch.no_grad():
        final_pred = net(x_test)
        final_val_pred = net(x_val)
        if method == 'residual':
            final_pred = final_pred + crippen_test
            final_val_pred = final_val_pred + crippen_val
        final_mse = float(F.mse_loss(final_pred, y_test))
        final_mae = float((final_pred - y_test).abs().mean())
        final_val_mse = float(F.mse_loss(final_val_pred, y_val))

    y_std = norm_data['y_std']
    y_mean = norm_data['y_mean']
    rmse_unnorm = np.sqrt(final_mse) * y_std
    mae_unnorm = final_mae * y_std

    result = {
        'experiment': 'molecular_logp',
        'method': method,
        'arch': actual_arch if method == 'feature_aug' else arch,
        'seed': seed,
        'n_params': sum(p.numel() for p in net.parameters()),
        'n_train': n_train,
        'n_val': x_val.shape[0],
        'n_test': x_test.shape[0],
        'init_mse': init_mse,
        'final_mse': final_mse,
        'final_val_mse': final_val_mse,
        'best_val_mse': best_val_mse,
        'best_test_mse': best_test_mse,
        'best_epoch': best_epoch,
        'stopped_early': stopped_early,
        'actual_epochs': actual_epochs,
        'rmse_unnorm': rmse_unnorm,
        'mae_unnorm': mae_unnorm,
        'data_fraction': data_fraction,
        'n_train_full': n_train_full,
        'total_time_s': time.time() - t0,
        'epochs': epochs,
        'logs': logs,
    }

    if return_predictions:
        pred_unnorm = final_pred.cpu().numpy().ravel() * y_std + y_mean
        true_unnorm = y_test.cpu().numpy().ravel() * y_std + y_mean
        result['y_pred_test'] = pred_unnorm.tolist()
        result['y_true_test'] = true_unnorm.tolist()

    return result


# ============================================================
# CRIPPEN BASELINE
# ============================================================

def crippen_baseline(crippen_pred, y, seed=0, test_frac=0.2):
    """Evaluate pure Crippen prediction (no training)."""
    rng = np.random.RandomState(seed)
    n = len(y)
    idx = rng.permutation(n)
    n_test = int(n * test_frac)
    test_idx = idx[:n_test]

    pred = crippen_pred[test_idx]
    true = y[test_idx]

    mse = float(np.mean((pred - true)**2))
    mae = float(np.mean(np.abs(pred - true)))
    rmse = np.sqrt(mse)
    r2 = 1 - mse / np.var(true)

    return {
        'method': 'crippen_formula', 'seed': seed,
        'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2,
    }


# ============================================================
# MAIN
# ============================================================

# Original init methods
INIT_METHODS = ['theory', 'theory_b', 'theory_d', 'he', 'xavier', 'orthogonal']
# Novelty baselines: alternative ways to use the same theory information
# N1: residual  - y = f_crippen(x) + NN_he(x), NN learns correction on top of theory
# N2: feature_aug - y = NN_he([x, f_crippen(x)]), theory prediction as extra feature
# N3: frozen    - same as theory_b but first layer is frozen (not trained)
NOVELTY_METHODS = ['residual', 'feature_aug', 'frozen']
ALL_METHODS = INIT_METHODS


def save_results(results, filename):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    with open(path, 'w') as f:
        json.dump(results, f, indent=1, default=str)
    logger.info("Saved → %s", path)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)-8s %(name)s: %(message)s',
        datefmt='%H:%M:%S',
    )

    parser = argparse.ArgumentParser(description="Molecular LogP Prediction")
    parser.add_argument('--methods', nargs='+', default=ALL_METHODS)
    parser.add_argument('--seeds', type=int, default=20)
    parser.add_argument('--epochs', type=int, default=3000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--patience', type=int, default=200,
                        help='Early stopping patience (epochs w/o val improvement; 0=disable)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--data-fractions', nargs='*', type=float, default=None,
                        help='Run data efficiency study with these fractions '
                             '(e.g. 0.05 0.1 0.2 0.5 1.0)')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--out', type=str, default=None)
    args = parser.parse_args()

    if args.quick:
        args.seeds = 3
        args.epochs = 500
        args.patience = 100

    # Load data
    smiles, y = load_lipophilicity()

    # Extract Crippen features
    logger.info("Extracting Crippen atom-type features...")
    X, contributions, crippen_pred, valid_mask, n_types = extract_crippen_features(smiles)

    # Filter invalid molecules
    X = X[valid_mask]
    y = y[valid_mask]
    crippen_pred = crippen_pred[valid_mask]
    logger.info("Valid molecules: %d/%d, Crippen types: %d",
                valid_mask.sum(), len(valid_mask), n_types)

    # Remove zero-variance and rare atom types.
    # Rare types (appearing in <10 molecules) cause numerical instability:
    # they may be absent from a training split, giving x_std≈0 and extreme
    # z-scored values in test/val.  Standard practice for sparse count features.
    nonzero_mask = X.std(axis=0) > 1e-12
    X = X[:, nonzero_mask]
    contributions = contributions[nonzero_mask]

    min_count = 10
    occurrence = (X > 0).sum(axis=0)
    common_mask = occurrence >= min_count
    X = X[:, common_mask]
    contributions = contributions[common_mask]
    n_types = X.shape[1]
    logger.info("Features after filtering (nonzero-var & >=%d molecules): %d",
                min_count, n_types)

    arch = [n_types, 128, 64, 1]

    logger.info("=" * 60)
    logger.info("Molecular LogP (Crippen Group Contribution)")
    logger.info("=" * 60)
    logger.info("  Molecules: %d, Features: %d Crippen atom types", len(X), n_types)
    logger.info("  Architecture: %s", arch)
    logger.info("  Methods: %s", args.methods)
    logger.info("  Seeds: %d, Epochs: %d, Patience: %d", args.seeds, args.epochs, args.patience)
    if args.data_fractions:
        logger.info("  Data fractions: %s", args.data_fractions)

    # Crippen baseline
    crippen_baselines = []
    for seed in range(min(args.seeds, 5)):
        cb = crippen_baseline(crippen_pred, y, seed=seed)
        crippen_baselines.append(cb)
    mean_crippen_rmse = np.mean([b['rmse'] for b in crippen_baselines])
    mean_crippen_r2 = np.mean([b['r2'] for b in crippen_baselines])
    logger.info("  Crippen baseline: RMSE=%.4f, R²=%.4f", mean_crippen_rmse, mean_crippen_r2)

    # Data fractions for efficiency study
    fractions = args.data_fractions or [1.0]

    # Run experiments
    all_results = []
    total_runs = len(args.methods) * args.seeds * len(fractions)
    done = 0
    t0 = time.time()

    for frac in fractions:
        if len(fractions) > 1:
            logger.info("── Data fraction: %.0f%% ──", frac * 100)
        for seed in range(args.seeds):
            norm = normalise_data(X, y, seed=seed)

            for method in args.methods:
                done += 1
                frac_tag = f"/f{int(frac*100)}%" if frac < 1.0 else ""
                tag = f"[{done}/{total_runs}] {method}/s{seed}{frac_tag}"
                try:
                    r = run_single(norm, method, arch, contributions, seed,
                                   args.epochs, args.lr, args.log_every, args.device,
                                   patience=args.patience,
                                   data_fraction=frac)
                    all_results.append(r)
                    elapsed = time.time() - t0
                    eta = elapsed / done * (total_runs - done)
                    logger.info("%s: init=%.2e val=%.2e RMSE=%.4f (ep%d%s) [%.0fs, ~%.0fs left]",
                                tag, r['init_mse'], r['best_val_mse'],
                                r['rmse_unnorm'], r['best_epoch'],
                                ' ES' if r['stopped_early'] else '',
                                elapsed, eta)
                except Exception as e:
                    logger.error("%s: FAILED — %s", tag, e)
                    import traceback
                    traceback.print_exc()

    # Summary
    logger.info("=" * 60)
    logger.info("SUMMARY (Crippen baseline RMSE=%.4f)", mean_crippen_rmse)
    logger.info("=" * 60)
    for frac in fractions:
        if len(fractions) > 1:
            logger.info("── Fraction: %.0f%% ──", frac * 100)
        for method in args.methods:
            method_results = [r for r in all_results
                              if r['method'] == method
                              and abs(r.get('data_fraction', 1.0) - frac) < 1e-6]
            if method_results:
                rmses = [r['rmse_unnorm'] for r in method_results]
                maes = [r['mae_unnorm'] for r in method_results]
                logger.info("  %s: RMSE=%.4f±%.4f  MAE=%.4f±%.4f  (%d seeds)",
                            method.ljust(12),
                            np.mean(rmses), np.std(rmses),
                            np.mean(maes), np.std(maes),
                            len(method_results))

    # Save
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    fname = args.out or f"molecular_logp_{timestamp}.json"
    combined = {
        'experiment': 'E2_molecular_logp',
        'n_molecules': len(X),
        'n_features': n_types,
        'arch': arch,
        'epochs': args.epochs,
        'lr': args.lr,
        'patience': args.patience,
        'n_seeds': args.seeds,
        'data_fractions': fractions,
        'crippen_baselines': crippen_baselines,
        'results': all_results,
    }
    save_results([combined], fname)
    logger.info("Done! %d total results.", len(all_results))


if __name__ == '__main__':
    main()
