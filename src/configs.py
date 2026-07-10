"""
Experiment Configurations
=========================
Two architecture tracks per target:
  - "tight": minimal architecture close to theory (for proof verification)
  - "standard": practical MLP (for showing method works in real settings)

Plus overcapacity ablation and LR sensitivity.
"""
import sys
from typing import Optional
import torch

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

METHODS = ['theory', 'xavier', 'he', 'orthogonal', 'lecun', 'lsuv', 'data_dependent']
N_SEEDS = 20          # 20 seeds gives Wilcoxon power >0.8 at α=0.05
BASE_EPOCHS = 3000    # sufficient for Adam convergence on small MLPs
LOG_EVERY = 25
BATCH_SIZE = 512
BASE_LR = 1e-3
N_TRAIN = 10000       # sufficient for 1D/2D; scale with d for higher-dim
N_TEST = 2000

# Architecture tracks: tight (theory-sized) and standard (practical)
def _arch_1d_tight(width=8, depth=3):
    return [1] + [width]*depth + [1]

def _arch_1d_standard(width=64, depth=3):
    return [1] + [width]*depth + [1]

def _arch_2d_tight(width=16, depth=3):
    return [2] + [width]*depth + [1]

def _arch_2d_standard(width=64, depth=3):
    return [2] + [width]*depth + [1]

# ============================================================
# Per-group experiment specs
# ============================================================
EXPERIMENTS = {}

# --- GROUP 0: Exact (sanity checks) ---
for name in ['abs', 'hat', 'clamp_01', 'straddle']:
    EXPERIMENTS[name] = {
        'group': 0,
        'archs': {
            'tight': _arch_1d_tight(4, 2),
            'standard': _arch_1d_standard(32, 2),
        },
        'epochs': 500,  # should converge fast
        'degree': 4,
    }
EXPERIMENTS['max_xy'] = {
    'group': 0,
    'archs': {'tight': _arch_2d_tight(8, 2), 'standard': _arch_2d_standard(32, 2)},
    'epochs': 500, 'degree': 4,
}

# --- GROUP 1: Core proofs ---
for m in [1, 2, 3, 4, 5]:
    EXPERIMENTS[f'x_squared_m{m}'] = {
        'group': 1,
        'target_name': 'x_squared',
        'archs': {
            'tight': [1] + [3]*m + [1],      # theory architecture
            'standard': _arch_1d_standard(64, 3),
        },
        'epochs': BASE_EPOCHS,
        'degree': 2*m,
        'theory_bound': 4.0**(-(m+1)),
    }

EXPERIMENTS['x_squared_sym'] = {
    'group': 1, 'archs': {'tight': _arch_1d_tight(8, 3), 'standard': _arch_1d_standard()},
    'epochs': BASE_EPOCHS, 'degree': 6,
}
EXPERIMENTS['xy_mult'] = {
    'group': 1, 'archs': {'tight': _arch_2d_tight(12, 3), 'standard': _arch_2d_standard()},
    'epochs': BASE_EPOCHS, 'degree': 6,
}
for name in ['x_cubed', 'x_fourth', 'poly_3x2_2x_1', 'poly_x3_minus_x']:
    EXPERIMENTS[name] = {
        'group': 1, 'archs': {'tight': _arch_1d_tight(12, 3), 'standard': _arch_1d_standard()},
        'epochs': BASE_EPOCHS, 'degree': 6,
    }

# --- GROUP 2: Taylor transcendentals ---
g2_specs = {
    'exp':         (5, 'exp on [-1,1]'),
    'exp_wide':    (7, 'exp on [-2,2]'),
    'cos_narrow':  (6, 'cos on [-1,1]'),
    'cos_wide':    (10, 'cos on [-π,π]'),
    'sin_narrow':  (7, 'sin on [-1,1]'),
    'sin_wide':    (11, 'sin on [-π,π]'),
    'cosh':        (6, 'cosh'),
    'sinh':        (7, 'sinh'),
    'ln1p':        (6, 'ln(1+x) [0,0.5]'),
    'ln1p_wide':   (8, 'ln(1+x) [0,1]'),
    'sqrt1p':      (5, 'sqrt(1+x)'),
}
for name, (deg, desc) in g2_specs.items():
    EXPERIMENTS[name] = {
        'group': 2,
        'archs': {'tight': _arch_1d_tight(16, 3), 'standard': _arch_1d_standard()},
        'epochs': BASE_EPOCHS, 'degree': deg,
    }

# --- GROUP 3: Activation approximation ---
g3_specs = {
    'tanh_narrow': 7, 'tanh_wide': 9, 'sigmoid': 9,
    'softplus': 6, 'gelu': 7, 'swish': 9,
}
for name, deg in g3_specs.items():
    EXPERIMENTS[name] = {
        'group': 3,
        'archs': {'tight': _arch_1d_tight(16, 3), 'standard': _arch_1d_standard()},
        'epochs': BASE_EPOCHS, 'degree': deg,
    }

# --- GROUP 4: Orthogonal polynomials ---
for name in ['T3_chebyshev', 'T5_chebyshev', 'T6_chebyshev', 'P4_legendre', 'P5_legendre']:
    n = int(name[1])
    EXPERIMENTS[name] = {
        'group': 4,
        'archs': {'tight': _arch_1d_tight(16, 3), 'standard': _arch_1d_standard()},
        'epochs': BASE_EPOCHS, 'degree': n + 2,
    }

# --- GROUP 5: Chebyshev interpolation ---
g5_specs = {'runge': 15, 'steep_tanh': 15, 'high_freq_sin': 16, 'erf': 11, 'bessel_j0': 14}
for name, deg in g5_specs.items():
    EXPERIMENTS[name] = {
        'group': 5,
        'archs': {'tight': _arch_1d_tight(24, 3), 'standard': _arch_1d_standard()},
        'epochs': BASE_EPOCHS, 'degree': deg,
    }

# --- GROUP 6: Compositions ---
g6_specs = {
    'gaussian': 8, 'sin_x2': 10, 'cos_pi_x': 8,
    'laplace_kernel': 8, 'tanh_x2': 10, 'sin_squared': 10,
}
for name, deg in g6_specs.items():
    EXPERIMENTS[name] = {
        'group': 6,
        'archs': {'tight': _arch_1d_tight(16, 4), 'standard': _arch_1d_standard()},
        'epochs': BASE_EPOCHS, 'degree': deg,
    }

# --- GROUP 7: Multivariate ---
for name in ['sum_sq', 'sin_cos_product', 'gaussian_2d', 'rosenbrock']:
    EXPERIMENTS[name] = {
        'group': 7,
        'archs': {'tight': _arch_2d_tight(24, 3), 'standard': _arch_2d_standard()},
        'epochs': BASE_EPOCHS, 'degree': 8,
    }

# --- GROUP 8: Finance ---
g8_1d = ['normal_cdf', 'normal_pdf', 'bs_call', 'bs_delta', 'bs_vega',
         'call_payoff', 'butterfly', 'bond_price']
for name in g8_1d:
    deg = 4 if name in ['call_payoff', 'butterfly'] else 11
    EXPERIMENTS[name] = {
        'group': 8,
        'archs': {'tight': _arch_1d_tight(16, 3), 'standard': _arch_1d_standard()},
        'epochs': BASE_EPOCHS, 'degree': deg,
    }

# ============================================================
# ABLATIONS
# ============================================================

# Overcapacity: same targets, increasing width
OVERCAPACITY_TARGETS = ['x_squared', 'cos_narrow', 'tanh_narrow', 'exp']
OVERCAPACITY_WIDTHS = [4, 8, 16, 32, 64, 128, 256]

# LR sensitivity
LR_SENSITIVITY_TARGETS = ['x_squared', 'exp', 'tanh_wide', 'T5_chebyshev', 'normal_cdf']
LR_VALUES = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]

# Depth ablation
DEPTH_TARGETS = ['x_squared', 'cos_narrow', 'tanh_narrow']
DEPTH_VALUES = [1, 2, 3, 4, 5, 6]


def get_experiment_list(groups=None, targets=None):
    """Get filtered experiment list."""
    exps = {}
    for name, spec in EXPERIMENTS.items():
        if groups is not None and spec['group'] not in groups:
            continue
        if targets is not None and name not in targets:
            continue
        exps[name] = spec
    return exps


# ============================================================
# YAML config loading / saving (for reproducibility)
# ============================================================

# Overridable global keys — maps YAML key to module-level attribute name.
_GLOBAL_KEYS = [
    'N_SEEDS', 'BASE_EPOCHS', 'LOG_EVERY', 'BATCH_SIZE', 'BASE_LR',
    'N_TRAIN', 'N_TEST', 'DEVICE', 'METHODS',
]


def load_yaml_config(path: str) -> dict:
    """Load a YAML config file and apply overrides to module globals.

    Returns the raw parsed dict (so callers can inspect non-global keys
    like ``groups``, ``targets``, ``ablation``).

    Example YAML::

        # experiment_config.yaml
        N_SEEDS: 5
        BASE_EPOCHS: 1000
        BASE_LR: 3e-4
        METHODS: [theory, he, xavier]
        groups: [0, 1, 2]
        targets: [x_squared, exp]
        ablation: overcapacity
    """
    import yaml
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}

    this = sys.modules[__name__]
    for key in _GLOBAL_KEYS:
        if key in cfg:
            setattr(this, key, cfg[key])
    return cfg


def save_yaml_config(path: str, extra: Optional[dict] = None) -> None:
    """Dump current global config + optional extras to a YAML file."""
    import yaml
    this = sys.modules[__name__]
    out = {k: getattr(this, k) for k in _GLOBAL_KEYS}
    if extra:
        out.update(extra)
    with open(path, 'w') as f:
        yaml.dump(out, f, default_flow_style=False, sort_keys=False)
