"""
Target Functions for Theory-Informed Initialization Experiments.
Each target defines: callable, domain, group, name, input_dim.
"""
import numpy as np
import math
from typing import Callable, Dict, List, Tuple
from dataclasses import dataclass
from scipy import special
import numpy.typing as npt

@dataclass
class Target:
    name: str
    group: int
    func: Callable          # vectorized: (N, d_in) -> (N,)
    domain: Tuple            # ((lo1, hi1), ...) per input dim
    input_dim: int = 1
    output_dim: int = 1
    analytic: bool = True    # has convergent Taylor/Chebyshev
    description: str = ""

def _1d(f: Callable) -> Callable[[npt.NDArray], npt.NDArray]:
    """Wrap scalar function to accept (N,1) array."""
    def wrapper(x):
        return f(x[:, 0]) if x.ndim == 2 else f(x)
    return wrapper

def _2d(f: Callable) -> Callable[[npt.NDArray], npt.NDArray]:
    """Wrap (x,y) function to accept (N,2) array."""
    def wrapper(xy):
        return f(xy[:, 0], xy[:, 1])
    return wrapper

# ============================================================
# GROUP 0: Exact ReLU
# ============================================================
TARGETS_G0 = [
    Target("abs", 0, _1d(np.abs), ((-2, 2),), description="Exact: |x|"),
    Target("hat", 0, _1d(lambda x: np.where(x < 0.5, 2*x, np.where(x <= 1, 2*(1-x), 0.0))),
           ((0, 1),), description="Hat/tent function"),
    Target("clamp_01", 0, _1d(lambda x: np.clip(x, 0, 1)), ((-1, 2),), description="clamp(x,0,1)"),
    Target("max_xy", 0, _2d(np.maximum), ((-2, 2), (-2, 2)), input_dim=2, description="max(x,y)"),
    Target("straddle", 0, _1d(lambda x: np.abs(x - 1.0)), ((0, 2),), description="|S-K| payoff"),
]

# ============================================================
# GROUP 1: Core proofs
# ============================================================
TARGETS_G1 = [
    Target("x_squared", 1, _1d(lambda x: x**2), ((0, 1),), description="x² on [0,1]"),
    Target("x_squared_sym", 1, _1d(lambda x: x**2), ((-1, 1),), description="x² on [-1,1]"),
    Target("xy_mult", 1, _2d(lambda x, y: x * y), ((-1, 1), (-1, 1)), input_dim=2,
           description="xy multiplication"),
    Target("x_cubed", 1, _1d(lambda x: x**3), ((0, 1),), description="x³ monomial"),
    Target("x_fourth", 1, _1d(lambda x: x**4), ((0, 1),), description="x⁴ monomial"),
    Target("poly_3x2_2x_1", 1, _1d(lambda x: 3*x**2 - 2*x + 1), ((0, 1),),
           description="p(x)=3x²-2x+1"),
    Target("poly_x3_minus_x", 1, _1d(lambda x: x**3 - x), ((-1, 1),),
           description="p(x)=x³-x"),
    Target("eb_deflection", 1,
           _1d(lambda x: (1.0/24.0)*(x**4 - 2*x**3 + x**2)), ((0, 1),),
           description="Euler-Bernoulli beam deflection (1/24)x²(1-x)²"),
]

# ============================================================
# GROUP 2: Taylor series transcendentals
# ============================================================
TARGETS_G2 = [
    Target("exp", 2, _1d(np.exp), ((-1, 1),), description="exp(x)"),
    Target("exp_wide", 2, _1d(np.exp), ((-2, 2),), description="exp(x) on [-2,2]"),
    Target("cos_narrow", 2, _1d(np.cos), ((-1, 1),), description="cos(x) on [-1,1]"),
    Target("cos_wide", 2, _1d(np.cos), ((-np.pi, np.pi),), description="cos(x) on [-π,π]"),
    Target("sin_narrow", 2, _1d(np.sin), ((-1, 1),), description="sin(x) on [-1,1]"),
    Target("sin_wide", 2, _1d(np.sin), ((-np.pi, np.pi),), description="sin(x) on [-π,π]"),
    Target("cosh", 2, _1d(np.cosh), ((-1, 1),), description="cosh(x)"),
    Target("sinh", 2, _1d(np.sinh), ((-1, 1),), description="sinh(x)"),
    Target("ln1p", 2, _1d(np.log1p), ((0, 0.5),), description="ln(1+x) on [0,0.5]"),
    Target("ln1p_wide", 2, _1d(np.log1p), ((0, 1),), description="ln(1+x) on [0,1]"),
    Target("sqrt1p", 2, _1d(lambda x: np.sqrt(1+x)), ((-0.5, 0.5),),
           description="√(1+x) on [-0.5,0.5]"),
]

# ============================================================
# GROUP 3: Activation function approximation
# ============================================================
def _sigmoid(x: npt.NDArray) -> npt.NDArray: return 1.0 / (1.0 + np.exp(-x))
def _softplus(x: npt.NDArray) -> npt.NDArray: return np.log1p(np.exp(x))
def _gelu(x: npt.NDArray) -> npt.NDArray: return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))
def _swish(x: npt.NDArray) -> npt.NDArray: return x * _sigmoid(x)

TARGETS_G3 = [
    Target("tanh_narrow", 3, _1d(np.tanh), ((-1, 1),), description="tanh on [-1,1]"),
    Target("tanh_wide", 3, _1d(np.tanh), ((-2, 2),), description="tanh on [-2,2]"),
    Target("sigmoid", 3, _1d(_sigmoid), ((-4, 4),), description="σ(x) on [-4,4]"),
    Target("softplus", 3, _1d(_softplus), ((-3, 3),), description="softplus on [-3,3]"),
    Target("gelu", 3, _1d(_gelu), ((-3, 3),), description="GELU on [-3,3]"),
    Target("swish", 3, _1d(_swish), ((-3, 3),), description="swish on [-3,3]"),
]

# ============================================================
# GROUP 4: Orthogonal polynomials
# ============================================================
def _cheb(n):
    """Chebyshev T_n via recursion, vectorized."""
    def f(x):
        if n == 0: return np.ones_like(x)
        if n == 1: return x.copy()
        t0, t1 = np.ones_like(x), x.copy()
        for _ in range(2, n + 1):
            t0, t1 = t1, 2 * x * t1 - t0
        return t1
    return f

def _legendre(n):
    def f(x):
        if n == 0: return np.ones_like(x)
        if n == 1: return x.copy()
        p0, p1 = np.ones_like(x), x.copy()
        for k in range(2, n + 1):
            p0, p1 = p1, ((2*k-1)*x*p1 - (k-1)*p0) / k
        return p1
    return f

TARGETS_G4 = [
    Target(f"T{n}_chebyshev", 4, _1d(_cheb(n)), ((-1, 1),),
           description=f"Chebyshev T_{n}") for n in [3, 5, 6]
] + [
    Target(f"P{n}_legendre", 4, _1d(_legendre(n)), ((-1, 1),),
           description=f"Legendre P_{n}") for n in [4, 5]
]

# ============================================================
# GROUP 5: Chebyshev interpolation targets
# ============================================================
TARGETS_G5 = [
    Target("runge", 5, _1d(lambda x: 1/(1+25*x**2)), ((-1, 1),),
           analytic=True, description="Runge 1/(1+25x²)"),
    Target("steep_tanh", 5, _1d(lambda x: np.tanh(5*x)), ((-1, 1),),
           description="tanh(5x) — steep sigmoid"),
    Target("high_freq_sin", 5, _1d(lambda x: np.sin(10*x)), ((-1, 1),),
           description="sin(10x) — high frequency"),
    Target("erf", 5, _1d(special.erf), ((-3, 3),), description="erf(x)"),
    Target("bessel_j0", 5, _1d(special.j0), ((-5, 5),), description="Bessel J₀(x)"),
]

# ============================================================
# GROUP 6: Compositions
# ============================================================
TARGETS_G6 = [
    Target("gaussian", 6, _1d(lambda x: np.exp(-x**2)), ((-2, 2),),
           description="e^{-x²} Gaussian"),
    Target("sin_x2", 6, _1d(lambda x: np.sin(x**2)), ((0, 2),), description="sin(x²)"),
    Target("cos_pi_x", 6, _1d(lambda x: np.cos(np.pi*x)), ((-1, 1),), description="cos(πx)"),
    Target("laplace_kernel", 6, _1d(lambda x: np.exp(-np.abs(x))), ((-2, 2),),
           description="e^{-|x|} Laplace"),
    Target("tanh_x2", 6, _1d(lambda x: np.tanh(x**2)), ((-1.5, 1.5),),
           description="tanh(x²)"),
    Target("sin_squared", 6, _1d(lambda x: np.sin(x)**2), ((-np.pi, np.pi),),
           description="sin²(x)"),
]

# ============================================================
# GROUP 7: Multivariate
# ============================================================
TARGETS_G7 = [
    Target("sum_sq", 7, _2d(lambda x, y: x**2 + y**2), ((-1, 1), (-1, 1)),
           input_dim=2, description="x²+y²"),
    Target("sin_cos_product", 7, _2d(lambda x, y: np.sin(x)*np.cos(y)),
           ((-np.pi, np.pi), (-np.pi, np.pi)), input_dim=2,
           description="sin(x)cos(y)"),
    Target("gaussian_2d", 7, _2d(lambda x, y: np.exp(-(x**2+y**2))),
           ((-2, 2), (-2, 2)), input_dim=2, description="2D Gaussian"),
    Target("rosenbrock", 7, _2d(lambda x, y: (1-x)**2 + 100*(y-x**2)**2),
           ((-2, 2), (-2, 2)), input_dim=2, description="Rosenbrock"),
]

# ============================================================
# GROUP 8: Quantitative Finance
# ============================================================
def _normal_cdf(x): return special.ndtr(x)
def _normal_pdf(x): return np.exp(-x**2/2) / np.sqrt(2*np.pi)

def _bs_call(S, K=1.0, sigma=0.2, r=0.05, T=1.0):
    """Black-Scholes call as function of S only."""
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return S * _normal_cdf(d1) - K * np.exp(-r*T) * _normal_cdf(d2)

def _bs_delta(S, K=1.0, sigma=0.2, r=0.05, T=1.0):
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    return _normal_cdf(d1)

def _bs_vega(S, K=1.0, sigma=0.2, r=0.05, T=1.0):
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    return S * _normal_pdf(d1) * np.sqrt(T)

TARGETS_G8 = [
    Target("normal_cdf", 8, _1d(_normal_cdf), ((-4, 4),), description="Φ(x) normal CDF"),
    Target("normal_pdf", 8, _1d(_normal_pdf), ((-4, 4),), description="φ(x) normal PDF"),
    Target("bs_call", 8, _1d(lambda S: _bs_call(S)), ((0.5, 2.0),),
           description="BS call C(S), K=1,σ=0.2"),
    Target("bs_delta", 8, _1d(lambda S: _bs_delta(S)), ((0.5, 2.0),),
           description="BS Δ(S)"),
    Target("bs_vega", 8, _1d(lambda S: _bs_vega(S)), ((0.5, 2.0),),
           description="BS Vega(S)"),
    Target("call_payoff", 8, _1d(lambda S: np.maximum(S - 1.0, 0)), ((0, 2),),
           description="Call payoff (S-K)⁺"),
    Target("butterfly", 8,
           _1d(lambda S: np.maximum(S-0.8,0) - 2*np.maximum(S-1.0,0) + np.maximum(S-1.2,0)),
           ((0, 2),), description="Butterfly spread"),
    Target("bond_price", 8, _1d(lambda r: np.exp(-r * 5.0)), ((0, 0.15),),
           description="Zero-coupon bond P(r), T=5"),
]

# ============================================================
# ALL TARGETS
# ============================================================
ALL_TARGETS: Dict[str, Target] = {t.name: t for group in
               [TARGETS_G0, TARGETS_G1, TARGETS_G2, TARGETS_G3,
                TARGETS_G4, TARGETS_G5, TARGETS_G6, TARGETS_G7, TARGETS_G8]
               for t in group}

GROUPS: Dict[int, List[str]] = {
    0: [t.name for t in TARGETS_G0],
    1: [t.name for t in TARGETS_G1],
    2: [t.name for t in TARGETS_G2],
    3: [t.name for t in TARGETS_G3],
    4: [t.name for t in TARGETS_G4],
    5: [t.name for t in TARGETS_G5],
    6: [t.name for t in TARGETS_G6],
    7: [t.name for t in TARGETS_G7],
    8: [t.name for t in TARGETS_G8],
}


def make_data(target: Target, n_train: int = 10000, n_test: int = 2000,
              seed: int = 0) -> dict:
    """Generate train/test data for a target function.

    Train set: uniform random in the domain.
        Test set:
            - 1D: uniform linspace (exactly n_test points).
            - Multi-D: deterministic subsample of a uniform grid (exactly n_test points).
                This avoids the degenerate diagonal-line artefact that occurs when linspace
                is applied independently per dimension.
    """
    rng = np.random.RandomState(seed)
    d = target.input_dim

    # Train: uniform random
    x_train = np.zeros((n_train, d))
    for i in range(d):
        lo, hi = target.domain[i]
        x_train[:, i] = rng.uniform(lo, hi, n_train)
    y_train = target.func(x_train)

    # Test: grid for multi-D, linspace for 1D
    if d == 1:
        lo, hi = target.domain[0]
        x_test = np.linspace(lo, hi, n_test).reshape(-1, 1)
    else:
        # Choose grid resolution so that grid has at least n_test points.
        n_per_dim = max(2, int(np.ceil(n_test ** (1.0 / d))))
        grids = [np.linspace(lo, hi, n_per_dim)
                 for lo, hi in target.domain]
        mesh = np.meshgrid(*grids, indexing='ij')
        x_full = np.column_stack([g.ravel() for g in mesh])
        if x_full.shape[0] > n_test:
            # Deterministic subsampling to return exactly n_test points.
            idx = rng.choice(x_full.shape[0], size=n_test, replace=False)
            x_test = x_full[idx]
        else:
            x_test = x_full
    y_test = target.func(x_test)

    return {'x_train': x_train, 'y_train': y_train,
            'x_test': x_test, 'y_test': y_test}
