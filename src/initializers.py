"""
Theory-Informed Initialization:   Weight Extraction
==========================================================
Returns (arch, weights) pairs where arch=[n_in, h1, ..., n_out]
and weights=[(W1,b1), (W2,b2), ...].
# for now just 1D, possibly to extend to ND (we tested it in 2D so far)
Two modes per target:
  1. "theory_exact": uses the minimal architecture from the proof
  2. "theory_standard": maps theory init onto a user-specified MLP

Pipeline: sawtooth → x² → xy → polynomials → Taylor/Chebyshev (original theory example: deep neural networks approximation theory)
"""
import numpy as np
import math
import logging
from typing import List, Tuple, Callable, Optional, Dict

logger = logging.getLogger(__name__)

WeightList = List[Tuple[np.ndarray, np.ndarray]]

# ============================================================
# HELPERS
# ============================================================

def _rescale_poly(coeffs, a, b):
    """p(x) = Σ a_k x^k on [a,b] → q(t) = p(a+(b-a)t) on [0,1].
    Uses binomial expansion: (a+(b-a)t)^k = Σ C(k,j) a^{k-j} (b-a)^j t^j."""
    n = len(coeffs) - 1
    c0, c1 = a, b - a
    result = np.zeros(n + 1)
    for k in range(n + 1):
        if abs(coeffs[k]) < 1e-30: continue
        for j in range(k + 1):
            result[j] += coeffs[k] * math.comb(k, j) * c0**(k-j) * c1**j
    return result

def _poly_eval(coeffs, t):
    """Horner evaluation of p(t) = Σ coeffs[k] t^k. t: array."""
    result = np.full_like(t, coeffs[-1], dtype=np.float64)
    for k in range(len(coeffs) - 2, -1, -1):
        result = result * t + coeffs[k]
    return result

def _taylor_coeffs(name, n):
    """Standard Taylor coefficients for common functions."""
    c = [0.0] * (n + 1)
    if name == 'exp':
        for k in range(n+1): c[k] = 1.0 / math.factorial(k)
    elif name == 'cos':
        for k in range(0, n+1, 2): c[k] = (-1)**(k//2) / math.factorial(k)
    elif name == 'sin':
        for k in range(1, n+1, 2): c[k] = (-1)**((k-1)//2) / math.factorial(k)
    elif name == 'cosh':
        for k in range(0, n+1, 2): c[k] = 1.0 / math.factorial(k)
    elif name == 'sinh':
        for k in range(1, n+1, 2): c[k] = 1.0 / math.factorial(k)
    elif name == 'ln1p':
        for k in range(1, n+1): c[k] = (-1)**(k+1) / k
    elif name == 'sqrt1p':
        c[0] = 1.0
        for k in range(1, n+1):
            b = 1.0
            for j in range(k): b *= (0.5 - j) / (j + 1)
            c[k] = b
    elif name == 'tanh':
        exact = {1: 1.0, 3: -1/3, 5: 2/15, 7: -17/315, 9: 62/2835, 11: -1382/155925}
        for k, v in exact.items():
            if k <= n: c[k] = v
    elif name == 'sigmoid':
        tc = _taylor_coeffs('tanh', n)
        c[0] = 0.5
        for k in range(1, n+1): c[k] = 0.5 * tc[k] / (2.0**k)
    elif name == 'erf':
        for k in range(0, (n+1)//2 + 1):
            idx = 2*k+1
            if idx <= n:
                c[idx] = ((-1)**k * 2) / (math.sqrt(math.pi) * math.factorial(k) * (2*k+1))
    elif name == 'softplus':
        exact = {0: math.log(2), 1: 0.5, 2: 1/8, 4: -1/192, 6: 1/2880}
        for k, v in exact.items():
            if k <= n: c[k] = v
    elif name == 'normal_cdf':
        ec = _taylor_coeffs('erf', n)
        s = 1.0 / math.sqrt(2)
        c[0] = 0.5
        for k in range(1, n+1): c[k] = 0.5 * ec[k] * s**k
    elif name == 'normal_pdf':
        scale = 1.0 / math.sqrt(2 * math.pi)
        for k in range(0, n//2 + 1):
            if 2*k <= n: c[2*k] = scale * (-1)**k / (2**k * math.factorial(k))
    elif name == 'gelu':
        # GELU(x) = x * Phi(x), Taylor coefficients
        exact = {0: 0.0, 1: 0.5, 2: 1/math.sqrt(2*math.pi),
                 3: 0.0, 4: -1/(6*math.sqrt(2*math.pi))}
        for k, v in exact.items():
            if k <= n: c[k] = v
    elif name == 'swish':
        sc = _taylor_coeffs('sigmoid', n)
        for k in range(n):
            if k + 1 <= n: c[k+1] += sc[k]
    return c

def _chebyshev_mono_coeffs(n):
    """Monomial coefficients of T_n(x) on [-1,1]."""
    if n == 0: return [1.0]
    if n == 1: return [0.0, 1.0]
    prev, curr = [1.0], [0.0, 1.0]
    for _ in range(2, n+1):
        shifted = [0.0] + [2*c for c in curr]
        pp = prev + [0.0]*(len(shifted)-len(prev))
        prev, curr = curr, [s-p for s, p in zip(shifted, pp)]
    return curr

def _legendre_mono_coeffs(n):
    """Monomial coefficients of P_n(x) on [-1,1]."""
    if n == 0: return [1.0]
    if n == 1: return [0.0, 1.0]
    prev, curr = [1.0], [0.0, 1.0]
    for k in range(2, n+1):
        shifted = [0.0] + [(2*k-1)/k * c for c in curr]
        pp = prev + [0.0]*(len(shifted)-len(prev))
        prev, curr = curr, [s-(k-1)/k*p for s, p in zip(shifted, pp)]
    return curr

def chebyshev_interp_coeffs(f: Callable, n: int, a=-1.0, b=1.0):
    """Chebyshev interpolation → monomial coefficients on [a,b].
    Properly halves both c_0 and c_n (Fix #16)."""
    nodes_std = np.cos(np.pi * np.arange(n+1) / n)
    nodes = 0.5*(b-a)*nodes_std + 0.5*(a+b)
    fv = np.array([f(x) for x in nodes])
    cc = np.zeros(n+1)
    for j in range(n+1):
        Tj = np.cos(j * np.pi * np.arange(n+1) / n)
        s = np.dot(fv, Tj)
        s -= 0.5 * (fv[0]*Tj[0] + fv[n]*Tj[n])
        cc[j] = (2.0/n) * s
    cc[0] /= 2   # halve c_0
    cc[n] /= 2   # halve c_n (Fix #16)
    # Convert Chebyshev→monomial on [-1,1], then rescale to [a,b] domain
    mono_std = np.zeros(n+1)
    for j in range(n+1):
        tj = _chebyshev_mono_coeffs(j)
        for k, c in enumerate(tj):
            if k <= n: mono_std[k] += cc[j] * c
    # If domain is not [-1,1], reparametrize: x_std = (2x - (a+b))/(b-a)
    if abs(a + 1) > 1e-12 or abs(b - 1) > 1e-12:
        # mono_std is in terms of x_std ∈ [-1,1].
        # Caller must handle domain mapping x_std = (2x-(a+b))/(b-a).
        # Coefficients returned are always in the [-1,1] coordinate system.
        pass
    return mono_std.tolist()

def chebyshev_interp_coeffs_values(fvals, nodes, n, a=-1.0, b=1.0):
    """Chebyshev interpolation from pre-computed function values.
    fvals: function values at Chebyshev nodes.
    Returns monomial coefficients on [-1,1]."""
    cc = np.zeros(n+1)
    for j in range(n+1):
        Tj = np.cos(j * np.pi * np.arange(n+1) / n)
        s = np.dot(fvals, Tj)
        s -= 0.5 * (fvals[0]*Tj[0] + fvals[n]*Tj[n])
        cc[j] = (2.0/n) * s
    cc[0] /= 2
    cc[n] /= 2
    mono = np.zeros(n+1)
    for j in range(n+1):
        tj = _chebyshev_mono_coeffs(j)
        for k, c in enumerate(tj):
            if k <= n: mono[k] += cc[j] * c
    return mono.tolist()

# ============================================================
# PWL NETWORK BUILDER (main part for now )
# ============================================================

def _build_pwl_network(breakpoints, values):
    """Build a depth-2, width-N ReLU network for PWL interpolation.

    Given breakpoints x_0 < x_1 < ... < x_N and values f(x_i),
    returns [(W1, b1), (W2, b2)] implementing exact interpolation.

    Uses the corrected formula from Theorem pwl (Fix #3):
    f(x) = f(x_0) + s_1*relu(x-x_0) + Σ_{i=2}^N (s_i - s_{i-1})*relu(x - x_{i-1})
    """
    breakpoints = np.asarray(breakpoints, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    N = len(breakpoints) - 1
    assert N >= 1, "Need at least 2 breakpoints"
    assert np.all(np.diff(breakpoints) > 0), (
        f"Breakpoints must be strictly increasing; got diffs: "
        f"{np.diff(breakpoints)[np.diff(breakpoints) <= 0]}"
    )
    slopes = np.diff(values) / np.diff(breakpoints)

    W1 = np.ones((N, 1))
    # Biases: -x_1, -x_2, ..., -x_{N-1}, -x_0 (Fix #3: last is -x_0, not 0)
    b1 = np.zeros(N)
    for i in range(N - 1):
        b1[i] = -breakpoints[i + 1]
    b1[N - 1] = -breakpoints[0]

    # Output weights: slope changes for neurons 0..N-2, then slopes[0] for last neuron
    ds = np.zeros(N)
    for i in range(N - 1):
        ds[i] = slopes[i + 1] - slopes[i]
    ds[N - 1] = slopes[0]

    W2 = ds.reshape(1, -1)
    b2 = np.array([values[0]])

    return [1, N, 1], [(W1, b1), (W2, b2)]


def _build_pwl_from_func(func, domain, n_points):
    """Build PWL network by sampling a function on a uniform grid.
    func: callable f(x) for scalar x
    domain: (a, b) tuple
    n_points: number of breakpoints (grid points)
    """
    a, b = domain
    bps = np.linspace(a, b, n_points)
    vals = np.array([func(x) for x in bps])
    return _build_pwl_network(bps, vals)


# ============================================================
# GROUP 0: Exact ReLU representations: theory and synthetics 
# ============================================================

_G0 = {
    'abs':      lambda: ([1,2,1], [
                    (np.array([[1.],[-1.]]), np.array([0.,0.])),
                    (np.array([[1.,1.]]), np.array([0.]))]),
    'hat':      lambda: ([1,3,1], [
                    (np.array([[1.],[1.],[1.]]), np.array([0.,-0.5,-1.])),
                    (np.array([[2.,-4.,2.]]), np.array([0.]))]),
    'clamp_01': lambda: ([1,2,1], [
                    (np.array([[1.],[1.]]), np.array([0.,-1.])),
                    (np.array([[1.,-1.]]), np.array([0.]))]),
    # Fix #1: width 3 for max(x,y): relu(x-y) + relu(y) - relu(-y)
    'max_xy':   lambda: ([2,3,1], [
                    (np.array([[1.,-1.],[0.,1.],[0.,-1.]]), np.array([0.,0.,0.])),
                    (np.array([[1.,1.,-1.]]), np.array([0.]))]),
    'straddle': lambda: ([1,2,1], [
                    (np.array([[1.],[-1.]]), np.array([-1.,1.])),
                    (np.array([[1.,1.]]), np.array([0.]))]),
    # Finance payoffs are piecewise linear — exact ReLU, no polynomial needed
    'call_payoff': lambda: ([1,1,1], [
                    (np.array([[1.]]), np.array([-1.])),
                    (np.array([[1.]]), np.array([0.]))]),
    'butterfly': lambda: ([1,3,1], [
                    (np.array([[1.],[1.],[1.]]), np.array([-0.8,-1.0,-1.2])),
                    (np.array([[1.,-2.,1.]]), np.array([0.]))]),
}


# ============================================================
# GROUP 1: Core constructive proofs
# ============================================================

def _init_sawtooth_deep(s):
    """Deep sawtooth g_s: depth s+1, width 3.
    g_1 is the hat function with breakpoints at 0, 1/2, 1.
    g_s = g_1 ∘ g_{s-1} (composition).
    Uses CORRECTED bias (0, -1/2, -1) — Fix #4.

    Returns: (arch, weights) for g_s on [0,1].
    g_s has 2^s linear pieces, each of width 2^{-s}.
    """
    if s < 1:
        raise ValueError("Sawtooth depth must be >= 1")

    # Each layer is: hat function applied to previous output
    # hat(t) = 2*relu(t) - 4*relu(t-0.5) + 2*relu(t-1)
    layers = []
    for _ in range(s):
        W = np.array([[1.], [1.], [1.]])   # (3, 1)
        b = np.array([0., -0.5, -1.])      # Fix #4: corrected bias
        layers.append((W, b))

    # After s hat layers, output: linear combination
    # Actually each intermediate layer needs to combine: 2*h1 - 4*h2 + 2*h3
    # Then feed that into the next hat layer.
    # For a deep network, we interleave: hidden→combine→hidden→combine
    # Let me restructure: depth s+1 means s hidden layers of width 3 + output

    # Simpler: build the full network layer by layer
    # Layer k (k=0..s-1): 3 neurons with bias [0, -0.5, -1]
    # Between layers: combine 3→1 then fan out 1→3
    # This means each "stage" is 2 layers: expand + combine

    # Actually the most correct deep architecture is:
    # For s=1: [1, 3, 1] with W1 = [[1],[1],[1]], b1 = [0,-0.5,-1],
    #          W2 = [[2,-4,2]], b2 = [0]
    # For s>1: compose s copies of the hat function

    full_layers = []
    # First hidden layer
    W1 = np.array([[1.], [1.], [1.]])
    b1 = np.array([0., -0.5, -1.])
    full_layers.append((W1, b1))

    for stage in range(1, s):
        # Combine previous 3 → 1 hat output, then re-expand to 3
        # Combined: 2*h1 - 4*h2 + 2*h3 gives hat(input)
        # Then apply hat again: need relu(hat), relu(hat-0.5), relu(hat-1)
        # Combined in one matrix: W = [[2,-4,2],[2,-4,2],[2,-4,2]], b = [0,-0.5,-1]
        W = np.array([[2., -4., 2.],
                      [2., -4., 2.],
                      [2., -4., 2.]])
        b = np.array([0., -0.5, -1.])
        full_layers.append((W, b))

    # Final output: combine to scalar
    Wout = np.array([[2., -4., 2.]])
    bout = np.array([0.])
    full_layers.append((Wout, bout))

    arch = [1] + [3]*s + [1]
    return arch, full_layers


def _init_squaring_exact(m, mode='pwl'):
    """Exact theory architecture for x² on [0,1].
    f_m(x) = x - Σ_{k=1}^m g_k(x)/4^k  (Fix #5: corrected definition)

    m=1: depth 2, width 3, error <= 1/16.
    m>=2: depends on mode:
        mode='pwl'  (default): 1-hidden-layer PWL interpolant at 2^m+1 breakpoints.
                               Same approximation error, but shallow architecture.
        mode='deep': uses _deep_squaring(m) — the actual Prop III.2 deep
                     accumulator-based construction with m hidden layers of width 3.
                     Preserves the constructive depth structure from the theory.
    """
    if mode == 'deep' and m >= 1:
        return _deep_squaring(m)

    if m == 1:
        # f_1(x) = x - g_1(x)/4
        # g_1 hat: relu(x) - 2*relu(x-0.5) + relu(x-1)
        # In one layer: 3 neurons compute relu(x), relu(x-0.5), relu(x-1)
        # Output: 0.5*h1 + 1.0*h2 - 0.5*h3 (Fix #7: corrected weights)
        # Derivation: x - hat(x)/4 = x - (2*relu(x) - 4*relu(x-0.5) + 2*relu(x-1))/4
        # For x ∈ [0,1]: relu(x)=x, relu(x-1)=0 or x-1
        # Direct: 3 neurons with breakpoints 0, 0.5, 1
        # Values at breakpoints: f_1(0)=0, f_1(0.5)=0.5-0.25/4=0.5-0.0625? No.
        # f_1(x) = x - g_1(x)/4. g_1(0.5)=1, so f_1(0.5)=0.5-0.25=0.25=0.5²  ✓
        layers = [(np.array([[1.],[1.],[1.]]), np.array([0.,-0.5,-1.]))]
        layers.append((np.array([[0.5, 1.0, -0.5]]), np.array([0.])))
        return [1, 3, 1], layers

    # m >= 2: build PWL interpolant of x² at 2^m+1 equispaced breakpoints
    n_bp = 2**m + 1
    bps = np.linspace(0, 1, n_bp)
    vals = bps**2
    return _build_pwl_network(bps, vals)


def _init_mult_exact(m, D=1.0):
    """Exact theory architecture for x*y on [-D,D]² via polarization.

    Identity: x*y = ((x+y)/2)² - ((x-y)/2)²

    For inputs in [-D,D]: let u = (x+y)/(2D) ∈ [-1,1], v = (x-y)/(2D) ∈ [-1,1].
    Then x*y = D² * (u² - v²).

    Implementation: build parallel PWL squaring networks for u² and v² directly
    on [-1,1] (avoiding the [0,1] shift complexity). A single hidden layer of
    2N neurons (N for u-breakpoints, N for v-breakpoints) with slope-change
    output weights implements D²*(u² - v²).
    """
    n_bp = 2**m + 1
    bps = np.linspace(-1, 1, n_bp)
    vals = bps**2
    slopes_sq = np.diff(vals) / np.diff(bps)
    N = n_bp - 1

    # Build parallel squaring for u and v
    # Layer 1: map (x,y) → N neurons for u, N neurons for v
    s = 1.0 / (2*D)
    W1_u = np.ones((N, 1)) * s    # multiply by s to get u = s*(x+y)
    W1_v = np.ones((N, 1)) * s    # multiply by s to get v = s*(x-y)

    W1 = np.zeros((2*N, 2))
    b1 = np.zeros(2*N)
    for i in range(N):
        W1[i, 0] = s     # x coefficient for u-neurons
        W1[i, 1] = s     # y coefficient for u-neurons
        b1[i] = -bps[i+1] if i < N-1 else -bps[0]

        W1[N+i, 0] = s   # x coefficient for v-neurons
        W1[N+i, 1] = -s  # -y coefficient for v-neurons
        b1[N+i] = -bps[i+1] if i < N-1 else -bps[0]

    # Output: D²*(u² - v²) using slope-change formulas
    ds_u = np.zeros(N)
    ds_v = np.zeros(N)
    for i in range(N-1):
        ds_u[i] = slopes_sq[i+1] - slopes_sq[i]
        ds_v[i] = slopes_sq[i+1] - slopes_sq[i]
    ds_u[N-1] = slopes_sq[0]
    ds_v[N-1] = slopes_sq[0]

    W2 = np.concatenate([D**2 * ds_u, -D**2 * ds_v]).reshape(1, -1)
    b2_val = D**2 * (vals[0] - vals[0])  # = 0 since both start with same bps
    b2 = np.array([b2_val])

    return [(W1, b1), (W2, b2)]


# ============================================================
# TRACK 2: Deep Compositional Init (Elbrächter et al., Props III.2–III.5)
# ============================================================
# These functions build the ACTUAL deep constructive architectures from
# approximation theory, preserving the exponential-in-depth error decay.
# Reference: track2_deep_compositional_init_constructions.md

def _deep_squaring(m: int) -> Tuple[List[int], WeightList]:
    """Deep squaring network Φ̃_m: approximates x² on [0,1].

    Implements Elbrächter et al. Proposition III.2 — the ACCUMULATOR-based
    construction, NOT a composition of sawteeth.

    Architecture: [1, 3, 3, ..., 3, 1] with m hidden layers of width 3.
    Error: ||Φ̃_m(x) - x²||_∞ ≤ 4^{-(m+1)} = 2^{-2(m+1)}.

    At each hidden layer ℓ, the 3 neurons track:
      n1: ρ(H_ℓ)                  — current refinement (positive part)
      n2: ρ(H_ℓ - 2^{-2ℓ+1})     — shifted refinement for next step
      n3: x - Σ_{k<ℓ} H_k(x)     — running accumulator → x²

    Returns (arch, weights) pair.
    """
    if m < 1:
        raise ValueError(f"Squaring depth m must be >= 1, got {m}")

    layers: WeightList = []

    # Layer 1: A₁ = [[1],[1],[1]], b₁ = [0, -0.5, 0]
    # n1 = ρ(x), n2 = ρ(x - 0.5), n3 = ρ(x) = x for x ∈ [0,1]
    A1 = np.array([[1.], [1.], [1.]], dtype=np.float64)
    b1 = np.array([0., -0.5, 0.], dtype=np.float64)
    layers.append((A1, b1))

    # Layers ℓ = 2, ..., m:
    # A_ℓ = [[0.5, -1, 0], [0.5, -1, 0], [-0.5, 1, 1]]
    # b_ℓ = [0, -2^{-(2ℓ-1)}, 0]
    for ell in range(2, m + 1):
        A = np.array([[ 0.5, -1., 0.],
                      [ 0.5, -1., 0.],
                      [-0.5,  1., 1.]], dtype=np.float64)
        b = np.array([0., -2.0**(-(2*ell - 1)), 0.], dtype=np.float64)
        layers.append((A, b))

    # Output layer m+1: A_{m+1} = [[-0.5, 1, 1]], b_{m+1} = [0]
    Aout = np.array([[-0.5, 1., 1.]], dtype=np.float64)
    bout = np.array([0.], dtype=np.float64)
    layers.append((Aout, bout))

    arch = [1] + [3] * m + [1]
    return arch, layers


def _deep_mult(m: int, D: float = 1.0) -> Tuple[List[int], WeightList]:
    """Deep multiplication network Ψ̃_m: approximates x·y/D² on [-D,D]².

    CORRECTED width-6 construction with separate accumulators for u² and v².
    The paper's width-5 (Prop III.3) fails for x·y < 0 due to ReLU clipping
    of the shared accumulator. See track2_deep_compositional_init_constructions.md §3.5-3.6.

    Architecture: [2, 4, 6, 6, ..., 6, 1] with m hidden layers of width 6
                  (plus the width-4 first hidden layer).
    Depth: L = m + 2 layers total (m hidden layers after the input mapping).
    Error: ||Ψ̃_m(x,y) - xy/D²||_∞ ≤ 2^{-2m-1}.

    Channel layout (layers 3+):
      n1-n3: u-channel squaring (u = |x+y|/(2D))
      n4-n6: v-channel squaring (v = |x-y|/(2D))
    Subtraction u² - v² happens at the linear output layer.

    Returns (arch, weights) pair.
    """
    if m < 1:
        raise ValueError(f"Multiplication depth m must be >= 1, got {m}")

    s = 1.0 / (2.0 * D)
    layers: WeightList = []

    # Layer 1 (input mapping): ℝ² → ℝ⁴
    # Computes ρ((x+y)/2D), ρ(-(x+y)/2D), ρ((x-y)/2D), ρ(-(x-y)/2D)
    A1 = np.array([[ s,  s],
                   [-s, -s],
                   [ s, -s],
                   [-s,  s]], dtype=np.float64)
    b1 = np.zeros(4, dtype=np.float64)
    layers.append((A1, b1))

    # Layer 2 (expand to 6 channels, start refinement): ℝ⁴ → ℝ⁶
    # u = h1 + h2 = |x+y|/(2D),  v = h3 + h4 = |x-y|/(2D)
    # Neurons 1-3: u-channel squaring start [ρ(u), ρ(u-0.5), ρ(u)]
    # Neurons 4-6: v-channel squaring start [ρ(v), ρ(v-0.5), ρ(v)]
    A2 = np.array([[1., 1., 0., 0.],
                   [1., 1., 0., 0.],
                   [1., 1., 0., 0.],
                   [0., 0., 1., 1.],
                   [0., 0., 1., 1.],
                   [0., 0., 1., 1.]], dtype=np.float64)
    b2 = np.array([0., -0.5, 0., 0., -0.5, 0.], dtype=np.float64)
    layers.append((A2, b2))

    # Layers ℓ = 3, ..., m+1 (block-diagonal squaring refinement): ℝ⁶ → ℝ⁶
    for ell in range(3, m + 2):
        bias_val = -2.0**(-(2 * ell - 3))
        A = np.array([[ 0.5, -1., 0., 0.,  0., 0.],
                      [ 0.5, -1., 0., 0.,  0., 0.],
                      [-0.5,  1., 1., 0.,  0., 0.],
                      [ 0.,  0., 0., 0.5, -1., 0.],
                      [ 0.,  0., 0., 0.5, -1., 0.],
                      [ 0.,  0., 0.,-0.5,  1., 1.]], dtype=np.float64)
        b = np.array([0., bias_val, 0., 0., bias_val, 0.], dtype=np.float64)
        layers.append((A, b))

    # Output layer m+2: ℝ⁶ → ℝ¹
    # Computes (-0.5*n1 + n2 + n3) - (-0.5*n4 + n5 + n6) = Φ̃(u) - Φ̃(v) ≈ u² - v²
    Aout = np.array([[-0.5, 1., 1., 0.5, -1., -1.]], dtype=np.float64)
    bout = np.array([0.], dtype=np.float64)
    layers.append((Aout, bout))

    arch = [2, 4] + [6] * m + [1]
    return arch, layers


def _deep_mult_scaled(m: int, D: float = 1.0) -> Tuple[List[int], WeightList]:
    """Deep multiplication network that computes x·y (not x·y/D²).

    Wraps _deep_mult and scales the output by D². For D=1, identical to _deep_mult.
    For D>1, the output layer weights are multiplied by D².

    Returns (arch, weights) pair.
    """
    arch, layers = _deep_mult(m, D)
    # Scale output layer by D²
    Aout, bout = layers[-1]
    layers[-1] = (D**2 * Aout, D**2 * bout)
    return arch, layers


def _deep_polynomial(coeffs, m: int) -> Tuple[List[int], WeightList]:
    """Deep polynomial network: p(x) = Σ coeffs[k] x^k on [0, 1].

    Implements Elbrächter et al. Proposition III.5 — sequential 4-channel
    construction with state (x, s⁺, s⁻, y):
      x   = input passed through (1 neuron, exploiting x ≥ 0 on [0,1])
      s±  = running partial sum encoded as (ρ(s), ρ(-s))  (2 neurons)
      y   = current monomial approximation ≈ x^k             (1 neuron)

    At each of the n−1 stages (for degree-n polynomial):
      1. Accumulate: s ← s + a_k · y
      2. Multiply:   y ← MULT(x, y) ≈ x · y = x^{k+1}

    Width: ≤ 9 (= 1 + 2 + 6 with corrected width-6 MULT)
    Depth: (n−1)(m+2) + 2 weight layers total.
    Error: accumulates through stages; each MULT has error ≤ 2^{−2m−1}.

    Parameters
    ----------
    coeffs : array-like
        Polynomial coefficients [a_0, a_1, ..., a_n] (length n+1).
    m : int
        Depth parameter for each internal multiplication sub-network.
        Higher m → exponentially better accuracy (error ~ 4^{-m}).

    Returns
    -------
    (arch, weights) pair.
    """
    coeffs = np.asarray(coeffs, dtype=np.float64)
    n = len(coeffs) - 1  # degree
    if n < 0:
        raise ValueError("Need at least one coefficient")

    # --- Degree 0: constant ---
    if n == 0:
        W = np.zeros((1, 1), dtype=np.float64)
        b = np.array([coeffs[0]], dtype=np.float64)
        return [1, 1], [(W, b)]

    # --- Degree 1: linear (exact, no multiplication) ---
    if n == 1:
        # p(x) = a_0 + a_1·x.  Use x = ρ(x) − ρ(−x) encoding.
        A1 = np.array([[1.], [-1.]], dtype=np.float64)
        b1 = np.zeros(2, dtype=np.float64)
        A2 = np.array([[coeffs[1], -coeffs[1]]], dtype=np.float64)
        b2 = np.array([coeffs[0]], dtype=np.float64)
        return [1, 2, 1], [(A1, b1), (A2, b2)]

    # --- Degree ≥ 2: full sequential construction ---
    if m < 1:
        raise ValueError(f"MULT depth m must be ≥ 1, got {m}")

    s_mult = 0.5  # 1/(2D) with D = 1 (domain [0,1] ⊂ [−1,1])
    layers: WeightList = []

    # Layer 0 (init): ℝ¹ → ℝ⁴
    # State: (x, ρ(a_0), ρ(−a_0), x)
    W_init = np.array([[1.], [0.], [0.], [1.]], dtype=np.float64)
    b_init = np.array([0., coeffs[0], -coeffs[0], 0.], dtype=np.float64)
    layers.append((W_init, b_init))

    # Stages k = 1, ..., n−1
    for k in range(1, n):
        a_k = coeffs[k]

        # Layer a (transition + MULT L1): ℝ⁴ → ℝ⁷
        #   Row 0: x passthrough
        #   Row 1: s_new⁺ = ρ(s⁺ − s⁻ + a_k·y)
        #   Row 2: s_new⁻ = ρ(−s⁺ + s⁻ − a_k·y)
        #   Rows 3-6: MULT input mapping on (x, y)
        Wa = np.array([
            [1.,      0.,  0.,     0.    ],  # x
            [0.,      1., -1.,     a_k   ],  # s + a_k·y
            [0.,     -1.,  1.,    -a_k   ],  # −(s + a_k·y)
            [ s_mult, 0.,  0.,     s_mult],  # ρ(s·(x+y))
            [-s_mult, 0.,  0.,    -s_mult],  # ρ(−s·(x+y))
            [ s_mult, 0.,  0.,    -s_mult],  # ρ(s·(x−y))
            [-s_mult, 0.,  0.,     s_mult],  # ρ(−s·(x−y))
        ], dtype=np.float64)
        ba = np.zeros(7, dtype=np.float64)
        layers.append((Wa, ba))

        # Layer b (MULT expand + passthrough): ℝ⁷ → ℝ⁹
        Wb = np.zeros((9, 7), dtype=np.float64)
        Wb[0, 0] = 1.                              # x passthrough
        Wb[1, 1] = 1.                              # s⁺ passthrough
        Wb[2, 2] = 1.                              # s⁻ passthrough
        Wb[3, 3] = 1.;  Wb[3, 4] = 1.             # u1 = ρ(u)
        Wb[4, 3] = 1.;  Wb[4, 4] = 1.             # u2 = ρ(u − ½)
        Wb[5, 3] = 1.;  Wb[5, 4] = 1.             # u3 = ρ(u) accum
        Wb[6, 5] = 1.;  Wb[6, 6] = 1.             # v1 = ρ(v)
        Wb[7, 5] = 1.;  Wb[7, 6] = 1.             # v2 = ρ(v − ½)
        Wb[8, 5] = 1.;  Wb[8, 6] = 1.             # v3 = ρ(v) accum
        bb = np.array([0., 0., 0., 0., -0.5, 0., 0., -0.5, 0.],
                      dtype=np.float64)
        layers.append((Wb, bb))

        # Layers c (MULT refinement + passthrough): ℝ⁹ → ℝ⁹
        for ell in range(3, m + 2):
            bias_val = -2.0**(-(2 * ell - 3))
            Wc = np.zeros((9, 9), dtype=np.float64)
            Wc[0, 0] = 1.                          # x passthrough
            Wc[1, 1] = 1.                          # s⁺ passthrough
            Wc[2, 2] = 1.                          # s⁻ passthrough
            # u-channel squaring refinement
            Wc[3, 3] =  0.5;  Wc[3, 4] = -1.
            Wc[4, 3] =  0.5;  Wc[4, 4] = -1.
            Wc[5, 3] = -0.5;  Wc[5, 4] =  1.;  Wc[5, 5] = 1.
            # v-channel squaring refinement
            Wc[6, 6] =  0.5;  Wc[6, 7] = -1.
            Wc[7, 6] =  0.5;  Wc[7, 7] = -1.
            Wc[8, 6] = -0.5;  Wc[8, 7] =  1.;  Wc[8, 8] = 1.
            bc = np.array([0., 0., 0., 0., bias_val, 0.,
                           0., bias_val, 0.], dtype=np.float64)
            layers.append((Wc, bc))

        # Layer d (MULT output + passthrough): ℝ⁹ → ℝ⁴
        Wd = np.zeros((4, 9), dtype=np.float64)
        Wd[0, 0] = 1.                              # x passthrough
        Wd[1, 1] = 1.                              # s⁺ passthrough
        Wd[2, 2] = 1.                              # s⁻ passthrough
        # MULT output: u² − v² = (−½u₁+u₂+u₃) − (−½v₁+v₂+v₃)
        Wd[3, 3] = -0.5;  Wd[3, 4] = 1.;  Wd[3, 5] = 1.
        Wd[3, 6] =  0.5;  Wd[3, 7] = -1.; Wd[3, 8] = -1.
        bd = np.zeros(4, dtype=np.float64)
        layers.append((Wd, bd))

    # Final output layer: ℝ⁴ → ℝ¹
    # output = s⁺ − s⁻ + a_n · y
    W_final = np.array([[0., 1., -1., coeffs[n]]], dtype=np.float64)
    b_final = np.zeros(1, dtype=np.float64)
    layers.append((W_final, b_final))

    # Build architecture
    arch = [1, 4]
    for _ in range(1, n):
        arch.extend([7] + [9] * m + [4])
    arch.append(1)

    return arch, layers


def _embed_deep_into_arch(theory_arch: List[int],
                          theory_weights: WeightList,
                          target_arch: List[int],
                          padding: str = 'dead',
                          seed: int = 0) -> WeightList:
    """Embed a multi-layer deep theory net into a (wider/deeper) target arch.

    Generalises _embed_single_hidden_relu_net_into_arch to arbitrary-depth
    theory networks (Track 2 deep compositional init).

    Strategy:
    1. Theory hidden layers i = 0 .. L_t-2 → target layers i (width-padded).
    2. If target is deeper: identity pass-through layers for the theory's
       last hidden channels, inserted between the theory hidden layers and
       the output layer.
    3. Output layer: theory output weights, zero-padded in input dimension.

    Requirements:
    - d_in, d_out must match between theory and target.
    - target must be at least as deep as theory (≥ same number of layers).
    - Each target hidden width must be ≥ the corresponding theory width.
    - Padding-layer widths must be ≥ theory's last hidden width.

    Parameters
    ----------
    padding : str
        'dead'  — kill unused neurons with bias=-1e9 (exact theory init).
        'alive' — small He-scaled random weights (trainable, Track 1).
    seed : int
        RNG seed for 'alive' padding randomness.
    """
    d_in_t, d_out_t = theory_arch[0], theory_arch[-1]
    d_in, d_out = target_arch[0], target_arch[-1]
    if d_in != d_in_t:
        raise ValueError(f"Input dim mismatch: theory={d_in_t}, target={d_in}")
    if d_out != d_out_t:
        raise ValueError(f"Output dim mismatch: theory={d_out_t}, target={d_out}")

    L_t = len(theory_arch) - 1   # theory weight layers
    L   = len(target_arch) - 1   # target weight layers
    if L < L_t:
        raise ValueError(
            f"Target depth {L} < theory depth {L_t}. Cannot embed.")
    if len(theory_weights) != L_t:
        raise ValueError(
            f"theory_weights has {len(theory_weights)} layers, "
            f"expected {L_t} from theory_arch")

    # Validate widths
    for i in range(L_t):
        if i < L_t - 1:  # hidden layers
            if target_arch[i + 1] < theory_arch[i + 1]:
                raise ValueError(
                    f"Target width {target_arch[i+1]} at position {i+1} < "
                    f"theory width {theory_arch[i+1]}")
    H_last = theory_arch[-2]   # theory's last hidden width
    for i in range(L_t - 1, L - 1):
        if target_arch[i + 1] < H_last:
            raise ValueError(
                f"Padding layer width {target_arch[i+1]} at position {i+1} < "
                f"theory's last hidden width {H_last}")

    rng = np.random.RandomState(seed + 8888)
    result: WeightList = []

    # --- Theory hidden layers (0 .. L_t - 2) ---
    for i in range(L_t - 1):
        Wt, bt = theory_weights[i]
        t_in  = theory_arch[i]
        t_out = theory_arch[i + 1]
        a_in  = target_arch[i]
        a_out = target_arch[i + 1]

        W = np.zeros((a_out, a_in), dtype=np.float64)
        b = np.zeros(a_out, dtype=np.float64)
        W[:t_out, :t_in] = Wt.astype(np.float64)
        b[:t_out] = bt.astype(np.float64)

        if a_out > t_out:
            if padding == 'dead':
                b[t_out:] = -1e9
            elif padding == 'alive':
                he_std = np.sqrt(2.0 / a_in) * 0.01
                W[t_out:, :] = rng.randn(a_out - t_out, a_in) * he_std
            else:
                raise ValueError(f"Unknown padding: {padding!r}")
        result.append((W, b))

    # --- Identity padding layers (if target is deeper) ---
    for i in range(L_t - 1, L - 1):
        a_in  = target_arch[i]
        a_out = target_arch[i + 1]
        W = np.zeros((a_out, a_in), dtype=np.float64)
        b = np.zeros(a_out, dtype=np.float64)
        # Identity pass-through for theory channels
        k = min(H_last, a_in, a_out)
        W[:k, :k] = np.eye(k, dtype=np.float64)

        if padding == 'dead':
            if a_out > k:
                b[k:] = -1e9
        elif padding == 'alive':
            # Perturb identity and fill extra neurons
            W += rng.randn(a_out, a_in) * 0.01
        result.append((W, b))

    # --- Output layer ---
    Wt_out, bt_out = theory_weights[-1]
    a_in  = target_arch[-2]
    a_out = target_arch[-1]

    W = np.zeros((a_out, a_in), dtype=np.float64)
    b = np.zeros(a_out, dtype=np.float64)
    W[:d_out, :H_last] = Wt_out.astype(np.float64)
    b[:d_out] = bt_out.astype(np.float64).ravel()[:d_out]
    if padding == 'alive' and a_in > H_last:
        W[:d_out, H_last:] = rng.randn(d_out, a_in - H_last) * 0.01
    result.append((W, b))

    if len(result) != L:
        raise RuntimeError(
            f"Internal error: produced {len(result)} layers, expected {L}")
    return result


# ============================================================
# THEORY PIPELINE: Taylor-based initialization
# ============================================================

# Functions where Taylor converges on their standard domain
_TAYLOR_OK = {
    'exp', 'exp_wide',
    'cos_narrow', 'sin_narrow',
    'cosh', 'sinh',
    'ln1p',          # only on narrow domain [0, 0.5]
    'sqrt1p',
    'tanh_narrow',   # |x| < π/2 ≈ 1.571, so [-1,1] is fine
}

# Functions that MUST use Chebyshev (Taylor diverges or converges too slowly)
_CHEBYSHEV_REQUIRED = {
    'tanh_wide',     # [-2,2] is beyond convergence radius π/2
    'sigmoid',       # [-4,4] maps to tanh on [-2,2]
    'softplus',      # involves tanh-like terms
    'gelu',          # involves erf/tanh
    'swish',         # involves sigmoid
    'erf',           # slow partial sums at |x|>2
    'normal_cdf',    # via erf, same issue
    'normal_pdf',    # Taylor e^(-x²/2) diverges near boundary of [-4,4]
    'runge',         # Runge function: Taylor is terrible
    'steep_tanh',    # composition of tanh
    'high_freq_sin', # needs high degree
    'bessel_j0',     # convergence issues on wide domain
    'cos_wide',      # [-π,π] needs degree ≥ 10
    'sin_wide',      # [-π,π] needs degree ≥ 10
    'ln1p_wide',     # [0,1] boundary convergence slow
}


# 257 = 2^8 + 1: dyadic grid ensures breakpoints align with sawtooth
# construction. 256 intervals give <1% interpolation error for degree-15
# polynomials on [0,1]. Increasing to 2^k+1 reduces error exponentially.
_DEFAULT_PWL_POINTS = 257

def init_taylor_theory(name: str, domain: tuple, degree: int,
                       n_pwl_points: int = _DEFAULT_PWL_POINTS) -> Tuple[List[int], WeightList]:
    """Theory-informed init via Taylor polynomial → PWL network.

    1. Compute Taylor coefficients
    2. Reparametrize to [0,1] via binomial expansion
    3. Evaluate polynomial on fine grid
    4. Build PWL network

    Returns (arch, weights).
    """
    raw = _taylor_coeffs(name.replace('_narrow', '').replace('_wide', ''), degree)
    a, b = domain
    rescaled = _rescale_poly(raw, a, b)

    # Evaluate on fine grid in [0,1] (the domain of the PWL network)
    t_grid = np.linspace(0, 1, n_pwl_points)
    vals = _poly_eval(np.array(rescaled), t_grid)

    # Map back to original domain for breakpoints
    x_grid = a + (b - a) * t_grid

    return _build_pwl_network(x_grid, vals)


def init_chebyshev_interp_theory(func: Callable, domain: tuple, degree: int,
                                 n_pwl_points: int = _DEFAULT_PWL_POINTS) -> Tuple[List[int], WeightList]:
    """Theory-informed init via Chebyshev interpolation → PWL network.

    1. Compute Chebyshev interpolant of func on [a,b]
    2. Evaluate interpolant on fine grid
    3. Build PWL network

    This handles ALL cases where Taylor diverges.
    Returns (arch, weights).
    """
    a, b = domain
    # Get Chebyshev nodes on [a,b]
    nodes_std = np.cos(np.pi * np.arange(degree + 1) / degree)
    nodes = 0.5*(b-a)*nodes_std + 0.5*(a+b)
    fvals = np.array([func(x) for x in nodes])

    # Chebyshev coefficients (with proper halving of c_0 and c_n)
    cc = np.zeros(degree + 1)
    for j in range(degree + 1):
        Tj = np.cos(j * np.pi * np.arange(degree + 1) / degree)
        s = np.dot(fvals, Tj)
        s -= 0.5 * (fvals[0]*Tj[0] + fvals[degree]*Tj[degree])
        cc[j] = (2.0/degree) * s
    cc[0] /= 2
    cc[degree] /= 2

    # Convert to monomial on [-1,1]
    mono_std = np.zeros(degree + 1)
    for j in range(degree + 1):
        tj = _chebyshev_mono_coeffs(j)
        for k, c in enumerate(tj):
            if k <= degree:
                mono_std[k] += cc[j] * c

    # Reparametrize: x = a + (b-a)*t, x_std = (2x-(a+b))/(b-a) = 2t-1
    # So x_std = 2t-1, meaning we need mono_on_01 = mono_std composed with (2t-1)
    # That is: p(x_std) = p(2t-1) where p uses mono_std coefficients
    rescaled = _rescale_poly(mono_std.tolist(), -1.0, 1.0)  # to [0,1] via x_std ∈ [-1,1]

    # Evaluate on fine grid in original domain
    x_grid = np.linspace(a, b, n_pwl_points)
    t_grid = (x_grid - a) / (b - a)
    vals = _poly_eval(np.array(rescaled), t_grid)

    return _build_pwl_network(x_grid, vals)


# ============================================================
# STANDARD ARCHITECTURE MAPPING
# ============================================================

def _theory_to_standard(poly_coeffs_on_01, arch: List[int]) -> WeightList:
    """Map polynomial initialization onto a standard MLP.

    Strategy: Layer 1 creates PWL basis; subsequent layers refine.
    """
    W0 = arch[1]  # first hidden width
    n_layers = len(arch) - 1
    bps = np.linspace(0, 1, W0 + 1)
    vals = _poly_eval(np.array(poly_coeffs_on_01), bps)
    return _pwl_vals_to_standard(bps, vals, arch)


def _make_middle_layer(ni: int, no: int, padding: str,
                       rng: np.random.RandomState) -> tuple:
    """Generate middle layer (W, b) based on padding mode.

    All modes produce (no, ni) weight matrix + zero bias.

    Modes:
      'dead'       — identity matrix (exact signal pass-through).
      'alive'      — identity + N(0, 0.001) noise.
      'alive_high' — identity + N(0, 0.01) noise.
      'ortho'      — near-identity orthogonal via Cayley transform
                     (Saxe et al. 2014).  Exactly norm-preserving (all
                     singular values = 1), yet close enough to identity
                     to retain most of the theory init quality.

    The Cayley transform Q = (I − S)(I + S)⁻¹ with small skew-symmetric S
    produces an orthogonal matrix near I.  Unlike identity + noise (which
    has singular values ≠ 1 and uneven gradient amplification), this
    guarantees perfect gradient norm preservation through the layer.
    """
    k = min(ni, no)
    b = np.zeros(no, dtype=np.float64)

    if padding == 'ortho':
        # Near-identity orthogonal via Cayley transform.
        # scale=0.005 chosen so init MSE is comparable to alive_high
        # while providing exact orthogonality.
        n = max(ni, no)
        scale = 0.005
        A = rng.randn(n, n) * scale
        S = A - A.T  # skew-symmetric
        Q = np.linalg.solve(np.eye(n) + S, np.eye(n) - S)
        W = Q[:no, :ni].copy().astype(np.float64)
    elif padding == 'alive_high':
        W = np.zeros((no, ni), dtype=np.float64)
        W[:k, :k] = np.eye(k)
        W += rng.randn(no, ni) * 0.01
    elif padding == 'alive':
        W = np.zeros((no, ni), dtype=np.float64)
        W[:k, :k] = np.eye(k)
        W += rng.randn(no, ni) * 0.001
    else:  # 'dead' or unknown
        W = np.zeros((no, ni), dtype=np.float64)
        W[:k, :k] = np.eye(k)

    return (W, b)


def _pwl_vals_to_standard(breakpoints, values, arch: List[int], seed: int = 0,
                         padding: str = 'dead') -> WeightList:
    """Map PWL values at breakpoints onto a standard MLP architecture.

    Layer 1: PWL breakpoint neurons
    Middle layers: near-identity (identity + noise if padding='alive')
    Output: slope-change combination

    padding: 'dead'       — unused neurons silenced (bias=-1e9).
             'alive'      — identity + N(0, 0.001) perturbation in middle layers.
             'alive_high' — identity + N(0, 0.01) perturbation.
             'ortho'      — orthogonal random matrices for middle layers.
    """
    rng = np.random.RandomState(seed + 9999)
    W0 = arch[1]
    n_layers = len(arch) - 1
    breakpoints = np.asarray(breakpoints, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)

    # Subsample if too many breakpoints for the architecture
    if len(breakpoints) > W0 + 1:
        idx = np.round(np.linspace(0, len(breakpoints)-1, W0+1)).astype(int)
        breakpoints = breakpoints[idx]
        values = values[idx]

    N = min(len(breakpoints) - 1, W0)
    slopes = np.diff(values[:N+1]) / np.diff(breakpoints[:N+1])

    layers = []
    # Layer 1: breakpoint neurons
    W1 = np.ones((W0, arch[0]))
    b1 = np.zeros(W0)
    for i in range(N - 1):
        b1[i] = -breakpoints[i + 1]
    b1[N - 1] = -breakpoints[0] if N > 0 else 0
    # Padding for unused neurons
    if padding == 'alive' and N < W0:
        he_std = np.sqrt(2.0 / arch[0]) * 0.001
        W1[N:, :] = rng.randn(W0 - N, arch[0]) * he_std
        b1[N:] = 0.0
    else:
        for i in range(N, W0):
            b1[i] = -breakpoints[-1]  # inactive neurons

    ds = np.zeros(W0)
    if N > 1:
        for i in range(N - 1):
            ds[i] = slopes[i + 1] - slopes[i] if i + 1 < len(slopes) else 0
    if N > 0:
        ds[N - 1] = slopes[0]

    layers.append((W1, b1))

    # Middle layers: strategy depends on padding mode
    for i in range(1, n_layers - 1):
        ni, no = arch[i], arch[i+1]
        layers.append(_make_middle_layer(ni, no, padding, rng))

    # Output layer
    Wout = np.zeros((arch[-1], arch[-2]))
    Wout[0, :min(len(ds), arch[-2])] = ds[:arch[-2]]
    if padding in ('alive', 'alive_high') and N < arch[-2]:
        # Scale alive output weights relative to theory signal
        alive_scale = max(np.max(np.abs(ds[:N])), 1e-8) * 0.01
        Wout[0, N:] = rng.randn(arch[-2] - N) * alive_scale
    layers.append((Wout, np.array([values[0]])))
    return layers


def _map_exact_to_standard(exact_weights: WeightList, exact_arch: List[int],
                           target_arch: List[int]) -> WeightList:
    """Map exact theory weights onto a different standard architecture.
    Pads with identity layers if target is deeper/wider.
    """
    n_exact = len(exact_weights)
    n_target = len(target_arch) - 1

    if exact_arch == target_arch:
        return exact_weights

    # Rebuild by evaluating the exact network on a grid, then build PWL
    # This is the most robust approach
    from model import ReLUNet  # top-level module (py-modules layout)
    net = ReLUNet(exact_arch, exact_weights)
    n_in = target_arch[0]

    if n_in == 1:
        # Sample exact network on a fine grid
        n_pts = target_arch[1] + 1
        # Infer domain from the exact weights' first-layer biases.
        # Breakpoints are at -b_i, so domain ≈ [min(-b), max(-b)] + margin.
        b1 = exact_weights[0][1]
        bp = -b1[b1 > -1e6]  # exclude dead-bias neurons
        if len(bp) > 0:
            a, b = float(bp.min()) - 0.5, float(bp.max()) + 0.5
        else:
            a, b = -2.0, 2.0
        x_grid = np.linspace(a, b, n_pts)
        y_grid = net.forward_numpy(x_grid.reshape(-1, 1)).flatten()
        return _pwl_vals_to_standard(x_grid, y_grid, target_arch)
    else:
        # For multi-input, fall back to sampling
        return None


def _embed_single_hidden_relu_net_into_arch(exact_weights: WeightList,
                                           target_arch: List[int],
                                           padding: str = 'dead',
                                           seed: int = 0) -> WeightList:
    """Embed a 2-layer ReLU network into a deeper/wider ReLU MLP.

    Assumptions:
    - exact_weights represents a network with one hidden ReLU layer and a linear output,
      i.e. weights=[(W1,b1),(W2,b2)].
    - The target architecture is [d_in, h1, h2, ..., 1] with d_in matching.

    Construction:
    - First layer computes the exact hidden pre-activations for the first H neurons,
      remaining neurons handled according to ``padding`` mode.
    - Intermediate layers are near-identity maps, preserving activations because
      activations after ReLU are nonnegative.
    - Final layer computes the exact output linear combination from the first H channels.

    Args:
        padding: How to initialise unused neurons.
            'dead'  — bias = -1e9, making neurons permanently inactive (Track 0).
            'alive' — small He-scaled random weights, keeping neurons trainable
                      for gradient-based optimization (Track 1). Middle layers
                      get identity + N(0, 0.01) perturbation.
        seed: RNG seed for 'alive' padding randomness.
    """
    if len(exact_weights) != 2:
        raise ValueError(f"Expected 2-layer exact net weights, got {len(exact_weights)} layers")
    if len(target_arch) < 3:
        raise ValueError(f"Target arch too small: {target_arch}")

    (W1e, b1e), (W2e, b2e) = exact_weights
    d_in = target_arch[0]
    if W1e.shape[1] != d_in:
        raise ValueError(f"Input dim mismatch: exact W1 in={W1e.shape[1]} vs arch in={d_in}")
    H = W1e.shape[0]

    rng = np.random.RandomState(seed + 7777)  # offset to avoid seed collisions
    L = len(target_arch) - 1
    weights: WeightList = []

    # Layer 1: theory weights for first H neurons, padding for rest
    h1 = target_arch[1]
    if h1 < H:
        raise ValueError(f"Cannot embed: first hidden width {h1} < exact hidden {H}")
    W1 = np.zeros((h1, d_in), dtype=np.float64)
    b1 = np.zeros((h1,), dtype=np.float64)
    W1[:H, :] = W1e.astype(np.float64)
    b1[:H] = b1e.astype(np.float64)
    if h1 > H:
        if padding == 'dead':
            # -1e9 ensures ReLU(Wx - 1e9) ≈ 0 for all practical inputs.
            b1[H:] = -1e9
        elif padding == 'alive':
            # He-scaled init (σ = sqrt(2/fan_in)) scaled down by 0.01 so
            # theory subnetwork dominates initial output.
            he_std = np.sqrt(2.0 / d_in) * 0.01
            W1[H:, :] = rng.randn(h1 - H, d_in) * he_std
            b1[H:] = 0.0  # zero bias: ~half neurons active on average
        elif padding == 'alive_high':
            he_std = np.sqrt(2.0 / d_in) * 0.1
            W1[H:, :] = rng.randn(h1 - H, d_in) * he_std
            b1[H:] = 0.0
        elif padding == 'ortho':
            # Orthogonal random weights for unused neurons
            he_std = np.sqrt(2.0 / d_in) * 0.01
            W1[H:, :] = rng.randn(h1 - H, d_in) * he_std
            b1[H:] = 0.0
        else:
            raise ValueError(f"Unknown padding mode: {padding!r}")
    weights.append((W1, b1))

    # Middle layers
    for li in range(1, L - 1):
        ni, no = target_arch[li], target_arch[li + 1]
        weights.append(_make_middle_layer(ni, no, padding, rng))

    # Output layer
    last_w = target_arch[-2]
    if last_w < H:
        raise ValueError(f"Cannot embed: last hidden width {last_w} < exact hidden {H}")
    Wout = np.zeros((1, last_w), dtype=np.float64)
    Wout[0, :H] = W2e.astype(np.float64).reshape(-1)[:H]
    if padding in ('alive', 'alive_high') and last_w > H:
        # Small random weights for non-theory neurons in output layer
        Wout[0, H:] = rng.randn(last_w - H) * 0.01
    bout = np.asarray(b2e, dtype=np.float64).reshape(1)
    weights.append((Wout, bout))

    if len(weights) != L:
        raise RuntimeError(f"Internal error: produced {len(weights)} layers, expected {L}")
    return weights


# ============================================================
# 2D / MULTI-INPUT HELPERS
# ============================================================

def _init_2d_sampling(func, domain, arch, seed: int = 0):
    """Initialize for 2D target by random projections + least-squares.

    func: f(X) where X is (N, 2)

    Known limitation: when the target function has a large output range
    (e.g. Rosenbrock ∈ [0, 3600]), unconstrained least-squares can produce
    output-layer weights with enormous norms (>200 k) because the random
    ReLU feature matrix is ill-conditioned (κ ≈ 4 × 10⁴).  Those huge
    weights make gradient descent unstable.  A future improvement would
    add ridge regularization (Tikhonov penalty) to constrain the output
    norm, similar to data_dependent_init() which already uses lam=1e-3.
    """
    n_in = arch[0]
    W0 = arch[1]
    n_layers = len(arch) - 1
    layers = []

    rng = np.random.RandomState(seed)
    W1 = rng.randn(W0, n_in) * np.sqrt(2.0 / n_in)

    # Sample points and compute biases to spread activations
    pts = np.zeros((2000, n_in))
    for i in range(n_in):
        lo, hi = domain[i]
        pts[:, i] = rng.uniform(lo, hi, 2000)  # random, not diagonal
    projections = W1 @ pts.T  # (W0, 2000)
    medians = np.median(projections, axis=1)
    b1 = -medians
    layers.append((W1, b1))

    # Middle layers: near-identity
    for i in range(1, n_layers - 1):
        ni, no = arch[i], arch[i+1]
        eye = np.zeros((no, ni))
        mn = min(ni, no)
        eye[:mn, :mn] = np.eye(mn)
        layers.append((eye + rng.randn(no, ni) * 0.001, np.zeros(no)))

    # Output: least-squares through the frozen network
    # 3000 samples for least-squares output fit.
    # Enough for low-dim (d<=10) regression; scale with d if needed.
    _N_LS_SAMPLES = 3000
    rng2 = np.random.RandomState(seed + 1)
    pts_n = np.zeros((_N_LS_SAMPLES, n_in))
    for i in range(n_in):
        lo, hi = domain[i]
        pts_n[:, i] = rng2.uniform(lo, hi, _N_LS_SAMPLES)
    y = func(pts_n)

    # Forward through all layers except output
    h = pts_n.T  # (n_in, 3000)
    for W, b in layers:
        h = np.maximum(W @ h + b[:, None], 0)

    h_with_bias = np.vstack([h, np.ones((1, h.shape[1]))])
    sol, _, _, _ = np.linalg.lstsq(h_with_bias.T, y, rcond=None)

    Wout = sol[:-1].reshape(arch[-1], arch[-2])
    bout = sol[-1:].reshape(arch[-1])
    layers.append((Wout, bout))

    return layers


def _init_2d_additive(components, arch, seed=0, padding='dead'):
    """Theory init for f(x) = Σ sᵢ · gᵢ(pᵢᵀx).

    Builds parallel 1D PWL approximations, each evaluated along its own
    projection direction from the 2D input.

    Args:
        components: list of (func_1d, domain_1d, proj, scale) where
            func_1d: scalar → scalar, domain_1d: (lo,hi),
            proj: (d_in,) array, scale: output multiplier.
        arch: [d_in, W₁, …, 1].
        seed, padding: as in _pwl_vals_to_standard.

    Examples:
        sum_sq: [(x², [-1,1], [1,0], 1), (y², [-1,1], [0,1], 1)]
        sin·cos: [(sin, [-2π,2π], [1,1], 0.5), (sin, [-2π,2π], [1,-1], 0.5)]
    """
    d_in, W0 = arch[0], arch[1]
    n_layers = len(arch) - 1
    n_comp = len(components)
    K = W0 // n_comp  # neurons per component
    rng = np.random.RandomState(seed + 8888)

    # Pre-compute slope changes per component
    comp_info = []
    for func, (a, b), proj, sc in components:
        bps = np.linspace(a, b, K + 1)
        vals = np.array([func(t) for t in bps], dtype=np.float64)
        slopes = np.diff(vals) / np.diff(bps)
        ds = np.zeros(K, dtype=np.float64)
        for i in range(K - 1):
            ds[i] = slopes[i + 1] - slopes[i]
        ds[K - 1] = slopes[0]
        comp_info.append((bps, vals, ds, np.asarray(proj, dtype=np.float64), sc))

    layers = []

    # --- Layer 1: breakpoint neurons with projection weights ---
    W1 = np.zeros((W0, d_in), dtype=np.float64)
    b1 = np.zeros(W0, dtype=np.float64)
    idx = 0
    for bps, vals, ds, proj, sc in comp_info:
        for i in range(K - 1):
            W1[idx + i, :] = proj
            b1[idx + i] = -bps[i + 1]
        W1[idx + K - 1, :] = proj
        b1[idx + K - 1] = -bps[0]
        idx += K

    if padding == 'alive' and idx < W0:
        he_std = np.sqrt(2.0 / d_in) * 0.001
        W1[idx:, :] = rng.randn(W0 - idx, d_in) * he_std
        b1[idx:] = 0.0
    elif idx < W0:
        b1[idx:] = -1e9
    layers.append((W1, b1))

    # --- Middle layers ---
    for li in range(1, n_layers - 1):
        ni, no = arch[li], arch[li + 1]
        layers.append(_make_middle_layer(ni, no, padding, rng))

    # --- Output: sum of component slope-changes ---
    Wout = np.zeros((1, arch[-2]), dtype=np.float64)
    bias_val = 0.0
    idx = 0
    for bps, vals, ds, proj, sc in comp_info:
        Wout[0, idx:idx + K] = sc * ds
        bias_val += sc * vals[0]
        idx += K
    if padding in ('alive', 'alive_high') and idx < arch[-2]:
        alive_scale = max(np.max(np.abs(Wout[0, :idx])), 1e-8) * 0.01
        Wout[0, idx:] = rng.randn(arch[-2] - idx) * alive_scale
    layers.append((Wout, np.array([bias_val])))
    return layers


def _init_2d_product(g_func, h_func, dom_g, dom_h, arch,
                     seed=0, padding='dead'):
    """Theory init for f(x,y) = g(x)·h(y) via polarization identity.

    g·h = ((g+h)/2)² − ((g−h)/2)²

    Layer 1: PWL breakpoints for g(x) and h(y).
    Layer 2: squaring breakpoints for u=(g+h)/2 and v=(g−h)/2.
    Remaining layers: near-identity.
    Output: u² − v².

    Requires arch with ≥ 2 hidden layers.
    """
    if len(arch) < 4:
        raise ValueError(f"Product init needs ≥2 hidden layers, got arch={arch}")

    d_in, W1s, W2s = arch[0], arch[1], arch[2]
    n_layers = len(arch) - 1
    rng = np.random.RandomState(seed + 7777)

    Kg = W1s // 2
    Kh = W1s - Kg

    # --- Build PWL for g(x) and h(y) ---
    bps_g = np.linspace(dom_g[0], dom_g[1], Kg + 1)
    vals_g = np.array([g_func(t) for t in bps_g], dtype=np.float64)
    slopes_g = np.diff(vals_g) / np.diff(bps_g)
    ds_g = np.zeros(Kg, dtype=np.float64)
    for i in range(Kg - 1):
        ds_g[i] = slopes_g[i + 1] - slopes_g[i]
    ds_g[Kg - 1] = slopes_g[0]

    bps_h = np.linspace(dom_h[0], dom_h[1], Kh + 1)
    vals_h = np.array([h_func(t) for t in bps_h], dtype=np.float64)
    slopes_h = np.diff(vals_h) / np.diff(bps_h)
    ds_h = np.zeros(Kh, dtype=np.float64)
    for i in range(Kh - 1):
        ds_h[i] = slopes_h[i + 1] - slopes_h[i]
    ds_h[Kh - 1] = slopes_h[0]

    # Layer 1: breakpoint neurons
    W1 = np.zeros((W1s, d_in), dtype=np.float64)
    b1 = np.zeros(W1s, dtype=np.float64)
    for i in range(Kg - 1):
        W1[i, 0] = 1.0  # g depends on x
        b1[i] = -bps_g[i + 1]
    W1[Kg - 1, 0] = 1.0
    b1[Kg - 1] = -bps_g[0]
    for i in range(Kh - 1):
        W1[Kg + i, 1] = 1.0  # h depends on y
        b1[Kg + i] = -bps_h[i + 1]
    W1[Kg + Kh - 1, 1] = 1.0
    b1[Kg + Kh - 1] = -bps_h[0]
    layers = [(W1, b1)]

    # --- Reconstruct g, h as linear functions of layer-1 activations ---
    # g(x) = w_g · relu(W1·x + b1) + c_g
    w_g = np.zeros(W1s, dtype=np.float64)
    w_g[:Kg] = ds_g
    c_g = vals_g[0]
    w_h = np.zeros(W1s, dtype=np.float64)
    w_h[Kg:Kg + Kh] = ds_h
    c_h = vals_h[0]

    # u = (g+h)/2,  v = (g-h)/2
    w_u = 0.5 * (w_g + w_h)
    c_u = 0.5 * (c_g + c_h)
    w_v = 0.5 * (w_g - w_h)
    c_v = 0.5 * (c_g - c_h)

    # Range of u and v (with margin for PWL error)
    g_lo, g_hi = vals_g.min(), vals_g.max()
    h_lo, h_hi = vals_h.min(), vals_h.max()
    u_lo = 0.5 * (g_lo + h_lo)
    u_hi = 0.5 * (g_hi + h_hi)
    v_lo = 0.5 * (g_lo - h_hi)
    v_hi = 0.5 * (g_hi - h_lo)
    margin = 0.05 * max(u_hi - u_lo, v_hi - v_lo)
    u_lo -= margin;  u_hi += margin
    v_lo -= margin;  v_hi += margin

    # --- Layer 2: squaring breakpoints for u and v ---
    Ku = W2s // 2
    Kv = W2s - Ku

    bps_u = np.linspace(u_lo, u_hi, Ku + 1)
    vals_u = bps_u ** 2
    slopes_u = np.diff(vals_u) / np.diff(bps_u)
    ds_u = np.zeros(Ku, dtype=np.float64)
    for i in range(Ku - 1):
        ds_u[i] = slopes_u[i + 1] - slopes_u[i]
    ds_u[Ku - 1] = slopes_u[0]

    bps_v = np.linspace(v_lo, v_hi, Kv + 1)
    vals_v = bps_v ** 2
    slopes_v = np.diff(vals_v) / np.diff(bps_v)
    ds_v = np.zeros(Kv, dtype=np.float64)
    for i in range(Kv - 1):
        ds_v[i] = slopes_v[i + 1] - slopes_v[i]
    ds_v[Kv - 1] = slopes_v[0]

    W2 = np.zeros((W2s, W1s), dtype=np.float64)
    b2 = np.zeros(W2s, dtype=np.float64)
    for i in range(Ku - 1):
        W2[i, :] = w_u
        b2[i] = c_u - bps_u[i + 1]
    W2[Ku - 1, :] = w_u
    b2[Ku - 1] = c_u - bps_u[0]
    for i in range(Kv - 1):
        W2[Ku + i, :] = w_v
        b2[Ku + i] = c_v - bps_v[i + 1]
    W2[Ku + Kv - 1, :] = w_v
    b2[Ku + Kv - 1] = c_v - bps_v[0]
    layers.append((W2, b2))

    # --- Remaining hidden layers ---
    for li in range(2, n_layers - 1):
        ni, no = arch[li], arch[li + 1]
        layers.append(_make_middle_layer(ni, no, padding, rng))

    # --- Output: u² − v² ---
    last_w = arch[-2]
    Wout = np.zeros((1, last_w), dtype=np.float64)
    Wout[0, :Ku] = ds_u
    Wout[0, Ku:Ku + Kv] = -ds_v
    if padding in ('alive', 'alive_high') and Ku + Kv < last_w:
        alive_scale = max(np.max(np.abs(Wout[0, :Ku + Kv])), 1e-8) * 0.01
        Wout[0, Ku + Kv:] = rng.randn(last_w - Ku - Kv) * alive_scale
    bout = np.array([vals_u[0] - vals_v[0]])  # u_min² − v_min²
    layers.append((Wout, bout))
    return layers


# ============================================================
# POLYNOMIAL COEFFICIENT MAPS
# ============================================================

def _get_poly_init(name: str, domain, degree: int) -> Optional[np.ndarray]:
    """Get rescaled polynomial coefficients on [0,1] for a target."""
    a, b = domain[0] if isinstance(domain[0], (tuple, list)) else domain

    taylor_map = {
        'exp': 'exp', 'exp_wide': 'exp',
        'cos_narrow': 'cos', 'cos_wide': 'cos',
        'sin_narrow': 'sin', 'sin_wide': 'sin',
        'cosh': 'cosh', 'sinh': 'sinh',
        'ln1p': 'ln1p', 'ln1p_wide': 'ln1p',
        'sqrt1p': 'sqrt1p',
        'tanh_narrow': 'tanh', 'tanh_wide': 'tanh',
        'sigmoid': 'sigmoid', 'softplus': 'softplus',
        'gelu': 'gelu', 'swish': 'swish',
        'normal_cdf': 'normal_cdf', 'normal_pdf': 'normal_pdf',
        'erf': 'erf', 'bond_price': 'exp',
    }
    poly_map = {
        'x_squared': [0, 0, 1], 'x_squared_sym': [0, 0, 1],
        'x_cubed': [0, 0, 0, 1], 'x_fourth': [0, 0, 0, 0, 1],
        'poly_3x2_2x_1': [1, -2, 3], 'poly_x3_minus_x': [0, -1, 0, 1],
        'eb_deflection': [0, 0, 1/24, -2/24, 1/24],
    }
    cheb_map = {
        'T3_chebyshev': _chebyshev_mono_coeffs(3),
        'T5_chebyshev': _chebyshev_mono_coeffs(5),
        'T6_chebyshev': _chebyshev_mono_coeffs(6),
        'P4_legendre': _legendre_mono_coeffs(4),
        'P5_legendre': _legendre_mono_coeffs(5),
    }

    if name in poly_map:
        raw = poly_map[name]
    elif name in cheb_map:
        raw = cheb_map[name]
    elif name in taylor_map:
        raw = _taylor_coeffs(taylor_map[name], degree)
        if name == 'bond_price':
            raw_exp = _taylor_coeffs('exp', degree)
            raw = [0.0]*(degree+1)
            for k in range(degree+1):
                raw[k] = raw_exp[k] * (-5.0)**k
    else:
        return None
    return _rescale_poly(raw, a, b)


# ============================================================
# DOMAIN MAP
# ============================================================

_DOMAIN_MAP = {
    'abs': ((-2,2),), 'hat': ((0,1),), 'clamp_01': ((-1,2),),
    'max_xy': ((-2,2),(-2,2)), 'straddle': ((0,2),),
    'x_squared': ((0,1),), 'x_squared_sym': ((-1,1),),
    'xy_mult': ((-1,1),(-1,1)),
    'x_cubed': ((0,1),), 'x_fourth': ((0,1),),
    'poly_3x2_2x_1': ((0,1),), 'poly_x3_minus_x': ((-1,1),),
    'eb_deflection': ((0,1),),
    'exp': ((-1,1),), 'exp_wide': ((-2,2),),
    'cos_narrow': ((-1,1),), 'cos_wide': ((-np.pi,np.pi),),
    'sin_narrow': ((-1,1),), 'sin_wide': ((-np.pi,np.pi),),
    'cosh': ((-1,1),), 'sinh': ((-1,1),),
    'ln1p': ((0,0.5),), 'ln1p_wide': ((0,1),),
    'sqrt1p': ((-0.5,0.5),),
    'tanh_narrow': ((-1,1),), 'tanh_wide': ((-2,2),),
    'sigmoid': ((-4,4),), 'softplus': ((-3,3),),
    'gelu': ((-3,3),), 'swish': ((-3,3),),
    'T3_chebyshev': ((-1,1),), 'T5_chebyshev': ((-1,1),),
    'T6_chebyshev': ((-1,1),), 'P4_legendre': ((-1,1),),
    'P5_legendre': ((-1,1),),
    'normal_cdf': ((-4,4),), 'normal_pdf': ((-4,4),),
    'erf': ((-3,3),), 'bond_price': ((0,0.15),),
    'bs_call': ((0.5,2.0),), 'bs_delta': ((0.5,2.0),),
    'bs_vega': ((0.5,2.0),),
    'call_payoff': ((0,2),), 'butterfly': ((0,2),),
    'runge': ((-1,1),), 'steep_tanh': ((-1,1),),
    'high_freq_sin': ((-1,1),), 'bessel_j0': ((-5,5),),
    'gaussian': ((-2,2),), 'sin_x2': ((0,2),),
    'cos_pi_x': ((-1,1),), 'laplace_kernel': ((-2,2),),
    'tanh_x2': ((-1.5,1.5),), 'sin_squared': ((-np.pi,np.pi),),
    'sum_sq': ((-1,1),(-1,1)), 'sin_cos_product': ((-np.pi,np.pi),(-np.pi,np.pi)),
    'gaussian_2d': ((-2,2),(-2,2)), 'rosenbrock': ((-2,2),(-2,2)),
}


# ============================================================
# MAIN DISPATCHER
# ============================================================

def get_init(target_name: str, arch: List[int], method: str,
             seed: int = 0, degree: int = 7,
             strict_theory: bool = False,
             depth_m: int = 5,
             padding: str = 'dead') -> WeightList:
    """Get initialization weights for any target/method combo.

    method: 'theory', 'theory_deep', 'xavier', 'he', 'orthogonal', 'lecun',
            'zeros', 'lsuv', 'data_dependent'

    'theory_deep' uses Track 2: deep compositional init (Elbrächter/Yarotsky).
    Extra params for theory_deep:
        depth_m  — MULT sub-network depth (higher = more accurate, more layers)
        padding  — 'dead' (exact) or 'alive' (trainable)

    'lsuv' returns orthonormal weights; caller must then apply
    lsuv_init(model, data_batch) after constructing the model.

    'data_dependent' returns He-init weights; caller must then apply
    data_dependent_init(model, x_data, y_data) after constructing the model.
    """
    if method == 'theory':
        return _get_theory_init(target_name, arch, degree, seed=seed,
                                strict_theory=strict_theory, padding=padding)
    elif method == 'theory_deep':
        return _get_deep_theory_init(target_name, arch, degree,
                                     depth_m=depth_m, seed=seed,
                                     padding=padding,
                                     strict_theory=strict_theory)
    elif method == 'xavier':
        return _random_init(arch, seed, mode='xavier')
    elif method == 'he':
        return _random_init(arch, seed, mode='he')
    elif method == 'orthogonal':
        return _random_init(arch, seed, mode='orthogonal')
    elif method == 'lecun':
        return _random_init(arch, seed, mode='lecun')
    elif method == 'zeros':
        n_layers = len(arch) - 1
        return [(np.zeros((arch[i+1], arch[i])), np.zeros(arch[i+1]))
                for i in range(n_layers)]
    elif method == 'lsuv':
        # Phase 1: orthonormal weights. Phase 2 (lsuv_init) runs in trainer.
        return _random_init(arch, seed, mode='orthogonal')
    elif method == 'data_dependent':
        # Phase 1: He-init weights. Phase 2 (data_dependent_init) runs after
        # model construction.
        return _random_init(arch, seed, mode='he')
    else:
        raise ValueError(f"Unknown method: {method}")


def _get_theory_init(name: str, arch: List[int], degree: int,
                     seed: int = 0, strict_theory: bool = False,
                     padding: str = 'dead') -> WeightList:
    """Dispatch theory-informed init for any target onto any architecture.

    Strategy hierarchy (first match wins):
    1. Group 0 exact: if arch matches proof architecture, use exact weights
       (abs, relu, max_xy, finance payoffs)
    2. Group 1 exact: squaring / multiplication constructions
    3. Group 7 structured 2D: additive decomposition (sum_sq,
       sin_cos_product) or product decomposition (gaussian_2d)
    4. Known polynomials: direct polynomial evaluation → PWL
    5. Chebyshev interpolation: for functions where Taylor diverges (G4, G5)
    6. Taylor series: for functions where it converges (G2, G3)
    7. Fallback — sample function directly:
       • 1D: evaluate on grid → build PWL (always safe)
       • 2D+: random projections + unconstrained LS output fit
         (known limitation: can produce large output-layer norms for
         targets with wide output ranges, e.g. Rosenbrock)

    Targets using each fallback path (standard [d_in, 64, 64, 64, 1] arch):
      1D fallback (9 targets): bs_call, bs_delta, bs_vega, cos_pi_x,
          gaussian, laplace_kernel, sin_squared, sin_x2, tanh_x2
      2D fallback (2 targets): rosenbrock, max_xy
    """
    domain = _DOMAIN_MAP.get(name, ((0,1),))
    n_in = arch[0]

    # --- Group 0: exact ---
    if name in _G0:
        exact_arch, exact_weights = _G0[name]()
        if arch == exact_arch:
            return exact_weights
        # If arch differs, evaluate exact network on grid → PWL
        if n_in == 1:
            return _map_1d_exact_to_arch(exact_arch, exact_weights, domain[0], arch)

    # --- Group 1: squaring exact ---
    if name == 'x_squared':
        for m in range(1, 8):
            ac, ly = _init_squaring_exact(m)
            if arch == ac:
                return ly

    # --- Group 1: multiplication exact ---
    if name == 'xy_mult':
        # Map the polarization-based 2-layer construction into the given (possibly deeper) arch.
        # We pick the largest m that fits into the smallest hidden width.
        if len(arch) < 3 or arch[0] != 2 or arch[-1] != 1:
            msg = f"Expected a 2D->1 architecture for xy_mult, got arch={arch}"
            if strict_theory:
                raise ValueError(msg)
            logger.warning("%s Falling back to 2D sampling init.", msg)
        else:
            hidden_widths = arch[1:-1]
            w_min = int(min(hidden_widths)) if hidden_widths else 0
            # Need hidden = 2*(2**m) <= w_min
            m_fit = 0
            for m in range(1, 12):
                if 2 * (2**m) <= w_min:
                    m_fit = m
                else:
                    break
            if m_fit <= 0:
                msg = (
                    f"xy_mult theory mapping requires min hidden width >= 4; got min={w_min} for arch={arch}"
                )
                if strict_theory:
                    raise ValueError(msg)
                logger.warning("%s Falling back to 2D sampling init.", msg)
            else:
                ly = _init_mult_exact(m_fit, D=1.0)
                return _embed_single_hidden_relu_net_into_arch(ly, arch,
                                                              padding=padding, seed=seed)

    # --- Group 7: 2D separable targets ---
    if n_in == 2:
        if name == 'sum_sq':  # x²+y² = additive decomposition
            return _init_2d_additive([
                (lambda t: t**2, (-1, 1), [1, 0], 1.0),
                (lambda t: t**2, (-1, 1), [0, 1], 1.0),
            ], arch, seed=seed, padding=padding)

        if name == 'sin_cos_product':  # sin(x)cos(y) = ½[sin(x+y)+sin(x-y)]
            return _init_2d_additive([
                (np.sin, (-2*np.pi, 2*np.pi), [1, 1], 0.5),
                (np.sin, (-2*np.pi, 2*np.pi), [1, -1], 0.5),
            ], arch, seed=seed, padding=padding)

        if name == 'gaussian_2d':  # exp(-(x²+y²)) = exp(-x²)·exp(-y²)
            return _init_2d_product(
                lambda t: np.exp(-t**2), lambda t: np.exp(-t**2),
                (-2, 2), (-2, 2), arch, seed=seed, padding=padding)

    # --- 1D targets: theory pipeline ---
    if n_in == 1:
        dom = domain[0]

        # Known polynomials: directly build PWL from polynomial evaluation
        poly_coeffs = _get_poly_init(name, domain, degree)
        if poly_coeffs is not None and name not in _CHEBYSHEV_REQUIRED:
            # Evaluate polynomial on fine grid, build PWL, map to arch
            n_pts = max(arch[1] + 1, 129)
            t_grid = np.linspace(0, 1, n_pts)
            vals = _poly_eval(np.array(poly_coeffs), t_grid)
            a, b = dom
            x_grid = a + (b - a) * t_grid
            _, pwl_weights = _build_pwl_network(x_grid, vals)
            # Map to target architecture
            return _pwl_vals_to_standard(x_grid, vals, arch, padding=padding)

        # Chebyshev interpolation for functions that need it
        if name in _CHEBYSHEV_REQUIRED:
            import targets  # top-level module (py-modules layout)
            if name in targets.ALL_TARGETS:
                t = targets.ALL_TARGETS[name]
                # Use Chebyshev interpolation
                cheb_degree = max(degree, 15)  # at least 15 for good approximation
                a, b = dom
                nodes_std = np.cos(np.pi * np.arange(cheb_degree+1) / cheb_degree)
                nodes = 0.5*(b-a)*nodes_std + 0.5*(a+b)
                fvals = np.asarray(t.func(nodes.reshape(-1, 1)), dtype=np.float64).reshape(-1)

                # Build PWL from Chebyshev evaluation on fine grid
                n_pts = max(arch[1] + 1, _DEFAULT_PWL_POINTS)
                x_fine = np.linspace(a, b, n_pts)
                # Evaluate Chebyshev interpolant via barycentric formula
                vals_fine = _barycentric_cheb_eval(nodes, fvals, x_fine)
                return _pwl_vals_to_standard(x_fine, vals_fine, arch, seed=seed,
                                             padding=padding)

        # Taylor for functions where it converges
        if name in _TAYLOR_OK:
            taylor_name = name.replace('_narrow', '').replace('_wide', '')
            raw = _taylor_coeffs(taylor_name, degree)
            a, b = dom
            rescaled = _rescale_poly(raw, a, b)
            n_pts = max(arch[1] + 1, 129)
            t_grid = np.linspace(0, 1, n_pts)
            vals = _poly_eval(np.array(rescaled), t_grid)
            x_grid = a + (b - a) * t_grid
            return _pwl_vals_to_standard(x_grid, vals, arch, seed=seed,
                                         padding=padding)

    # --- Fallback: sample function directly → PWL ---
    import targets  # top-level module (py-modules layout)
    if name in targets.ALL_TARGETS:
        t = targets.ALL_TARGETS[name]
        if n_in == 1:
            return _init_via_function_sampling_1d(t.func, domain[0], arch)
        else:
            return _init_2d_sampling(t.func, domain, arch, seed=seed)

    raise ValueError(f"No theory init for {name}")


def _get_deep_theory_init(name: str, arch: List[int], degree: int,
                          depth_m: int = 5, seed: int = 0,
                          padding: str = 'dead',
                          strict_theory: bool = False) -> WeightList:
    """Track 2: Deep compositional init (Elbrächter/Yarotsky constructions).

    Instead of collapsing to PWL, these build the actual deep proof-derived
    networks and embed them into the target architecture, preserving the
    constructive depth structure and exponential error decay.

    Supported targets:
      - 'x_squared': deep squaring (Prop III.2), width 3
      - 'xy_mult':   deep multiplication (corrected Prop III.3), width 6
      - Any 1D target with Taylor coefficients → deep polynomial (Prop III.5)

    The theory network's depth depends on both ``degree`` and ``depth_m``:
      squaring:      m+1 layers (arch [1, 3,...,3, 1])
      multiplication: m+2 layers (arch [2, 4, 6,...,6, 1])
      polynomial:    (n-1)(m+2)+2 layers for degree n

    If the target arch is too shallow, raises ValueError with required depth.
    """
    domain = _DOMAIN_MAP.get(name, ((0, 1),))
    n_in = arch[0]

    # --- Squaring ---
    if name == 'x_squared':
        if n_in != 1 or arch[-1] != 1:
            raise ValueError(f"x_squared needs [1,...,1] arch, got {arch}")
        target_depth = len(arch) - 1
        min_hidden = min(arch[1:-1])
        if min_hidden < 3:
            raise ValueError(
                f"Deep squaring needs hidden width >= 3, got {min_hidden}")
        # Auto-reduce depth_m to fit target architecture
        m_use = depth_m
        while m_use >= 1:
            theory_arch, theory_wts = _deep_squaring(m_use)
            theory_depth = len(theory_arch) - 1
            if target_depth >= theory_depth:
                break
            m_use -= 1
        else:
            raise ValueError(
                f"Target arch has {target_depth} layers but deep squaring "
                f"needs at least 2 layers (depth_m=1). "
                f"Use a deeper target architecture.")
        if m_use < depth_m:
            logger.info("Auto-reduced depth_m from %d to %d for squaring "
                       "(target has %d layers)", depth_m, m_use, target_depth)
        return _embed_deep_into_arch(theory_arch, theory_wts, arch,
                                     padding=padding, seed=seed)

    # --- Multiplication ---
    if name == 'xy_mult':
        if n_in != 2 or arch[-1] != 1:
            raise ValueError(f"xy_mult needs [2,...,1] arch, got {arch}")
        target_depth = len(arch) - 1
        min_hidden = min(arch[1:-1])
        if min_hidden < 6:
            raise ValueError(
                f"Deep mult needs hidden width >= 6, got {min_hidden}")
        # Auto-reduce depth_m to fit target architecture
        m_use = depth_m
        while m_use >= 1:
            theory_arch, theory_wts = _deep_mult(m_use, D=1.0)
            theory_depth = len(theory_arch) - 1
            if target_depth >= theory_depth:
                break
            m_use -= 1
        else:
            raise ValueError(
                f"Target arch has {target_depth} layers but deep mult "
                f"needs at least 3 layers (depth_m=1). "
                f"Use a deeper target architecture.")
        if m_use < depth_m:
            logger.info("Auto-reduced depth_m from %d to %d for mult "
                       "(target has %d layers)", depth_m, m_use, target_depth)
        return _embed_deep_into_arch(theory_arch, theory_wts, arch,
                                     padding=padding, seed=seed)

    # --- 1D targets via deep polynomial ---
    if n_in == 1 and arch[-1] == 1:
        dom = domain[0]

        # Get polynomial coefficients (Taylor or known)
        poly_coeffs = None
        if name in _TAYLOR_OK:
            taylor_name = name.replace('_narrow', '').replace('_wide', '')
            raw = _taylor_coeffs(taylor_name, degree)
            a, b = dom
            poly_coeffs = list(_rescale_poly(raw, a, b))
        else:
            pc = _get_poly_init(name, domain, degree)
            if pc is not None:
                poly_coeffs = list(pc)

        if poly_coeffs is not None:
            # Strip trailing near-zero coefficients
            while len(poly_coeffs) > 1 and abs(poly_coeffs[-1]) < 1e-15:
                poly_coeffs.pop()

            n_deg = len(poly_coeffs) - 1
            target_depth = len(arch) - 1

            # Auto-select depth_m and degree to fit target architecture.
            # Deep poly of degree n with depth_m needs (n-1)*(m+2)+2 layers.
            best_arch_p, best_wts_p = None, None
            best_m, best_d = depth_m, n_deg

            # Try decreasing depth_m first, then decrease degree
            for m_try in range(depth_m, 0, -1):
                for d_try in range(n_deg, 1, -1):
                    coeffs_try = poly_coeffs[:d_try + 1]
                    ta, tw = _deep_polynomial(coeffs_try, m=m_try)
                    if len(ta) - 1 <= target_depth:
                        max_tw = max(ta[1:-1]) if len(ta) > 2 else 0
                        min_aw = min(arch[1:-1]) if len(arch) > 2 else 0
                        if min_aw >= max_tw:
                            best_arch_p, best_wts_p = ta, tw
                            best_m, best_d = m_try, d_try
                            break
                if best_arch_p is not None:
                    break

            if best_arch_p is None:
                # Last resort: degree 2 with depth_m=1
                if n_deg >= 2:
                    coeffs_try = poly_coeffs[:3]
                    ta, tw = _deep_polynomial(coeffs_try, m=1)
                    if len(ta) - 1 <= target_depth:
                        best_arch_p, best_wts_p = ta, tw
                        best_m, best_d = 1, 2

            if best_arch_p is None:
                raise ValueError(
                    f"Deep polynomial (degree {n_deg}) cannot fit target arch "
                    f"with {target_depth} layers even at degree 2, depth_m=1. "
                    f"Use a deeper target architecture.")

            theory_arch_p, theory_wts_p = best_arch_p, best_wts_p
            if best_m != depth_m or best_d != n_deg:
                logger.info(
                    "Auto-adjusted deep poly: degree %d→%d, depth_m %d→%d "
                    "(%d layers) to fit target arch with %d layers",
                    n_deg, best_d, depth_m, best_m,
                    len(theory_arch_p) - 1, target_depth)

            # Domain rescaling: _deep_polynomial works on [0,1].
            # If physical domain is [a,b] != [0,1], rescale the first layer
            # so the network accepts x ∈ [a,b]: t = (x − a)/(b − a).
            a, b = dom
            if abs(a) > 1e-15 or abs(b - 1.0) > 1e-15:
                theory_wts_p = list(theory_wts_p)
                W0, b0 = theory_wts_p[0]
                scale = 1.0 / (b - a)
                offset = -a * scale
                new_W0 = W0 * scale   # multiply all rows by scale
                new_b0 = b0 + W0[:, 0] * offset  # add W0[:,0]*offset
                theory_wts_p[0] = (new_W0, new_b0)

            # Check width fit
            max_theory_w = max(theory_arch_p[1:-1]) if len(theory_arch_p) > 2 else 0
            min_target_w = min(arch[1:-1]) if len(arch) > 2 else 0
            if min_target_w < max_theory_w:
                raise ValueError(
                    f"Deep polynomial needs hidden width >= {max_theory_w}, "
                    f"target min hidden width = {min_target_w}")

            return _embed_deep_into_arch(theory_arch_p, theory_wts_p, arch,
                                         padding=padding, seed=seed)

    raise ValueError(
        f"No deep theory init for '{name}' with arch {arch}. "
        f"Track 2 supports: x_squared, xy_mult, and 1D Taylor targets.")


def _map_1d_exact_to_arch(exact_arch, exact_weights, domain, target_arch):
    """Evaluate exact 1D network on grid, remap to target architecture."""
    from model import ReLUNet  # top-level module (py-modules layout)
    net = ReLUNet(exact_arch, exact_weights)
    a, b = domain
    n_pts = max(target_arch[1] + 1, 129)
    x_grid = np.linspace(a, b, n_pts)
    y_grid = net.forward_numpy(x_grid.reshape(-1, 1)).flatten()
    return _pwl_vals_to_standard(x_grid, y_grid, target_arch, seed=0)


def _barycentric_cheb_eval(nodes, fvals, x_eval):
    """Evaluate Chebyshev interpolant at x_eval using barycentric formula.
    Stable O(n) evaluation per point."""
    n = len(nodes) - 1
    # Barycentric weights for Chebyshev nodes
    w = np.ones(n + 1)
    w[0] = 0.5
    w[n] = 0.5
    for j in range(n + 1):
        if j % 2 == 1:
            w[j] = -w[j]

    x_eval = np.asarray(x_eval)
    result = np.zeros_like(x_eval)

    for i, x in enumerate(x_eval):
        diffs = x - nodes
        # Check if x coincides with a node
        exact = np.where(np.abs(diffs) < 1e-15)[0]
        if len(exact) > 0:
            result[i] = fvals[exact[0]]
        else:
            terms = w / diffs
            result[i] = np.dot(terms, fvals) / np.sum(terms)

    return result


def _init_via_function_sampling_1d(func, domain, arch):
    """Initialize 1D target by sampling function directly → PWL."""
    a, b = domain
    W0 = arch[1]
    n_pts = W0 + 1
    bps = np.linspace(a, b, n_pts)
    vals = func(bps.reshape(-1, 1)).flatten()
    return _pwl_vals_to_standard(bps, vals, arch, seed=0)


# ============================================================
# LSUV INIT (Mishkin & Matas 2016)
# ============================================================

def lsuv_init(model, data_batch, needed_std=1.0, std_tol=0.1,
              max_attempts=10, seed=0):
    """Layer-Sequential Unit Variance initialization (in-place).

    Mishkin & Matas, "All you need is a good init", ICLR 2016.
    Reference: github.com/ducha-aiki/lsuv

    Pre-condition: model weights should already be orthonormal
    (call get_init(..., method='lsuv') which returns orthonormal weights).

    Algorithm:
        For each layer i (in forward order):
            Repeat until |std(output_i) - needed_std| < std_tol or max_attempts:
                output_i = forward through layers 1..i with data_batch
                                (PRE-activation, i.e. linear output of layer i)
                W_i      = W_i * (needed_std / std(output_i))

    Args:
        model:        nn.Module with .layers (nn.ModuleList of nn.Linear).
                      Must be a ReLUNet (output layer = no activation).
        data_batch:   torch.Tensor of shape (batch, n_in), float64.
                      Subsample of training data (e.g. 256 points).
        needed_std:   target standard deviation per layer (default 1.0).
        std_tol:      convergence tolerance on std (default 0.1, matching paper).
        max_attempts: max iterations per layer (default 10, matching paper).
        seed:         unused, kept for API consistency.

    Returns:
        dict with per-layer diagnostics:
            'iterations': list of iteration counts per layer
            'final_stds': list of final standard deviations per layer
    """
    import torch

    model.eval()
    n_layers = len(model.layers)   # model.L
    diagnostics = {'iterations': [], 'final_stds': []}
    eps = 1e-8

    with torch.no_grad():
        for layer_idx in range(n_layers):
            iters = 0
            current_std = 0.0
            for it in range(max_attempts):
                # Forward pass through layers 0..layer_idx
                # Measure PRE-activation output of target layer (matching reference)
                x = data_batch
                for j in range(layer_idx + 1):
                    x = model.layers[j](x)       # linear output (pre-ReLU)
                    if j < layer_idx:             # ReLU between layers, NOT at target
                        x = torch.nn.functional.relu(x)

                current_std = x.std().item()
                iters = it + 1

                if abs(current_std - needed_std) < std_tol:
                    break

                if current_std < eps:
                    # Dead layer — skip to avoid division by ~zero
                    logger.warning(
                        f"LSUV: layer {layer_idx} has near-zero std "
                        f"({current_std:.2e}); skipping rescaling."
                    )
                    break

                # Rescale weights: W_i *= needed_std / current_std
                scale = needed_std / (current_std + eps)
                model.layers[layer_idx].weight.data.mul_(scale)

            diagnostics['iterations'].append(iters)
            diagnostics['final_stds'].append(current_std)

    model.train()
    return diagnostics


# ============================================================
# DATA-DEPENDENT INIT (kernel machine fit / ELM-style)
# ============================================================

def data_dependent_init(model, x_data, y_data, lam=1e-3, alpha=1.0, seed=0):
    """Data-dependent initialization via random features regression.

    Extreme Learning Machine (Huang et al. 2006) / Random Features (Rahimi
    & Recht 2007) approach:
      1. He-initialize all hidden layers (random feature map)
      2. Forward pass training data through hidden layers to get features Φ
      3. Solve ridge regression for the output layer: W_out = (Φ^TΦ + λI)^{-1} Φ^T Y
      4. The network starts at the best linear fit given the random features

    This gives the network a warm start: before any gradient step, it already
    achieves the optimal fit *given the random features*, typically much better
    than random output weights.

    Args:
        model: ReLUNet with at least one hidden layer
        x_data: (N, d_in) training inputs (tensor)
        y_data: (N, d_out) training targets (tensor)
        lam: ridge regularization strength (default 1e-3)
        alpha: dampening factor for output weights (default 1.0, set <1 to
               avoid sharp local minimum that limits gradient-based fine-tuning)
        seed: random seed for He initialization of hidden layers

    Returns:
        dict with diagnostics:
            'feature_rank': effective rank of the feature matrix
            'dead_fraction': fraction of dead (all-zero) feature columns
            'init_mse': MSE of the initialized network on the input data
    """
    import torch

    # Step 1: Forward pass through all hidden layers to extract features
    model.eval()
    with torch.no_grad():
        h = x_data
        # Forward through all layers except the last one
        for layer in model.layers[:-1]:
            h = torch.relu(layer(h))
        # h is now the random feature matrix Φ, shape (N, w_L)

    Phi = h
    N, d_feat = Phi.shape

    # Diagnostics: check for dead features
    col_norms = Phi.norm(dim=0)
    n_dead = int((col_norms < 1e-12).sum().item())
    dead_frac = n_dead / d_feat if d_feat > 0 else 0.0

    # Step 2: Augment with bias column
    ones = torch.ones(N, 1, dtype=Phi.dtype, device=Phi.device)
    Phi_aug = torch.cat([Phi, ones], dim=1)  # (N, d_feat + 1)

    # Step 3: Solve ridge regression: Θ = (Φ^TΦ + λI)^{-1} Φ^T Y
    d_aug = Phi_aug.shape[1]
    reg = lam * torch.eye(d_aug, dtype=Phi_aug.dtype, device=Phi_aug.device)
    # Use lstsq for numerical stability (handles rank deficiency)
    try:
        Theta = torch.linalg.lstsq(
            Phi_aug.T @ Phi_aug + reg,
            Phi_aug.T @ y_data,
        ).solution
    except Exception:
        # Fallback: direct solve
        Theta = torch.linalg.solve(
            Phi_aug.T @ Phi_aug + reg,
            Phi_aug.T @ y_data,
        )
    # Theta: (d_feat + 1, d_out)

    # Step 4: Set output layer weights
    last_layer = model.layers[-1]
    d_out = last_layer.weight.shape[0]
    with torch.no_grad():
        # W_out: (d_out, d_feat), bias: (d_out,)
        last_layer.weight.copy_(alpha * Theta[:d_feat].T)
        if last_layer.bias is not None:
            last_layer.bias.copy_(alpha * Theta[d_feat:].squeeze())

    # Compute initial MSE
    model.eval()
    with torch.no_grad():
        pred = model(x_data)
        init_mse = float(torch.nn.functional.mse_loss(pred, y_data).item())

    # Effective rank of feature matrix
    with torch.no_grad():
        try:
            sv = torch.linalg.svdvals(Phi)
            tol = sv.max() * d_feat * torch.finfo(Phi.dtype).eps
            eff_rank = int((sv > tol).sum().item())
        except Exception:
            eff_rank = d_feat - n_dead

    model.train()
    return {
        'feature_rank': eff_rank,
        'dead_fraction': dead_frac,
        'init_mse': init_mse,
    }


# ============================================================
# RANDOM INIT (baselines)
# ============================================================

def _random_init(arch, seed, mode='he'):
    """Standard random initialization."""
    rng = np.random.RandomState(seed)
    layers = []
    for i in range(len(arch) - 1):
        fi, fo = arch[i], arch[i+1]
        if mode == 'xavier':
            lim = np.sqrt(6.0 / (fi + fo))
            W = rng.uniform(-lim, lim, (fo, fi))
        elif mode == 'he':
            W = rng.randn(fo, fi) * np.sqrt(2.0 / fi)
        elif mode == 'lecun':
            W = rng.randn(fo, fi) * np.sqrt(1.0 / fi)
        elif mode == 'orthogonal':
            A = rng.randn(max(fo, fi), max(fo, fi))
            Q, _ = np.linalg.qr(A)
            W = Q[:fo, :fi]
        else:
            W = rng.randn(fo, fi) * 0.01
        layers.append((W.astype(np.float64), np.zeros(fo, dtype=np.float64)))
    return layers


# ============================================================
# MODERN INIT BASELINES (ZerO Init, MetaInit, GradInit)
# ============================================================

def _zero_init(arch, seed):
    """ZerO Init (Zhao, Schäfer & Anandkumar, 2021): identity-preserving
    initialization using partial-identity + Hadamard matrices.

    For each layer the weight matrix approximates an identity map:
    when ``fan_out == fan_in`` this is simply ``I``; when dimensions
    differ we use a partial identity.  For dimension-increasing layers
    a normalised Hadamard sub-matrix fills the extra rows to break
    symmetry and prevent rank collapse, following Algorithm 1 of the
    paper.  Biases are zero (the paper uses ``bias=False``; zero bias
    is the nearest equivalent).

    Adaptation note: the original paper targets ResNets with skip
    connections.  For plain MLPs this is the closest faithful analog.

    Reference: Zhao, Schäfer & Anandkumar, "ZerO Initialization:
    Initializing Neural Networks with only Zeros and Ones",
    arXiv 2110.12661 (2021).
    """
    try:
        from scipy.linalg import hadamard as _hadamard
    except ImportError:
        _hadamard = None

    layers = []
    n_layers = len(arch) - 1
    for i in range(n_layers):
        fi, fo = arch[i], arch[i + 1]
        W = np.zeros((fo, fi), dtype=np.float64)
        k = min(fo, fi)

        if fo <= fi:
            # Dimension-preserving or reducing: partial identity
            W[:k, :k] = np.eye(k, dtype=np.float64)
        else:
            # Dimension-increasing: identity + Hadamard mixing
            W[:fi, :fi] = np.eye(fi, dtype=np.float64)
            if _hadamard is not None and fo > fi:
                p = 1
                while p < fo:
                    p *= 2
                H = _hadamard(p).astype(np.float64) / np.sqrt(p)
                extra = fo - fi
                W[fi:fo, :min(fi, p)] = H[fi:fo, :fi]
            # else: remaining rows stay zero (graceful fallback)

        layers.append((W, np.zeros(fo, dtype=np.float64)))
    return layers


def metainit(model, x_data, n_steps=100, lr_meta=0.01, batch_size=256):
    """MetaInit (Dauphin & Schoenholz, 2019): optimise per-layer weight
    scales to calibrate the gradient quotient.

    The gradient quotient GQ = ‖∇L‖² / (L² + ε) measures whether
    gradients are well-scaled relative to the loss.  When GQ ≈ 1 the
    first gradient step makes maximal progress.  We optimise per-layer
    log-scale parameters to bring GQ close to 1.

    This uses first-order gradients only (no Hessian-vector products),
    following the simplified "scale-tuning" variant used in practice.

    Args:
        model: ReLUNet (modified in-place)
        x_data: (N, d_in) training inputs (tensor)
        n_steps: meta-optimisation steps
        lr_meta: learning rate for scale parameters
        batch_size: batch size for GQ estimation

    Returns:
        dict with 'scales' and 'final_gq'

    Reference: Dauphin & Schoenholz, "MetaInit: Initializing learning
    by learning to initialize", NeurIPS 2019.
    """
    import torch

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    n_layers = len(model.layers)

    orig_weights = [l.weight.data.clone() for l in model.layers]
    orig_biases = [l.bias.data.clone() for l in model.layers]

    log_scales = [torch.tensor([0.0], requires_grad=True,
                               device=device, dtype=dtype)
                  for _ in range(n_layers)]
    meta_opt = torch.optim.Adam(log_scales, lr=lr_meta)

    xb = x_data[:batch_size].detach()
    yb = torch.zeros(xb.shape[0], 1, device=device, dtype=dtype)

    final_gq = float('inf')

    for step in range(n_steps):
        scales = [torch.exp(ls) for ls in log_scales]

        W_scaled = [scales[i] * orig_weights[i] for i in range(n_layers)]
        b_scaled = [scales[i] * orig_biases[i] for i in range(n_layers)]

        # Functional forward pass
        h = xb
        for i in range(n_layers):
            h = torch.nn.functional.linear(h, W_scaled[i], b_scaled[i])
            if i < n_layers - 1:
                h = torch.relu(h)

        loss = torch.nn.functional.mse_loss(h, yb)

        all_params = W_scaled + b_scaled
        grads = torch.autograd.grad(loss, all_params, create_graph=True,
                                    allow_unused=True)

        grad_norm_sq = sum(g.pow(2).sum() for g in grads if g is not None)

        # GQ = ‖∇L‖² / L²  — we want log(GQ) ≈ 0
        gq = grad_norm_sq / (loss.pow(2) + 1e-12)
        log_gq = torch.log(gq + 1e-12)
        obj = log_gq.pow(2)  # minimise (log GQ)² → drives GQ toward 1

        meta_opt.zero_grad()
        obj.backward()
        meta_opt.step()
        final_gq = float(gq.item())

    final_scales = []
    with torch.no_grad():
        for i, layer in enumerate(model.layers):
            s = float(torch.exp(log_scales[i]).item())
            final_scales.append(s)
            layer.weight.copy_(orig_weights[i] * s)
            layer.bias.copy_(orig_biases[i] * s)

    return {'scales': final_scales, 'final_gq': final_gq}


def gradinit(model, x_data, y_data, n_steps=100, lr_outer=0.1,
             lr_inner=1e-3, batch_size=256, alpha_range=(0.01, 100.0),
             gamma=1.0):
    """GradInit (Zhu et al., 2021): learn per-layer scaling factors so
    that one gradient step reduces the loss maximally, subject to a
    gradient-norm constraint.

    Algorithm (faithful to the reference implementation):
      1. Per-layer log-scale parameters ``α_l``.
      2. Scale weights → forward on batch-0 → loss, gradients.
      3. Virtual step: ``W' = W_scaled − η·∇L``.
      4. Forward on batch-1 → post-step loss.
      5. If ``‖∇L‖ > γ``: minimise gradient norm (constraint mode).
         Else: minimise ``post_loss / η`` (objective mode).

    Two-batch evaluation prevents over-fitting the scaling to one batch.

    Args:
        model: ReLUNet (modified in-place)
        x_data, y_data: training data (tensors)
        n_steps: outer optimisation steps
        lr_outer: learning rate for α parameters
        lr_inner: simulated training step size η
        batch_size: samples per batch
        alpha_range: clipping range for scale factors
        gamma: gradient-norm threshold for the constraint

    Returns:
        dict with 'alphas', 'init_loss', 'final_loss'

    Reference: Zhu, Ni, Xu, Kong, Huang & Goldstein, "GradInit: Learning
    to Initialize Neural Networks for Stable and Efficient Training",
    NeurIPS 2021.
    """
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    n_layers = len(model.layers)

    orig_weights = [l.weight.data.clone() for l in model.layers]
    orig_biases = [l.bias.data.clone() for l in model.layers]

    log_alphas = [torch.tensor([0.0], requires_grad=True,
                               device=device, dtype=dtype)
                  for _ in range(n_layers)]
    alpha_opt = torch.optim.Adam(log_alphas, lr=lr_outer)

    # Two batches to avoid over-fitting scaling
    n = x_data.shape[0]
    xb0 = x_data[:batch_size].detach()
    yb0 = y_data[:batch_size].detach()
    xb1 = (x_data[batch_size:2 * batch_size].detach()
           if n > batch_size else xb0)
    yb1 = (y_data[batch_size:2 * batch_size].detach()
           if n > batch_size else yb0)

    init_loss = None
    final_loss = None

    def _forward_fn(x, weights, biases):
        h = x
        for i in range(n_layers):
            h = torch.nn.functional.linear(h, weights[i], biases[i])
            if i < n_layers - 1:
                h = torch.relu(h)
        return h

    for step in range(n_steps):
        alphas = [torch.exp(la).clamp(alpha_range[0], alpha_range[1])
                  for la in log_alphas]

        W_scaled = [alphas[i] * orig_weights[i] for i in range(n_layers)]
        b_scaled = [alphas[i] * orig_biases[i] for i in range(n_layers)]

        # Forward on batch-0
        pred0 = _forward_fn(xb0, W_scaled, b_scaled)
        loss0 = F.mse_loss(pred0, yb0)
        if init_loss is None:
            init_loss = float(loss0.item())

        all_params = W_scaled + b_scaled

        # First pass: cheap gradient norm check (no graph needed)
        grads_detached = torch.autograd.grad(
            loss0, all_params, create_graph=False, retain_graph=True)
        gnorm_val = sum(g.pow(2).sum().item()
                        for g in grads_detached if g is not None)

        if gnorm_val > gamma:
            # Constraint mode: minimise ‖∇L‖² w.r.t. α
            # Recompute with graph for α gradients
            grads_cg = torch.autograd.grad(
                loss0, all_params, create_graph=True)
            gnorm = sum(g.pow(2).sum() for g in grads_cg if g is not None)
            alpha_opt.zero_grad()
            gnorm.backward()
            alpha_opt.step()
        else:
            # Objective mode: minimise post-step loss on batch-1
            grads_cg = torch.autograd.grad(
                loss0, all_params, create_graph=True)
            W_step = [W_scaled[i] - lr_inner * grads_cg[i]
                      for i in range(n_layers)]
            b_step = [b_scaled[i] - lr_inner * grads_cg[n_layers + i]
                      for i in range(n_layers)]

            pred1 = _forward_fn(xb1, W_step, b_step)
            post_loss = F.mse_loss(pred1, yb1)
            obj = post_loss / lr_inner  # scale-invariant objective

            alpha_opt.zero_grad()
            obj.backward()
            alpha_opt.step()
            final_loss = float(post_loss.item())

    final_alphas = []
    with torch.no_grad():
        for i, layer in enumerate(model.layers):
            a = float(torch.exp(log_alphas[i]).clamp(
                alpha_range[0], alpha_range[1]).item())
            final_alphas.append(a)
            layer.weight.copy_(orig_weights[i] * a)
            layer.bias.copy_(orig_biases[i] * a)

    return {'alphas': final_alphas, 'init_loss': init_loss,
            'final_loss': final_loss}
