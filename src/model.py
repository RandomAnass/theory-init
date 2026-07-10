"""ReLU MLP in PyTorch with theory-informed weight loading.

Uses float64 throughout: theory-derived weights from ``initializers.py`` are
constructed in exact arithmetic and we want forward passes to reflect that
precision rather than rounding to float32.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional

WeightList = List[Tuple[np.ndarray, np.ndarray]]


class ReLUNet(nn.Module):
    """Feed-forward ReLU network. Output layer is linear (no activation).

    Convention: (batch, features) layout (PyTorch standard).
    Uses float64 for compatibility with theory-derived weight precision.
    """

    def __init__(self, arch: List[int], weights: Optional[WeightList] = None):
        """
        arch: [n_in, h1, h2, ..., n_out].
        weights: optional list of (W, b) numpy arrays from initializers.py.
                 W is (out_features, in_features), b is (out_features,).
        """
        super().__init__()
        self.arch = arch
        self.L = len(arch) - 1  # number of affine layers

        self.layers = nn.ModuleList()
        for i in range(self.L):
            layer = nn.Linear(arch[i], arch[i + 1], dtype=torch.float64)
            self.layers.append(layer)

        if weights is not None:
            self._load_numpy_weights(weights)
        else:
            # Default He initialization
            self._he_init()

        # Cache for diagnostics (populated during forward)
        self._z_cache: List[torch.Tensor] = []

    def _load_numpy_weights(self, weights: WeightList):
        """Load theory-derived NumPy weight tuples into PyTorch layers.
        NumPy W is (out, in), matching nn.Linear's weight shape exactly."""
        assert len(weights) == self.L, \
            f"Expected {self.L} layers, got {len(weights)}"
        for i, (W, b) in enumerate(weights):
            W_t = torch.from_numpy(W.astype(np.float64))
            b_t = torch.from_numpy(b.astype(np.float64))
            assert W_t.shape == self.layers[i].weight.shape, \
                f"Layer {i}: expected W shape {self.layers[i].weight.shape}, got {W_t.shape}"
            self.layers[i].weight.data.copy_(W_t)
            self.layers[i].bias.data.copy_(b_t)

    def _he_init(self):
        """He initialization for all layers."""
        for layer in self.layers:
            nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, n_in). Returns (batch, n_out)."""
        self._z_cache = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            self._z_cache.append(x)
            if i < self.L - 1:  # ReLU on all but output layer
                x = F.relu(x)
        return x

    # ---- NumPy convenience wrappers (used by analysis + tests) ----

    @staticmethod
    def from_numpy(arch: List[int], weights: WeightList) -> 'ReLUNet':
        """Factory: build from architecture and NumPy weight list."""
        return ReLUNet(arch, weights)

    def forward_numpy(self, x_np: np.ndarray, *, layout: str = "batch_first") -> np.ndarray:
        """Forward pass with NumPy input/output.

        Input layout is *not* auto-detected (publication safety).

        Args:
            x_np:
                - 1D: (n_in,) single sample
                - 2D: either (batch, n_in) when layout='batch_first' (default)
                      or (n_in, batch) when layout='features_first'.
            layout: 'batch_first' or 'features_first'.

        Returns:
            y_np with shape (batch, n_out) on CPU.
        """
        x_np = np.asarray(x_np)
        n_in = int(self.arch[0])

        if x_np.ndim == 1:
            if x_np.shape[0] != n_in:
                raise ValueError(
                    f"forward_numpy expected 1D input of shape ({n_in},), got {x_np.shape}."
                )
            x_np = x_np.reshape(1, n_in)
        elif x_np.ndim == 2:
            if layout == "batch_first":
                if x_np.shape[1] != n_in:
                    raise ValueError(
                        f"forward_numpy expected 2D batch_first input of shape (batch,{n_in}), got {x_np.shape}."
                    )
            elif layout == "features_first":
                if x_np.shape[0] != n_in:
                    raise ValueError(
                        f"forward_numpy expected 2D features_first input of shape ({n_in},batch), got {x_np.shape}."
                    )
                x_np = x_np.T
            else:
                raise ValueError("layout must be 'batch_first' or 'features_first'")
        else:
            raise ValueError(f"forward_numpy expected 1D or 2D input, got ndim={x_np.ndim}.")

        x_t = torch.from_numpy(x_np.astype(np.float64, copy=False))
        # Respect the model device (CPU vs CUDA)
        try:
            device = next(self.parameters()).device
        except StopIteration:
            device = torch.device('cpu')
        x_t = x_t.to(device)
        with torch.no_grad():
            y_t = self.forward(x_t)
        return y_t.detach().cpu().numpy()

    # ---- Diagnostics ----

    def param_count(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters())

    def get_flat_params(self) -> np.ndarray:
        """Return all parameters as a flat numpy array."""
        parts = []
        for layer in self.layers:
            parts.append(layer.weight.data.detach().cpu().numpy().ravel())
            parts.append(layer.bias.data.detach().cpu().numpy().ravel())
        return np.concatenate(parts)

    def gradient_norms(self) -> List[float]:
        """Per-layer gradient norms (from .weight.grad after backward)."""
        norms = []
        for layer in self.layers:
            if layer.weight.grad is not None:
                norms.append(float(layer.weight.grad.norm().item()))
            else:
                norms.append(0.0)
        return norms

    def dead_relu_fraction(self, x_sample: torch.Tensor) -> List[float]:
        """Fraction of neurons that never activate across sample.
        x_sample: (N, n_in) tensor.
        """
        with torch.no_grad():
            self.forward(x_sample)
        fracs = []
        for i in range(self.L - 1):  # skip output layer
            z = self._z_cache[i]  # (N, width)
            active = (z > 0).any(dim=0)  # which neurons ever activated
            fracs.append(float(1.0 - active.float().mean().item()))
        return fracs

    def effective_rank(self) -> List[float]:
        """Effective rank of each weight matrix via singular values."""
        ranks = []
        for layer in self.layers:
            W = layer.weight.data
            s = torch.linalg.svdvals(W)
            s = s / (s.sum() + 1e-12)
            entropy = -torch.sum(s * torch.log(s + 1e-12))
            ranks.append(float(torch.exp(entropy).item()))
        return ranks
