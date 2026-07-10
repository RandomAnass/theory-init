"""
Training loop with comprehensive experiment logging.
Tracks: loss, L2/Linf errors, gradient norms, dead ReLU %, timing.
Uses PyTorch for training. Optimized for GPU (A6000-class).
"""
import numpy as np
import torch
import torch.nn.functional as F
import warnings
import time
import json
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional
from model import ReLUNet  # top-level module (py-modules layout; see pyproject.toml)

_COMPILE_WARNED_ARCHS: set[str] = set()

@dataclass
class EpochLog:
    epoch: int
    train_mse: float
    test_mse: float
    test_linf: float
    test_l2_rel: float     # relative L2 error
    grad_norm_total: float
    grad_norms_per_layer: List[float]
    dead_relu_fracs: List[float]
    wall_time_s: float      # cumulative
    param_norm: float
    val_mse: float = -1.0   # validation MSE (only when val_split > 0)

@dataclass
class RunResult:
    target: str
    method: str
    arch: List[int]
    seed: int
    n_params: int
    # Pre-training diagnostics
    init_mse: float
    init_linf: float
    init_time_s: float      # time to compute initialization
    theory_bound: Optional[float]  # proven error bound, if available
    # Training logs
    logs: List[EpochLog] = field(default_factory=list)
    # Post-training
    final_mse: float = 0.0
    final_linf: float = 0.0
    best_mse: float = float('inf')   # minimum test MSE across all epochs
    best_epoch: int = 0               # epoch at which best_mse was achieved
    total_train_time_s: float = 0.0
    epochs_to_1e2: int = -1   # epochs to reach MSE < 0.01
    epochs_to_1e3: int = -1   # epochs to reach MSE < 0.001
    epochs_to_1e4: int = -1   # epochs to reach MSE < 0.0001
    converged: bool = False
    lr: float = 0.001
    # Early stopping (only when val_split > 0)
    best_val_mse: float = -1.0      # best validation MSE
    best_val_epoch: int = -1         # epoch at which best val MSE was achieved
    stopped_early: bool = False      # whether early stopping triggered
    # LR sensitivity
    lr_sensitivity: Dict = field(default_factory=dict)

    def to_dict(self):
        d = asdict(self)
        d['logs'] = [asdict(l) for l in self.logs]
        return d


def _auto_batch_size(N: int, device: str) -> int:
    """Pick batch size based on device. GPU can handle much larger batches
    for these small MLPs (< 100K params)."""
    if 'cuda' in device:
        return min(N, 4096)
    return min(N, 512)


def train_single(target_name: str, method: str, arch: List[int],
                 data: dict, seed: int = 0, epochs: int = 2000,
                 lr: float = 1e-3, batch_size: int = 0,
                 log_every: int = 50, degree: int = 7,
                 theory_bound: Optional[float] = None,
                 device: str = 'cpu',
                 compile_model: bool = True,
                 strict_theory: bool = False,
                 padding: str = 'dead',
                 val_split: float = 0.0,
                 early_stop_patience: int = 0) -> RunResult:
    """Run a single training experiment with full logging.

    Data boundary: receives NumPy arrays from make_data(),
    converts to torch.Tensor (float64) at the top.
    Layout: make_data returns x: (N, d_in), y: (N,) — PyTorch-native.

    val_split: fraction of training data to hold out for validation (0 = off).
               When > 0, enables val MSE logging. Combined with
               early_stop_patience > 0 to enable early stopping.
    early_stop_patience: stop after this many epochs without val MSE improvement.
                         Requires val_split > 0. Best-val-epoch model is restored
                         before final test evaluation. 0 = no early stopping.

    GPU optimizations:
    - Auto batch size (4096 for GPU, 512 for CPU)
    - torch.compile for repeated archs (requires PyTorch >= 2.0)
    - Pre-allocated index buffer for shuffling
    - Reduced diagnostic overhead (gradient norms only at log points)
    """
    import initializers  # top-level module (py-modules layout)

    # --- Seed all RNGs for full reproducibility ---
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    # --- Convert data to tensors (float64) ---
    x_train_np = data['x_train'].astype(np.float64)
    y_train_np = data['y_train'].astype(np.float64)
    x_test_np = data['x_test'].astype(np.float64)
    y_test_np = data['y_test'].astype(np.float64)

    # --- Optional train/val split ---
    use_val = val_split > 0
    if use_val:
        N_full = x_train_np.shape[0]
        N_val = int(N_full * val_split)
        N_train = N_full - N_val
        # Deterministic split using seed
        split_rng = np.random.RandomState(seed + 9999)
        perm = split_rng.permutation(N_full)
        train_idx = perm[:N_train]
        val_idx = perm[N_train:]
        x_val_np = x_train_np[val_idx]
        y_val_np = y_train_np[val_idx]
        x_train_np = x_train_np[train_idx]
        y_train_np = y_train_np[train_idx]

    x_train = torch.from_numpy(x_train_np).to(device, non_blocking=True)   # (N, d_in)
    y_train = torch.from_numpy(y_train_np).unsqueeze(1).to(device, non_blocking=True)  # (N, 1)
    x_test = torch.from_numpy(x_test_np).to(device, non_blocking=True)
    y_test = torch.from_numpy(y_test_np).unsqueeze(1).to(device, non_blocking=True)
    if use_val:
        x_val = torch.from_numpy(x_val_np).to(device, non_blocking=True)
        y_val = torch.from_numpy(y_val_np).unsqueeze(1).to(device, non_blocking=True)
    N = x_train.shape[0]

    if batch_size <= 0:
        batch_size = _auto_batch_size(N, device)

    # --- Initialization (on CPU, theory weights are NumPy) ---
    t0 = time.time()
    weights = initializers.get_init(
        target_name, arch, method,
        seed=seed, degree=degree,
        strict_theory=strict_theory,
        padding=padding,
    )
    init_time = time.time() - t0

    net = ReLUNet(arch, weights).to(device)

    # --- LSUV phase 2: data-dependent variance correction ---
    if method == 'lsuv':
        lsuv_batch_size = min(256, N)
        lsuv_batch = x_train[:lsuv_batch_size]
        t_lsuv = time.time()
        lsuv_diag = initializers.lsuv_init(net, lsuv_batch)
        init_time += time.time() - t_lsuv

    # --- Data-dependent init phase 2: solve output layer via ridge regression ---
    if method == 'data_dependent':
        t_dd = time.time()
        dd_diag = initializers.data_dependent_init(net, x_train, y_train)
        init_time += time.time() - t_dd

    # --- torch.compile for GPU speedup (PyTorch >= 2.0) ---
    compiled_forward = net
    use_cuda = 'cuda' in device
    if use_cuda and compile_model and hasattr(torch, 'compile'):
        arch_key = str(arch)
        try:
            compiled_forward = torch.compile(net, mode='reduce-overhead')
        except Exception as e:
            if arch_key not in _COMPILE_WARNED_ARCHS:
                _COMPILE_WARNED_ARCHS.add(arch_key)
                warnings.warn(
                    f"torch.compile failed for arch={arch_key}; falling back to eager. Error: {type(e).__name__}: {e}",
                    RuntimeWarning,
                )
            compiled_forward = net  # fallback if compile fails

    # --- Pre-training evaluation ---
    if use_cuda:
        torch.cuda.synchronize()
    with torch.no_grad():
        y_pred_test = compiled_forward(x_test)
        init_mse = float(F.mse_loss(y_pred_test, y_test).item())
        init_linf = float((y_pred_test - y_test).abs().max().item())

    result = RunResult(
        target=target_name, method=method, arch=arch, seed=seed,
        n_params=net.param_count(), init_mse=init_mse, init_linf=init_linf,
        init_time_s=init_time, theory_bound=theory_bound, lr=lr
    )

    # Check if already exact (Group 0)
    if init_mse < 1e-12:
        result.final_mse = init_mse
        result.final_linf = init_linf
        result.best_mse = init_mse
        result.best_epoch = 0
        result.converged = True
        result.epochs_to_1e2 = 0
        result.epochs_to_1e3 = 0
        result.epochs_to_1e4 = 0
        if use_val:
            result.best_val_mse = init_mse
            result.best_val_epoch = 0
        pnorm = sum(p.data.norm().item()**2 for p in net.parameters())**0.5
        _val0 = init_mse if use_val else -1.0
        result.logs.append(EpochLog(
            0, init_mse, init_mse, init_linf, 0.0, 0.0, [], [], 0.0, pnorm,
            val_mse=_val0
        ))
        return result

    # --- Training loop ---
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    use_cuda = 'cuda' in device
    # Deterministic shuffling generator on the active device.
    gen = torch.Generator(device=device if use_cuda else 'cpu')
    gen.manual_seed(seed + 1000)

    # Pre-allocate for shuffling on the active device.
    idx_buf = torch.empty(N, dtype=torch.long, device=device if use_cuda else 'cpu')

    # Diagnostic sample for dead ReLU check.
    # 500 points sufficient for dead-neuron statistics (binary per neuron).
    n_diag = min(500, x_test.shape[0])
    diag_sample = x_test[:n_diag]

    # Pre-compute y_test stats for relative error
    y_test_absmax = float(y_test.abs().max().item()) + 1e-10

    # Early stopping state
    _es_best_val = float('inf')
    _es_best_epoch = 0
    _es_best_state = None
    _es_patience_counter = 0
    use_early_stop = use_val and early_stop_patience > 0

    if use_cuda:
        torch.cuda.synchronize()
    train_start = time.time()

    for epoch in range(epochs + 1):
        # Mini-batch training
        if epoch > 0:
            net.train()
            torch.randperm(N, generator=gen, out=idx_buf)
            idx = idx_buf
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                xb = x_train[idx[start:end]]
                yb = y_train[idx[start:end]]

                optimizer.zero_grad(set_to_none=True)
                pred = compiled_forward(xb)
                loss = F.mse_loss(pred, yb)
                loss.backward()
                optimizer.step()

        # --- Convergence milestone check ---
        # Moved to log_every intervals (below) to reuse test_mse from the
        # logging block.  Accuracy is ±log_every epochs — acceptable.

        # --- Early stopping check on val set (every epoch) ---
        _cur_val_mse = -1.0
        if use_val and epoch > 0:
            net.eval()
            with torch.no_grad():
                _val_pred = compiled_forward(x_val)
                _cur_val_mse = float(F.mse_loss(_val_pred, y_val).item())
            if use_early_stop:
                if _cur_val_mse < _es_best_val:
                    _es_best_val = _cur_val_mse
                    _es_best_epoch = epoch
                    _es_best_state = {k: v.clone() for k, v in net.state_dict().items()}
                    _es_patience_counter = 0
                else:
                    _es_patience_counter += 1
                if _es_patience_counter >= early_stop_patience:
                    # Log this final epoch before breaking
                    net.eval()
                    with torch.no_grad():
                        y_pred_train = compiled_forward(x_train)
                        train_mse = float(F.mse_loss(y_pred_train, y_train).item())
                        y_pred_test = compiled_forward(x_test)
                        test_mse = float(F.mse_loss(y_pred_test, y_test).item())
                        test_linf = float((y_pred_test - y_test).abs().max().item())
                        test_l2_rel = float(test_mse**0.5) / y_test_absmax
                    # Check convergence milestones before break
                    if test_mse < 0.01 and result.epochs_to_1e2 < 0:
                        result.epochs_to_1e2 = epoch
                    if test_mse < 0.001 and result.epochs_to_1e3 < 0:
                        result.epochs_to_1e3 = epoch
                    if test_mse < 0.0001 and result.epochs_to_1e4 < 0:
                        result.epochs_to_1e4 = epoch
                    pnorm = sum(p.data.norm().item()**2 for p in net.parameters())**0.5
                    wall_time = time.time() - train_start
                    log = EpochLog(epoch, train_mse, test_mse, test_linf, test_l2_rel,
                                  0.0, [], [], wall_time, pnorm, val_mse=_cur_val_mse)
                    result.logs.append(log)
                    result.stopped_early = True
                    break

        # --- Logging (only at intervals) ---
        if epoch % log_every == 0 or epoch == epochs:
            net.eval()
            with torch.no_grad():
                y_pred_train = compiled_forward(x_train)
                train_mse = float(F.mse_loss(y_pred_train, y_train).item())

                y_pred_test = compiled_forward(x_test)
                test_mse = float(F.mse_loss(y_pred_test, y_test).item())
                test_linf = float((y_pred_test - y_test).abs().max().item())
                test_l2_rel = float(test_mse**0.5) / y_test_absmax

                # Val MSE for logging (reuse if already computed this epoch)
                if use_val and _cur_val_mse < 0:
                    _val_pred = compiled_forward(x_val)
                    _cur_val_mse = float(F.mse_loss(_val_pred, y_val).item())

            # --- Convergence milestones (reuse test_mse from above) ---
            if epoch > 0:
                if test_mse < 0.01 and result.epochs_to_1e2 < 0:
                    result.epochs_to_1e2 = epoch
                if test_mse < 0.001 and result.epochs_to_1e3 < 0:
                    result.epochs_to_1e3 = epoch
                if test_mse < 0.0001 and result.epochs_to_1e4 < 0:
                    result.epochs_to_1e4 = epoch

            # Gradient diagnostics (on a subset for speed)
            optimizer.zero_grad(set_to_none=True)
            pred_diag = compiled_forward(diag_sample)
            y_diag = y_test[:n_diag]
            loss_diag = F.mse_loss(pred_diag, y_diag)
            loss_diag.backward()
            gnorms = net.gradient_norms()
            gnorm_total = float(sum(g**2 for g in gnorms)**0.5)

            dead_fracs = net.dead_relu_fraction(diag_sample)

            # Compute param norm on GPU directly
            pnorm = sum(p.data.norm().item()**2 for p in net.parameters())**0.5

            if use_cuda:
                torch.cuda.synchronize()
            wall_time = time.time() - train_start

            log = EpochLog(epoch, train_mse, test_mse, test_linf, test_l2_rel,
                          gnorm_total, gnorms, dead_fracs, wall_time, pnorm,
                          val_mse=_cur_val_mse)
            result.logs.append(log)

    # --- Restore best-val model if early stopping was used ---
    if use_early_stop and _es_best_state is not None:
        net.load_state_dict(_es_best_state)
        result.best_val_mse = _es_best_val
        result.best_val_epoch = _es_best_epoch
        # Evaluate restored model on test set
        net.eval()
        with torch.no_grad():
            y_pred_test_final = compiled_forward(x_test)
            result.final_mse = float(F.mse_loss(y_pred_test_final, y_test).item())
            result.final_linf = float((y_pred_test_final - y_test).abs().max().item())
    else:
        result.final_mse = result.logs[-1].test_mse
        result.final_linf = result.logs[-1].test_linf

    if use_cuda:
        torch.cuda.synchronize()
    # Best MSE across all logged epochs
    best_log = min(result.logs, key=lambda l: l.test_mse)
    result.best_mse = best_log.test_mse
    result.best_epoch = best_log.epoch
    result.total_train_time_s = time.time() - train_start
    result.converged = result.final_mse < 0.01
    return result


def run_lr_sensitivity(target_name: str, method: str, arch: List[int],
                       data: dict, seed: int = 0, degree: int = 7,
                       lrs: List[float] = None, epochs: int = 1000,
                       device: str = 'cpu') -> Dict:
    """Test sensitivity to learning rate. Returns {lr: final_mse}."""
    if lrs is None:
        lrs = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    results = {}
    for lr in lrs:
        r = train_single(target_name, method, arch, data, seed=seed,
                        epochs=epochs, lr=lr, log_every=epochs, degree=degree,
                        device=device)
        results[lr] = r.final_mse
    return results
