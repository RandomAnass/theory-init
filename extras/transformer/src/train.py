"""Training loop for the tiny transformer."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from .model import TinyTransformer

logger = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    eval_every_epoch: int = 1
    log_every_step: int = 100
    n_workers: int = 0           # data is in-memory tensors; no workers needed
    use_amp: bool = False        # for determinism we keep FP32
    label_smoothing: float = 0.0


def evaluate(model: TinyTransformer, x: torch.Tensor, y: torch.Tensor,
             batch_size: int, device) -> dict:
    """Compute mean cross-entropy loss and top-1 accuracy on (x, y)."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            xb = x[start:start + batch_size].to(device)
            yb = y[start:start + batch_size].to(device)
            logits, _ = model(xb)
            loss = F.cross_entropy(
                logits.reshape(-1, model.cfg.vocab_size),
                yb.reshape(-1),
                reduction='sum',
            )
            preds = logits.argmax(dim=-1)
            total_loss += loss.item()
            total_correct += (preds == yb).sum().item()
            total += yb.numel()
    return {
        'loss': total_loss / total,
        'acc': total_correct / total,
        'n': total,
    }


def train_model(model: TinyTransformer, x_train: torch.Tensor, y_train: torch.Tensor,
                x_val: torch.Tensor, y_val: torch.Tensor,
                cfg: TrainConfig, device, log_prefix: str = "") -> dict:
    """Train model in-place, return a dict of (loss, acc) histories per epoch.

    Uses Adam, optional grad clipping, optional label smoothing.
    """
    model.train()
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                              weight_decay=cfg.weight_decay)
    history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'wall_s': []}

    n = x_train.shape[0]
    n_steps_per_epoch = max(1, (n + cfg.batch_size - 1) // cfg.batch_size)
    g_perm = torch.Generator(device='cpu').manual_seed(0)

    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=g_perm)
        losses = []
        for step in range(n_steps_per_epoch):
            idx = perm[step * cfg.batch_size:(step + 1) * cfg.batch_size]
            xb = x_train[idx].to(device)
            yb = y_train[idx].to(device)
            logits, _ = model(xb)
            loss = F.cross_entropy(
                logits.reshape(-1, model.cfg.vocab_size),
                yb.reshape(-1),
                label_smoothing=cfg.label_smoothing,
            )
            optim.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optim.step()
            losses.append(loss.item())

        if epoch % cfg.eval_every_epoch == 0:
            val = evaluate(model, x_val, y_val, cfg.batch_size, device)
            wall = time.time() - t0
            history['train_loss'].append(float(np.mean(losses)))
            history['val_loss'].append(val['loss'])
            history['val_acc'].append(val['acc'])
            history['wall_s'].append(wall)
            if epoch % max(1, cfg.epochs // 10) == 0 or epoch in (1, cfg.epochs):
                logger.info(
                    "%s epoch %3d/%3d | train_loss=%.4f val_loss=%.4f val_acc=%.4f | %.1fs",
                    log_prefix, epoch, cfg.epochs,
                    history['train_loss'][-1], val['loss'], val['acc'], wall,
                )
    return history


__all__ = ['TrainConfig', 'evaluate', 'train_model']
