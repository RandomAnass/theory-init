#!/usr/bin/env python3
"""lmc_weight_viz.py — Hero weight-space visualization for ICML 2026 WSS.

Shows that theory-init networks are pre-aligned in weight space by visualising
trained layer-0 weights of multiple seeds across three init schemes
(He, Theory, Orthogonal) on Yacht Hydrodynamics.

Three-panel composition:
  (A) Layer-0 weight heatmaps for two seeds of each init -- the eye sees that
      two theory-init nets share identical physics rows (top 4) while He and
      Orthogonal look like uncorrelated noise across seeds.
  (B) Cross-seed cosine-similarity matrix of layer-0 weights flattened per
      seed: theory-init pairs are ~1.0, He/Ortho pairs sit around 0.
  (C) Per-row L2 norm of layer-0 (mean +/- std over 4 seeds): the four physics
      rows in theory-init tower above all other rows even after training.

Outputs:
  PDF + PNG at results/figures/ (override with $OUT_DIR).

Requires layer-0 checkpoints from `python lmc_experiment.py train`
(results/lmc/checkpoints/<dataset>_<init>_s<seed>.pt; override with $CKPT_DIR).

Usage:
    python lmc_weight_viz.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import gridspec
from matplotlib.colors import TwoSlopeNorm

# ---- paths -----------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
# Checkpoints are produced by `python lmc_experiment.py train` (which writes to
# results/lmc/checkpoints/<dataset>_<init>_s<seed>.pt). Override with $CKPT_DIR.
CKPT_DIR = Path(os.environ.get(
    "CKPT_DIR", SCRIPT_DIR / "results" / "lmc" / "checkpoints"))
OUT_DIR = Path(os.environ.get("OUT_DIR", SCRIPT_DIR / "results" / "figures"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET = "yacht"
INITS = ["he", "theory", "orthogonal"]
INIT_LABELS = {"he": "He", "theory": "Theory (ours)", "orthogonal": "Orthogonal"}
SEEDS = [0, 1, 2, 3]
N_PHYSICS = 4  # number of theory-init physics rows for Yacht

# ---- load ------------------------------------------------------------------


def load_layer0(init: str, seed: int) -> np.ndarray:
    ck = torch.load(
        CKPT_DIR / f"{DATASET}_{init}_s{seed}.pt",
        weights_only=False,
        map_location="cpu",
    )
    return ck["state_dict"]["layers.0.weight"].numpy()


def load_all() -> dict[str, np.ndarray]:
    """Returns {init: array of shape (n_seeds, 64, 6)}."""
    out = {}
    for init in INITS:
        out[init] = np.stack([load_layer0(init, s) for s in SEEDS], axis=0)
    return out


# ---- plotting --------------------------------------------------------------


def plot_figure(W: dict[str, np.ndarray], save_pdf: Path, save_png: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 8,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(10.5, 4.6))
    # outer grid: 2 columns -> A (cosine 4x4 per init), B (per-row L2 norms)
    gs0 = gridspec.GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[1.5, 1.7],
        wspace=0.45,
    )

    # ============================================================
    # PANEL A — cross-seed cosine similarity (per init, 4x4)
    # ============================================================
    gsA = gridspec.GridSpecFromSubplotSpec(
        3,
        1,
        subplot_spec=gs0[0],
        hspace=0.6,
    )

    for r, init in enumerate(INITS):
        ax = fig.add_subplot(gsA[r])
        flat = W[init].reshape(len(SEEDS), -1)  # (4, 64*6)
        flat = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-12)
        S = flat @ flat.T  # (4,4) cosine similarity
        im2 = ax.imshow(S, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels([f"s{s}" for s in SEEDS])
        ax.set_yticklabels([f"s{s}" for s in SEEDS])
        ax.tick_params(length=0)
        # off-diagonal mean for tag
        off = S[~np.eye(4, dtype=bool)].mean()
        ax.set_title(
            f"{INIT_LABELS[init]}  $\\bar{{c}}_{{\\mathrm{{off}}}}={off:.2f}$",
            fontsize=8,
            pad=2,
        )
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)

    axA_top = fig.add_subplot(gs0[0], frame_on=False)
    axA_top.set_xticks([])
    axA_top.set_yticks([])
    axA_top.set_title(
        "(A)  Cross-seed cosine sim. of $W^{(0)}$",
        loc="left",
        fontsize=10,
        pad=20,
    )

    # ============================================================
    # PANEL B — per-row L2 norm of layer 0 (mean +/- std across seeds)
    # ============================================================
    axC = fig.add_subplot(gs0[1])
    colors = {
        "he": "#1f77b4",
        "theory": "#d62728",
        "orthogonal": "#2ca02c",
    }
    rows = np.arange(64)
    for init in INITS:
        norms = np.linalg.norm(W[init], axis=2)  # (n_seeds, 64)
        mu = norms.mean(0)
        sd = norms.std(0)
        axC.plot(
            rows,
            mu,
            color=colors[init],
            label=INIT_LABELS[init],
            lw=1.2,
        )
        axC.fill_between(
            rows,
            mu - sd,
            mu + sd,
            color=colors[init],
            alpha=0.18,
            linewidth=0,
        )
    axC.axvspan(-0.5, N_PHYSICS - 0.5, color="orange", alpha=0.20, lw=0)
    axC.annotate(
        "physics\nrows",
        xy=(N_PHYSICS / 2 - 0.5, 4.8),
        xytext=(12, 4.8),
        ha="left",
        va="center",
        fontsize=7.5,
        color="#a05a00",
        arrowprops=dict(arrowstyle="-", color="#a05a00", lw=0.7),
    )
    axC.set_xlim(-0.5, 63.5)
    axC.set_xlabel("layer-0 row index $i$")
    axC.set_ylabel(r"$\|W^{(0)}_{i,:}\|_2$")
    axC.set_title(
        "(B)  Per-row L2 norm (mean $\\pm$ std, 4 seeds)",
        loc="left",
        fontsize=10,
        pad=6,
    )
    axC.legend(frameon=False, loc="upper right", handlelength=1.4)
    axC.grid(alpha=0.25, lw=0.5)

    fig.subplots_adjust(left=0.05, right=0.985, top=0.86, bottom=0.13)
    fig.savefig(save_pdf, bbox_inches="tight", dpi=300)
    fig.savefig(save_png, bbox_inches="tight", dpi=200)
    plt.close(fig)


# ---- main ------------------------------------------------------------------


def main() -> int:
    print("[viz] loading checkpoints ...")
    W = load_all()
    for init in INITS:
        print(f"  {init}: shape={W[init].shape}, mean|w|={np.abs(W[init]).mean():.3f}")

    save_pdf = OUT_DIR / "fig_weight_viz.pdf"
    save_png = OUT_DIR / "fig_weight_viz.png"
    plot_figure(W, save_pdf, save_png)
    print(f"[viz] saved {save_pdf}")
    print(f"[viz] saved {save_png}")

    # quick numerical summary used in caption
    print("\n[viz] cross-seed cosine summary (off-diagonal mean):")
    for init in INITS:
        flat = W[init].reshape(len(SEEDS), -1)
        flat = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-12)
        S = flat @ flat.T
        off = S[~np.eye(len(SEEDS), dtype=bool)].mean()
        print(f"  {init}: {off:.3f}")

    print("\n[viz] mean physics-row norm vs padding-row norm (theory):")
    for s in SEEDS:
        Wt = W["theory"][s]
        nphys = np.linalg.norm(Wt[:N_PHYSICS], axis=1).mean()
        npad = np.linalg.norm(Wt[N_PHYSICS:], axis=1).mean()
        print(f"  seed {s}: physics={nphys:.3f}, padding={npad:.3f}, ratio={nphys/npad:.1f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
