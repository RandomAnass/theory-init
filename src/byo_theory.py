"""byo_theory.py — Bring-your-own theory: build Theory-Init weights from a PWL spec.

Public API (importable as `from byo_theory import ...`):
    theory_rows_from_pwl(breakpoints, values, direction, arch, padding_scale, seed)
        -> list of (W, b) tensors ready for ReLUNet(arch, weights_list).

    train_from_spec(spec_path, x, y, arch, epochs, lr, device, seed)
        -> RunResult with trained network + history.

CLI (after `pip install -e .`):
    theory-init init --spec spec.json --arch 10,64,64,64,1 --out init.pt
    theory-init train --spec spec.json --data data.npz --arch 10,64,64,64,1 \
                     --epochs 3000 --out checkpoint.pt

PWL specification format (JSON):
{
  "breakpoints": [t_1, ..., t_N],     // N interior breakpoints
  "values":      [v_1, ..., v_N],     // f-hat at each breakpoint
  "direction":   [u_1, ..., u_{d_in}],// 1D projection (normalized)
  "padding_scale": 0.1                // optional, default 0.1
}

The N theory rows of layer 1 become   W_{1,i,:} = direction,
b_{1,i} = -breakpoints[i],   i = 1..N.   Remaining w-N rows are He-padding at
scale `padding_scale * sqrt(2/d_in)`.   Middle layers are I + Delta with
sigma_Delta = 1e-2;  output layer is small-random N(0, 0.01 * 2/w).
"""
from __future__ import annotations
import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch


@dataclass
class PWLSpec:
    breakpoints: np.ndarray   # (N,)
    values: np.ndarray        # (N,)  — recorded for completeness; we only need t_i in layer 1
    direction: np.ndarray     # (d_in,)
    padding_scale: float = 0.1

    @classmethod
    def from_json(cls, path: str | Path) -> "PWLSpec":
        d = json.loads(Path(path).read_text())
        u = np.asarray(d["direction"], dtype=np.float64)
        u = u / max(np.linalg.norm(u), 1e-12)
        return cls(
            breakpoints=np.asarray(d["breakpoints"], dtype=np.float64),
            values=np.asarray(d["values"], dtype=np.float64),
            direction=u,
            padding_scale=float(d.get("padding_scale", 0.1)),
        )


def theory_rows_from_pwl(
    spec: PWLSpec, arch: Sequence[int], seed: int = 0, sigma_delta: float = 1e-2,
    alpha_out: float = 0.1,
) -> List[np.ndarray]:
    """Build per-layer weight matrices for a ReLUNet that starts at Theory-Init.

    arch[0] = d_in, arch[1..-2] = hidden widths (assumed equal = w), arch[-1] = 1.
    Returns: list of (W_l, b_l) numpy arrays compatible with ReLUNet(arch, weights_list).

    The first N=len(breakpoints) rows of layer 1 are deterministic theory rows
    encoding hinges relu(direction . x - t_i). The remaining w-N rows are He
    padding at scale `spec.padding_scale * sqrt(2/d_in)`. Middle layers are
    I + Delta with Delta ~ N(0, sigma_delta^2). Output is N(0, alpha_out^2 * 2/w).
    """
    if len(arch) < 3:
        raise ValueError("arch must have at least input, one hidden, output")
    d_in = arch[0]
    w = arch[1]
    for a in arch[1:-1]:
        if a != w:
            raise ValueError(f"All hidden widths must equal (got {arch[1:-1]})")
    if spec.direction.shape[0] != d_in:
        raise ValueError(f"direction has length {spec.direction.shape[0]} but arch d_in={d_in}")
    if len(spec.breakpoints) > w:
        raise ValueError(f"N={len(spec.breakpoints)} breakpoints exceeds width {w}")

    rng = np.random.RandomState(seed)
    weights: List = []   # list of (W, b) tuples, one per layer

    # Layer 1: theory rows + He padding
    N = len(spec.breakpoints)
    W1 = np.zeros((w, d_in), dtype=np.float64)
    b1 = np.zeros(w, dtype=np.float64)
    for i in range(N):
        W1[i, :] = spec.direction
        b1[i] = -spec.breakpoints[i]
    pad_std = spec.padding_scale * np.sqrt(2.0 / d_in)
    W1[N:, :] = rng.randn(w - N, d_in) * pad_std
    weights.append((W1, b1))

    # Middle layers: I + Delta
    for _ in range(len(arch) - 3):
        Wmid = np.eye(w, dtype=np.float64) + rng.randn(w, w) * sigma_delta
        bmid = np.zeros(w, dtype=np.float64)
        weights.append((Wmid, bmid))

    # Output layer: small random
    out_std = alpha_out * np.sqrt(2.0 / w)
    Wout = rng.randn(arch[-1], w) * out_std
    bout = np.zeros(arch[-1], dtype=np.float64)
    weights.append((Wout, bout))
    return weights


def _parse_arch(s: str) -> List[int]:
    return [int(x) for x in s.split(",")]


def _cmd_init(args: argparse.Namespace) -> int:
    spec = PWLSpec.from_json(args.spec)
    arch = _parse_arch(args.arch)
    weights = theory_rows_from_pwl(spec, arch, seed=args.seed,
                                   sigma_delta=args.sigma_delta,
                                   alpha_out=args.alpha_out)
    state = {}
    for i, (W, b) in enumerate(weights):
        state[f"W_{i}"] = torch.from_numpy(W)
        state[f"b_{i}"] = torch.from_numpy(b)
    state["_meta"] = {"arch": arch, "seed": args.seed,
                      "N_theory": len(spec.breakpoints),
                      "padding_scale": spec.padding_scale}
    torch.save(state, args.out)
    print(f"wrote initialised state to {args.out}")
    print(f"  arch={arch}, N theory rows={len(spec.breakpoints)} / {arch[1]}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    # local imports so `theory-init init` works without trainer's torch+model deps
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from model import ReLUNet  # type: ignore

    spec = PWLSpec.from_json(args.spec)
    arch = _parse_arch(args.arch)
    weights = theory_rows_from_pwl(spec, arch, seed=args.seed,
                                   sigma_delta=args.sigma_delta,
                                   alpha_out=args.alpha_out)
    net = ReLUNet(arch, weights).to(args.device)

    data = np.load(args.data)
    x = torch.tensor(data["x"], dtype=torch.float64, device=args.device)
    y = torch.tensor(data["y"], dtype=torch.float64, device=args.device)

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    bs = min(args.batch_size, x.shape[0])
    n = x.shape[0]
    print(f"training {len(arch)-1}-layer ReLUNet on {n} samples for {args.epochs} epochs")
    for ep in range(args.epochs):
        perm = torch.randperm(n, device=args.device)
        net.train()
        for s_ in range(0, n, bs):
            idx = perm[s_:s_ + bs]
            loss = torch.nn.functional.mse_loss(net(x[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        if (ep + 1) % max(1, args.epochs // 10) == 0:
            net.eval()
            with torch.no_grad():
                tr_mse = float(torch.nn.functional.mse_loss(net(x), y))
            print(f"  epoch {ep+1:4d}  train_mse={tr_mse:.5f}")

    torch.save({"state_dict": net.state_dict(), "arch": arch}, args.out)
    print(f"wrote trained checkpoint to {args.out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser("theory-init", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Build Theory-Init weights from a PWL spec")
    p_init.add_argument("--spec", required=True, help="JSON PWL spec file")
    p_init.add_argument("--arch", required=True,
                        help="comma-separated, e.g. 10,64,64,64,1")
    p_init.add_argument("--seed", type=int, default=0)
    p_init.add_argument("--sigma-delta", type=float, default=1e-2)
    p_init.add_argument("--alpha-out", type=float, default=0.1)
    p_init.add_argument("--out", default="theory_init_state.pt")
    p_init.set_defaults(func=_cmd_init)

    p_train = sub.add_parser("train",
                              help="Init from PWL spec + train on numpy data file")
    p_train.add_argument("--spec", required=True)
    p_train.add_argument("--data", required=True,
                          help="npz with arrays 'x' (N,d) and 'y' (N,)")
    p_train.add_argument("--arch", required=True)
    p_train.add_argument("--seed", type=int, default=0)
    p_train.add_argument("--epochs", type=int, default=3000)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--batch-size", type=int, default=256)
    p_train.add_argument("--sigma-delta", type=float, default=1e-2)
    p_train.add_argument("--alpha-out", type=float, default=0.1)
    p_train.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p_train.add_argument("--out", default="theory_init_trained.pt")
    p_train.set_defaults(func=_cmd_train)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
