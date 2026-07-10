#!/usr/bin/env python3
"""run_data_size_sweep.py — Test MSE vs train fraction across {TI, He, Ortho}.

For each (dataset, method, fraction, seed):
  - Load UCI dataset; apply the canonical normalised 80/20 train/test split.
  - Subsample the training set to int(fraction * n_train) rows; the test split
    is unchanged. Subsampling RNG is seeded by (seed, fraction) so each
    fraction is a deterministic subset of the full train.
  - Build [d_in, 64, 64, 64, 1] with the same theory-init / random init used in
    the paper (run_benchmarks._theory_init_*  /  initializers._random_init).
  - Train with Adam lr=1e-3, batch size 256, up to 3000 epochs.
  - Record best-training-time test MSE (cheap: every eval epoch).

Output: experiments/results/data_size_sweep.json — list of records
{benchmark, method, fraction, seed, n_train, best_test_mse, ...}.

Usage:
    python experiments/run_data_size_sweep.py                       # all
    python experiments/run_data_size_sweep.py --datasets yacht       # one
    python experiments/run_data_size_sweep.py --quick                # smoke
    python experiments/run_data_size_sweep.py --device cuda          # GPU
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import initializers  # noqa: E402
from model import ReLUNet  # noqa: E402
from run_benchmarks import (  # noqa: E402
    load_yacht, load_energy, load_concrete,
    normalise_data, THEORY_INIT_FUNCS,
)

LOADERS = {"yacht": load_yacht, "energy": load_energy, "concrete": load_concrete}
METHODS = ["theory", "he", "orthogonal"]
FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.00]


def build_net(method: str, dataset: str, arch: list, seed: int) -> ReLUNet:
    if method == "theory":
        weights_list = THEORY_INIT_FUNCS[dataset](arch, seed=seed)
    else:
        weights_list = initializers._random_init(arch, seed, mode=method)
    return ReLUNet(arch, weights_list)


def subsample_train(data: dict, fraction: float, seed: int) -> dict:
    if fraction >= 1.0:
        return data
    n_full = data["x_train"].shape[0]
    n_keep = max(2, int(round(fraction * n_full)))
    rng = np.random.RandomState(seed * 1009 + int(round(fraction * 10000)))
    idx = rng.permutation(n_full)[:n_keep]
    out = dict(data)
    out["x_train"] = data["x_train"][idx]
    out["y_train"] = data["y_train"][idx]
    return out


def train(net: ReLUNet, data: dict, epochs: int, lr: float,
          device: str, eval_every: int = 10) -> dict:
    x_tr = torch.tensor(data["x_train"], dtype=torch.float64, device=device)
    y_tr = torch.tensor(data["y_train"], dtype=torch.float64, device=device)
    x_te = torch.tensor(data["x_test"], dtype=torch.float64, device=device)
    y_te = torch.tensor(data["y_test"], dtype=torch.float64, device=device)
    net = net.to(device)

    bs = min(256, x_tr.shape[0])
    n = x_tr.shape[0]
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    best_test_mse = float("inf")
    best_epoch = 0

    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        net.train()
        for start in range(0, n, bs):
            idx = perm[start:start + bs]
            xb, yb = x_tr[idx], y_tr[idx]
            pred = net(xb)
            loss = nn.functional.mse_loss(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            net.eval()
            with torch.no_grad():
                pred = net(x_te)
                test_mse = float(nn.functional.mse_loss(pred, y_te))
            if test_mse < best_test_mse:
                best_test_mse = test_mse
                best_epoch = ep + 1
    return {"best_test_mse": best_test_mse, "best_epoch": best_epoch}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=list(LOADERS.keys()),
                   choices=list(LOADERS.keys()))
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--fractions", nargs="+", type=float, default=FRACTIONS)
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--epochs", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--quick", action="store_true",
                   help="2 seeds, 200 epochs, 2 fractions — smoke")
    p.add_argument("--out",
                   default=str(ROOT / "experiments" / "results" / "data_size_sweep.json"))
    args = p.parse_args()

    if args.quick:
        args.seeds = 2
        args.epochs = 200
        args.fractions = [0.25, 1.0]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {(r["benchmark"], r["method"], r["fraction"], r["seed"]) for r in records}
    if records:
        print(f"resuming: loaded {len(records)} existing records")

    total = len(args.datasets) * len(args.methods) * len(args.fractions) * args.seeds
    n_done = len(done)
    t0 = time.time()

    for dataset in args.datasets:
        raw = LOADERS[dataset]()
        d_in = raw["X"].shape[1]
        arch = [d_in, 64, 64, 64, 1]
        # canonical split (deterministic, identical to paper protocol with seed 0)
        full = normalise_data(raw["X"], raw["y"], seed=0)

        for fraction in args.fractions:
            for method in args.methods:
                for seed in range(args.seeds):
                    key = (dataset, method, fraction, seed)
                    if key in done:
                        continue
                    sub = subsample_train(full, fraction, seed)
                    n_train = sub["x_train"].shape[0]
                    net = build_net(method, dataset, arch, seed)
                    res = train(net, sub, args.epochs, args.lr, args.device)

                    rec = {"benchmark": dataset, "method": method,
                           "fraction": fraction, "seed": seed,
                           "n_train": n_train, "arch": arch,
                           "best_test_mse": res["best_test_mse"],
                           "best_epoch": res["best_epoch"]}
                    records.append(rec)
                    n_done += 1

                    elapsed = time.time() - t0
                    new_runs = max(1, n_done - len(done))
                    eta = elapsed / new_runs * max(0, total - n_done)
                    print(f"  [{n_done}/{total}] {dataset:8s} {method:10s} "
                          f"f={fraction:.2f} s={seed:2d} n={n_train:4d}  "
                          f"test_mse={rec['best_test_mse']:.5f}  eta {eta/60:.1f}m")

                    if n_done % 5 == 0:
                        out_path.write_text(json.dumps(records, indent=1))

    out_path.write_text(json.dumps(records, indent=1))
    print(f"\nwrote {len(records)} records to {out_path}  "
          f"({(time.time() - t0)/60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
