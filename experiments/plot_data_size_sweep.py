#!/usr/bin/env python3
"""plot_data_size_sweep.py — Plot test MSE vs train fraction for {TI, He, Ortho}.

Two outputs:
  data_size_sweep.png       — test MSE vs train fraction (median, IQR band)
  data_size_sweep_logy.png  — same, log y
  data_efficiency.png       — He train fraction needed to match TI@frac (per dataset)

Reads experiments/results/data_size_sweep.json (output of
run_data_size_sweep.py).

Usage:
    python experiments/plot_data_size_sweep.py
    python experiments/plot_data_size_sweep.py --out figures/data_size.png
"""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COLORS = {"theory": "#1f77b4", "he": "#d62728", "orthogonal": "#2ca02c"}
LABELS = {"theory": "Theory-Init", "he": "He", "orthogonal": "Orthogonal"}
ORDER = ["theory", "he", "orthogonal"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    REPO = Path(__file__).resolve().parent.parent
    p.add_argument("--in", dest="inp",
                   default=str(REPO / "experiments" / "results" / "data_size_sweep.json"))
    p.add_argument("--out",
                   default=str(REPO / "experiments" / "results" / "data_size_sweep.png"))
    p.add_argument("--logy", action="store_true", help="log-scale y axis")
    args = p.parse_args()

    recs = json.loads(Path(args.inp).read_text())
    agg = defaultdict(list)
    for r in recs:
        agg[(r["benchmark"], r["method"], r["fraction"])].append(r["best_test_mse"])

    datasets = sorted({k[0] for k in agg})
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.6 * len(datasets), 4),
                              sharey=False)
    if len(datasets) == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        for method in ORDER:
            pairs = sorted([(f, agg[(ds, method, f)]) for (b, m, f) in agg.keys()
                            if b == ds and m == method])
            if not pairs:
                continue
            xs = np.array([p_[0] for p_ in pairs])
            ys = np.array([statistics.median(p_[1]) for p_ in pairs])
            lo = np.array([np.percentile(p_[1], 25) for p_ in pairs])
            hi = np.array([np.percentile(p_[1], 75) for p_ in pairs])
            ax.plot(xs, ys, marker="o", lw=2, color=COLORS[method], label=LABELS[method])
            ax.fill_between(xs, lo, hi, color=COLORS[method], alpha=0.18, linewidth=0)
        ax.set_title(ds.capitalize(), fontsize=12)
        ax.set_xlabel("train fraction")
        ax.set_ylabel("median test MSE")
        if args.logy:
            ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc="upper right")

    fig.suptitle("Test MSE vs train fraction (median over 20 seeds, IQR band)",
                  fontsize=12, y=1.02)
    fig.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"wrote {out_path}")
    if not args.logy:
        for ax in axes:
            ax.set_yscale("log")
        out_log = out_path.with_name(out_path.stem + "_logy" + out_path.suffix)
        fig.savefig(out_log, dpi=150, bbox_inches="tight")
        print(f"wrote {out_log}")

    # ===== data-efficiency curve =====
    fig2, ax2 = plt.subplots(1, 1, figsize=(5.5, 4))
    he_fracs = [0.10, 0.25, 0.50, 0.75, 1.00]
    ti_fracs = he_fracs
    for ds in datasets:
        he_meds_log = [np.log(np.median(agg[(ds, "he", f)])) for f in he_fracs]
        eff = []
        for tif in ti_fracs:
            target = np.log(np.median(agg[(ds, "theory", tif)]))
            if target <= he_meds_log[-1]:
                eff.append(np.nan); continue
            if target >= he_meds_log[0]:
                eff.append(he_fracs[0] / tif); continue
            for i in range(len(he_meds_log) - 1):
                if he_meds_log[i] >= target >= he_meds_log[i + 1]:
                    t = (he_meds_log[i] - target) / (he_meds_log[i] - he_meds_log[i + 1])
                    f_eq = he_fracs[i] + t * (he_fracs[i + 1] - he_fracs[i])
                    eff.append(f_eq / tif)
                    break
        # mark off-scale "He needs > 100% data" entries
        eff_arr = np.array(eff, dtype=float)
        valid = ~np.isnan(eff_arr)
        ax2.plot(np.array(ti_fracs)[valid], eff_arr[valid],
                  marker="o", lw=2, label=ds.capitalize())
        # off-scale markers
        for i, e in enumerate(eff):
            if np.isnan(e):
                ax2.scatter([ti_fracs[i]], [10.0], marker="^",
                             color=ax2.lines[-1].get_color(), zorder=4)
    ax2.axhline(1.0, color="grey", linestyle="--", linewidth=0.8, alpha=0.7,
                 label="parity (TI = He at same fraction)")
    ax2.set_xlabel("Theory-Init train fraction")
    ax2.set_ylabel("Data-efficiency multiplier (He / TI fraction to match)")
    ax2.set_title("TI gives the largest data-efficiency advantage at low data\n"
                   "(▲ = He would need > 100% to match)")
    ax2.set_yscale("log")
    ax2.grid(True, alpha=0.3, which="both")
    ax2.legend(fontsize=9)
    fig2.tight_layout()
    eff_path = out_path.with_name("data_efficiency.png")
    fig2.savefig(eff_path, dpi=150, bbox_inches="tight")
    print(f"wrote {eff_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
