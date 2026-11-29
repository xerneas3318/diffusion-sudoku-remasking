"""Plot the speed-metric sweep: solve-rate vs forward passes (NFE), and clashes vs NFE.

For scheduled tracks the x-axis is T (== NFE). For the corrector the honest cost is the mean
number of forward passes actually used (early-stop when clash-free), so we plot solve-rate against
mean_nfe. The headline figure shows the corrector reaching high accuracy in far fewer passes in the
aggressive-parallelism regime, then plateauing.
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"confidence": "#4C72B0", "corrector": "#C44E52", "remdm": "#55A868",
          "rule": "#8172B3", "corrector_plain": "#DD8452"}
LABEL = {"confidence": "Confidence schedule (baseline)",
         "corrector": "Rule-guided clash repair",
         "remdm": "ReMDM stochastic remask",
         "rule": "Rule (scheduled)",
         "corrector_plain": "Clash repair, no escalation (ablation)"}


def xcost(track, rec):
    return rec["mean_nfe"] if track in ("corrector", "corrector_plain") else rec["nfe"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--out_prefix", default="../results/fig")
    ap.add_argument("--model", default="6M", help="model label for the title")
    args = ap.parse_args()
    data = json.load(open(args.sweep))
    tracks = data["tracks"]

    # Figure 1: solve-rate vs NFE (the Pareto frontier)
    plt.figure(figsize=(7, 4.5))
    for tr, recs in tracks.items():
        xs = [xcost(tr, r) for r in recs]
        ys = [r["solve_rate"] for r in recs]
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        xs = [xs[i] for i in order]; ys = [ys[i] for i in order]
        plt.plot(xs, ys, "-o", color=COLORS.get(tr, "#777"), label=LABEL.get(tr, tr), lw=2, ms=5)
    plt.axhline(0.99, ls=":", color="#999", lw=1)
    plt.xlabel("Forward passes (NFE) — lower is faster")
    plt.ylabel("Exact solve rate")
    plt.title(f"Sudoku: solve rate vs decoding speed ({args.model} diffusion model)")
    plt.legend(frameon=False, fontsize=9)
    plt.grid(alpha=0.25)
    plt.xlim(left=0)
    plt.tight_layout()
    plt.savefig(f"{args.out_prefix}_pareto.png", dpi=150)

    # Figure 2: mean final clashes vs NFE
    plt.figure(figsize=(7, 4.5))
    for tr, recs in tracks.items():
        xs = [xcost(tr, r) for r in recs]
        ys = [r["mean_clashes"] for r in recs]
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        xs = [xs[i] for i in order]; ys = [ys[i] for i in order]
        plt.plot(xs, ys, "-o", color=COLORS.get(tr, "#777"), label=LABEL.get(tr, tr), lw=2, ms=5)
    plt.xlabel("Forward passes (NFE)")
    plt.ylabel("Mean violating cells in final grid")
    plt.title(f"Sudoku: residual violations vs decoding speed ({args.model} model)")
    plt.legend(frameon=False, fontsize=9)
    plt.grid(alpha=0.25)
    plt.xlim(left=0)
    plt.tight_layout()
    plt.savefig(f"{args.out_prefix}_clashes.png", dpi=150)
    print(f"wrote {args.out_prefix}_pareto.png and {args.out_prefix}_clashes.png")


if __name__ == "__main__":
    main()
