"""Cross-task speed plot: solve rate vs forward passes (NFE) for every task on one figure.

Shows how much parallel decoding each puzzle tolerates before it breaks (where the confidence-track
curve falls off). Reads several results/sweep_<task>.json files.
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = ["#4C72B0", "#C44E52", "#55A868", "#8172B3", "#CCB974", "#64B5CD", "#E67E22"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", nargs="+", required=True, help="sweep_<task>.json files")
    ap.add_argument("--labels", nargs="+", default=None, help="legend label per sweep (optional)")
    ap.add_argument("--track", default="confidence")
    ap.add_argument("--out", default="../results/fig_tasks.png")
    args = ap.parse_args()

    plt.figure(figsize=(7.5, 4.8))
    for i, path in enumerate(args.sweeps):
        d = json.load(open(path))
        recs = d["tracks"].get(args.track) or next(iter(d["tracks"].values()))
        recs = sorted(recs, key=lambda r: r["nfe"])
        xs = [r["nfe"] for r in recs]
        ys = [r["solve_rate"] for r in recs]
        label = args.labels[i] if args.labels and i < len(args.labels) else d.get("task", path)
        plt.plot(xs, ys, "-o", color=PALETTE[i % len(PALETTE)], lw=2, ms=5, label=label)
    plt.axhline(0.99, ls=":", color="#999", lw=1)
    plt.xlabel("Forward passes (NFE) — lower is faster")
    plt.ylabel("Solve rate")
    plt.title("Parallel decoding across puzzles: solve rate vs speed (6M models)")
    plt.legend(frameon=False, fontsize=9, title="task")
    plt.grid(alpha=0.25)
    plt.xlim(left=0)
    plt.ylim(-0.02, 1.02)
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
