"""Speed-metric evaluation: sweep diffusion steps T and compare correction tracks.

For each (track, T) we decode the test puzzles and record:
  - solve_rate   : exact match to the ground-truth solution (the paper's metric)
  - valid_rate   : complete grid with zero row/col/box violations
  - mean_clashes : mean violating cells in the final grid
NFE == T (one forward pass per step), so T is the speed axis. The headline number is NFE@target:
the smallest T reaching >= target solve_rate. Baseline = the ``confidence`` track; a correction
track "wins" if it reaches the target at smaller T (fewer forward passes).

Usage:
  python evaluate.py --ckpt <dir> --n 400 --batch 100 \
      --T 82,40,20,10,7,5,4,3,2,1 --tracks confidence,rule,remdm --out ../results/sweep.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from data import load_sudoku_csv, solution_grid, build_batch
from decoding import decode, decode_corrector
from model_io import load_model_and_tokenizer, DIFFVSAR_ROOT
from sudoku_utils import matches, is_valid_solution, num_clashing_cells

SCHEDULED = {"confidence", "rule", "remdm"}        # fixed t/T schedule (decode)
CORRECTOR = {"corrector", "corrector_plain"}       # aggressive commit + clash repair (decode_corrector)
# "corrector" includes unit-escalation (escape stuck clashes); "corrector_plain" is the ablation.


def evaluate(ckpt, n, batch, T_list, tracks, test_csv, params=None, model_cfg=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_model_and_tokenizer(ckpt, model_cfg_dir=model_cfg, device=device)
    vocab_size = model.vocab_size
    puzzles = load_sudoku_csv(test_csv, n=n)
    quizzes = [q for q, _ in puzzles]
    sols = [solution_grid(s) for _, s in puzzles]

    results = {"ckpt": ckpt, "n": len(puzzles), "tracks": {}}
    for track in tracks:
        results["tracks"][track] = []
        for T in T_list:
            t0 = time.time()
            solved = valid = 0
            clash_total = 0
            nfe_used_all = []
            for i in range(0, len(quizzes), batch):
                qb = quizzes[i:i + batch]
                sb = sols[i:i + batch]
                x, sm, cell_pos = build_batch(qb, tok, device)
                if track in CORRECTOR:
                    out = decode_corrector(model, x, sm, cell_pos, max_rounds=T - 1,
                                           vocab_size=vocab_size,
                                           escalate_after=None if track == "corrector_plain" else 2)
                    nfe_used_all.extend(out["nfe_used"])
                else:
                    out = decode(model, x, sm, T, cell_pos, track=track,
                                 params=params or {}, vocab_size=vocab_size)
                for grid, sol in zip(out["grids"], sb):
                    if matches(grid, sol):
                        solved += 1
                    if is_valid_solution(grid):
                        valid += 1
                    clash_total += num_clashing_cells(grid)
            dt = time.time() - t0
            mean_nfe = (sum(nfe_used_all) / len(nfe_used_all)) if nfe_used_all else T
            rec = {
                "T": T, "nfe": T, "mean_nfe": round(mean_nfe, 2),
                "solve_rate": solved / len(quizzes),
                "valid_rate": valid / len(quizzes),
                "mean_clashes": clash_total / len(quizzes),
                "sec": round(dt, 1),
            }
            results["tracks"][track].append(rec)
            extra = f" meanNFE={rec['mean_nfe']:>4}" if track in CORRECTOR else ""
            print(f"[{track:>10}] budget={T:>3} NFE<={T:>3}{extra}  solve={rec['solve_rate']:.3f}  "
                  f"valid={rec['valid_rate']:.3f}  clashes={rec['mean_clashes']:.2f}  ({dt:.1f}s)")
    return results


def nfe_at_target(track_recs, target=0.99, key="solve_rate"):
    """Smallest T (== NFE) that reaches >= target. None if never reached."""
    ok = [r for r in track_recs if r[key] >= target]
    return min(r["T"] for r in ok) if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test_csv", default=os.path.join(DIFFVSAR_ROOT, "data", "sudoku_test.csv"))
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--T", default="82,40,20,10,7,5,4,3,2,1")
    ap.add_argument("--tracks", default="confidence,rule,remdm")
    ap.add_argument("--model_cfg", default=None, help="config/tokenizer dir (for bare checkpoints)")
    ap.add_argument("--out", default="../results/sweep.json")
    args = ap.parse_args()

    T_list = [int(x) for x in args.T.split(",")]
    tracks = args.tracks.split(",")
    res = evaluate(args.ckpt, args.n, args.batch, T_list, tracks, args.test_csv,
                   model_cfg=args.model_cfg)

    print("\n=== NFE@target (smaller = faster) ===")
    summary = {}
    for target in (0.99, 0.95, 0.90):
        summary[str(target)] = {}
        line = [f"target={target:.2f}:"]
        base = nfe_at_target(res["tracks"].get("confidence", []), target)
        for track in tracks:
            v = nfe_at_target(res["tracks"][track], target)
            summary[str(target)][track] = v
            sp = f" ({base/v:.2f}x)" if (v and base) else ""
            line.append(f"{track}={v}{sp}")
        print("  ".join(line))
    res["nfe_at_target"] = summary

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
