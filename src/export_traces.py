"""Dump per-puzzle decoding traces to JSON for the static web demo.

For each selected puzzle we record the step-by-step grid state for the baseline (confidence
schedule) and the corrector (aggressive commit + clash repair), so the demo can replay both side
by side and show clashes appearing then being fixed. We prefer puzzles whose first parallel commit
actually clashes (so the repair is visible) and that the corrector ultimately solves.
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from data import load_sudoku_csv, solution_grid, build_batch
from decoding import decode, decode_corrector
from model_io import load_model_and_tokenizer, DIFFVSAR_ROOT
from sudoku_utils import matches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test_csv", default=os.path.join(DIFFVSAR_ROOT, "data", "sudoku_test.csv"))
    ap.add_argument("--scan", type=int, default=60, help="how many test puzzles to scan")
    ap.add_argument("--keep", type=int, default=8, help="how many interesting puzzles to export")
    ap.add_argument("--baseline_T", type=int, default=4)
    ap.add_argument("--corrector_rounds", type=int, default=8)
    ap.add_argument("--out", default="../demo/traces.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_model_and_tokenizer(args.ckpt, device=device)
    vs = model.vocab_size
    puzzles = load_sudoku_csv(args.test_csv, n=args.scan)

    exported = []
    for quiz, sol in puzzles:
        if len(exported) >= args.keep:
            break
        sol_grid = solution_grid(sol)
        x, sm, cp = build_batch([quiz], tok, device)

        base = decode(model, x, sm, args.baseline_T, cp, track="confidence",
                      record_trace=True, vocab_size=vs)
        corr = decode_corrector(model, x, sm, cp, max_rounds=args.corrector_rounds,
                                record_trace=True, vocab_size=vs, escalate_after=2)

        # keep puzzles where the corrector sees an initial clash and then solves it (good visual)
        first_clash = corr["clash_curves"][0][0] if corr["clash_curves"][0] else 0
        corr_solved = matches(corr["grids"][0], sol_grid)
        if first_clash == 0 or not corr_solved:
            continue

        exported.append({
            "puzzle": quiz,
            "solution": sol,
            "tracks": {
                "baseline": {
                    "label": "Confidence schedule (baseline)",
                    "nfe": args.baseline_T,
                    "solved": bool(matches(base["grids"][0], sol_grid)),
                    "steps": base["traces"][0],
                },
                "corrector": {
                    "label": "Rule-guided clash repair",
                    "nfe": corr["nfe_used"][0],
                    "solved": bool(corr_solved),
                    "steps": corr["traces"][0],
                },
            },
        })

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"puzzles": exported}, f)
    print(f"exported {len(exported)} puzzles -> {args.out}")


if __name__ == "__main__":
    main()
