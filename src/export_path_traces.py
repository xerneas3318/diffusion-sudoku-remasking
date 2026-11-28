"""Dump path-planning decoding traces for the web demo.

Runs the path corrector with trace recording and keeps puzzles where it needs at least one repair
round (so the backtrack is visible) and ends on a valid path. Each exported puzzle carries the
graph (edges, start, goal) and the per-round path string + validity, for the graph animation.
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from model_io import load_model_and_tokenizer, DIFFVSAR_ROOT
from tasks import build_batch_generic, check, path_parse_input
from path_corrector import decode_corrector_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model_cfg", default=None)
    ap.add_argument("--test_path", default=os.path.join(DIFFVSAR_ROOT, "data", "path_test.jsonl"))
    ap.add_argument("--cutoff", type=int, default=75)
    ap.add_argument("--scan", type=int, default=200)
    ap.add_argument("--keep", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--out", default="../demo/path_traces.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_model_and_tokenizer(args.ckpt, model_cfg_dir=args.model_cfg, device=device)
    vs = model.vocab_size
    rows = [json.loads(l) for l in open(args.test_path)][:args.scan]

    exported = []
    for r in rows:
        if len(exported) >= args.keep:
            break
        inp, gold = r["input"], r["output"]
        x, sm, _ = build_batch_generic([inp], tok, args.cutoff, device)
        out = decode_corrector_path(model, x, sm, [inp], tok, max_rounds=args.rounds,
                                    vocab_size=vs, record_trace=True)
        steps = out["traces"][0]
        solved = check("path", out["preds"][0], gold)
        had_repair = any(not s["valid"] for s in steps[:-1]) and len(steps) > 1
        if not (solved and had_repair):
            continue
        adj, start, goal = path_parse_input(inp)
        edges_part = inp.rsplit('-', 1)[0]
        edges = [e.split(',') for e in edges_part.split('/')]
        nodes = sorted({n for e in edges for n in e}, key=lambda z: int(z))
        exported.append({
            "edges": edges, "nodes": nodes, "start": start, "goal": goal,
            "solution": gold, "nfe": out["nfe_used"][0], "solved": bool(solved),
            "steps": steps,
        })

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"puzzles": exported}, f)
    print(f"exported {len(exported)} path puzzles -> {args.out}")


if __name__ == "__main__":
    main()
