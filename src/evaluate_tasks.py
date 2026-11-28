"""Cross-task speed sweep: solve rate vs forward passes (NFE) for path / countdown / 3-SAT.

Same idea as evaluate.py (Sudoku) but task-agnostic: the generic scheduled decoder + the per-task
correctness check. Answers "how much can each puzzle be parallel-decoded before it breaks?".

  python evaluate_tasks.py --task path --ckpt <dir> --cutoff 75 --n 500 \
      --T 1,2,3,4,5,6,8,10,20 --tracks confidence,remdm --out ../results/sweep_path.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from model_io import load_model_and_tokenizer, DIFFVSAR_ROOT
from tasks import build_batch_generic, check
from generic_decode import decode_strings
from path_corrector import decode_corrector_path

CUTOFF = {"path": 75, "cd3": 37, "cd4": 64, "cd5": 74,
          "3sat5": 258, "3sat7": 285, "3sat9": 325}


def load_jsonl(path, n):
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            if n is not None and i >= n:
                break
            rows.append(json.loads(line))
    return rows


def evaluate_task(task, ckpt, cutoff, n, batch, T_list, tracks, test_path, model_cfg=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_model_and_tokenizer(ckpt, model_cfg_dir=model_cfg, device=device)
    vs = model.vocab_size
    rows = load_jsonl(test_path, n)
    inputs = [r["input"] for r in rows]
    golds = [r["output"] for r in rows]

    results = {"task": task, "ckpt": ckpt, "n": len(rows), "tracks": {}}
    for track in tracks:
        results["tracks"][track] = []
        for T in T_list:
            t0 = time.time()
            correct = 0
            nfe_used_all = []
            for i in range(0, len(inputs), batch):
                ib, gb = inputs[i:i + batch], golds[i:i + batch]
                x, sm, _ = build_batch_generic(ib, tok, cutoff, device)
                if track == "corrector" and task.startswith("path"):
                    out = decode_corrector_path(model, x, sm, ib, tok, max_rounds=T - 1,
                                                vocab_size=vs)
                    preds = out["preds"]
                    nfe_used_all.extend(out["nfe_used"])
                else:
                    preds = decode_strings(model, x, sm, T, tok, track=track, vocab_size=vs)
                for p, g in zip(preds, gb):
                    if check(task, p, g):
                        correct += 1
            mean_nfe = (sum(nfe_used_all) / len(nfe_used_all)) if nfe_used_all else T
            rec = {"T": T, "nfe": T, "mean_nfe": round(mean_nfe, 2),
                   "solve_rate": correct / len(rows), "sec": round(time.time() - t0, 1)}
            results["tracks"][track].append(rec)
            extra = f" meanNFE={rec['mean_nfe']:>4}" if track == "corrector" else ""
            print(f"[{task}/{track:>10}] T={T:>3}{extra}  solve={rec['solve_rate']:.3f}  ({rec['sec']}s)")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cutoff", type=int, default=None)
    ap.add_argument("--test_path", default=None)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--T", default="1,2,3,4,5,6,8,10,20")
    ap.add_argument("--tracks", default="confidence,remdm")
    ap.add_argument("--model_cfg", default=None, help="config/tokenizer dir (for bare checkpoints)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cutoff = args.cutoff or CUTOFF[args.task]
    test_path = args.test_path or os.path.join(DIFFVSAR_ROOT, "data", f"{args.task}_test.jsonl")
    out = args.out or f"../results/sweep_{args.task}.json"
    T_list = [int(x) for x in args.T.split(",")]
    tracks = args.tracks.split(",")

    res = evaluate_task(args.task, args.ckpt, cutoff, args.n, args.batch, T_list, tracks, test_path,
                        model_cfg=args.model_cfg)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
