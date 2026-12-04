"""Wall-clock speed benchmark on the local GPU: baseline confidence schedule vs clash-repair corrector.

Uses the repo's decoders unchanged. Times are real (torch.cuda.synchronize around every forward
pass). Produces JSON for demo/speed.html:
  * latency: every test puzzle decoded alone (batch 1), per-puzzle wall-clock ms + NFE + solved
  * race:    a few showcase puzzles with step-by-step grids and the real timestamp of each pass
  * batch:   all puzzles in one batch, total wall-clock (throughput)
"""
from __future__ import annotations

import argparse, json, os, statistics, time

import torch

import decoding
from data import load_sudoku_csv, solution_grid, build_batch
from model_io import load_model_and_tokenizer, DIFFVSAR_ROOT, forward_logits as _fwd
from sudoku_utils import matches

STAMPS: list[float] = []


def timed_forward(model, xt, attention_mask=None):
    out = _fwd(model, xt, attention_mask)
    torch.cuda.synchronize()
    STAMPS.append(time.perf_counter())
    return out


decoding.forward_logits = timed_forward  # record the end time of every forward pass


def run(method, model, x, sm, cp, vs, args, trace=False):
    if method == "baseline":
        return decoding.decode(model, x, sm, args.baseline_T, cp, track="confidence",
                               record_trace=trace, vocab_size=vs)
    return decoding.decode_corrector(model, x, sm, cp, max_rounds=args.corrector_rounds,
                                     record_trace=trace, vocab_size=vs, escalate_after=2)


def timed(method, model, x, sm, cp, vs, args, trace=False):
    STAMPS.clear()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = run(method, model, x, sm, cp, vs, args, trace)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    return out, (t1 - t0) * 1e3, [(s - t0) * 1e3 for s in STAMPS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(DIFFVSAR_ROOT, "output", "sudoku", "full"))
    ap.add_argument("--test_csv", default=os.path.join(DIFFVSAR_ROOT, "data", "sudoku_test.csv"))
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--baseline_T", type=int, default=6)
    ap.add_argument("--corrector_rounds", type=int, default=7)
    ap.add_argument("--race", type=int, default=8)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--out", default="../demo/speed.json")
    args = ap.parse_args()

    model, tok = load_model_and_tokenizer(args.ckpt, device="cuda")
    vs = model.vocab_size
    puzzles = load_sudoku_csv(args.test_csv, n=args.n)
    methods = ("baseline", "corrector")

    # warm up kernels / allocator
    x, sm, cp = build_batch([puzzles[0][0]], tok, "cuda")
    for _ in range(20):
        for m in methods:
            run(m, model, x, sm, cp, vs, args)

    # 1) single-puzzle latency over the whole test set (interleaved so GPU load hits both equally)
    lat = {m: [] for m in methods}
    for quiz, sol in puzzles:
        x, sm, cp = build_batch([quiz], tok, "cuda")
        for m in methods:
            out, ms, _ = timed(m, model, x, sm, cp, vs, args)
            nfe = args.baseline_T if m == "baseline" else out["nfe_used"][0]
            lat[m].append({"ms": round(ms, 3), "nfe": nfe,
                           "solved": bool(matches(out["grids"][0], solution_grid(sol)))})

    # 2) race traces: showcase puzzles where the corrector's first pass clashes and it still solves
    race = []
    for idx, (quiz, sol) in enumerate(puzzles):
        if len(race) >= args.race:
            break
        x, sm, cp = build_batch([quiz], tok, "cuda")
        tracks = {}
        for m in methods:
            out, _, _ = timed(m, model, x, sm, cp, vs, args, trace=True)
            reps = [timed(m, model, x, sm, cp, vs, args) for _ in range(args.reps)]
            reps.sort(key=lambda r: r[1])
            _, total, stamps = reps[len(reps) // 2]   # median run
            tracks[m] = {"steps": out["traces"][0], "stamps_ms": [round(s, 3) for s in stamps],
                         "total_ms": round(total, 3),
                         "solved": bool(matches(out["grids"][0], solution_grid(sol)))}
        first_clash = sum(tracks["corrector"]["steps"][0]["clash"])
        if first_clash == 0 or not tracks["corrector"]["solved"] or not tracks["baseline"]["solved"]:
            continue
        race.append({"idx": idx, "puzzle": quiz, "solution": sol, "tracks": tracks})

    # 3) batched throughput: all puzzles, in chunks of --batch
    batch = {}
    chunks = [puzzles[i:i + args.batch] for i in range(0, len(puzzles), args.batch)]
    for m in methods:
        totals, solved, passes = [], 0, 0
        for r in range(args.reps):
            tot = 0.0
            for ch in chunks:
                x, sm, cp = build_batch([q for q, _ in ch], tok, "cuda")
                out, ms, st = timed(m, model, x, sm, cp, vs, args)
                tot += ms
                if r == 0:
                    passes += len(st)
                    solved += sum(matches(g, solution_grid(s)) for g, (_, s) in zip(out["grids"], ch))
            totals.append(tot)
        batch[m] = {"ms": round(statistics.median(totals), 1), "batch": args.batch,
                    "passes": passes, "solve_rate": solved / len(puzzles)}

    def summ(rows):
        ms = sorted(r["ms"] for r in rows)
        return {"median_ms": round(statistics.median(ms), 3), "mean_ms": round(statistics.mean(ms), 3),
                "p95_ms": round(ms[int(0.95 * (len(ms) - 1))], 3),
                "mean_nfe": round(statistics.mean(r["nfe"] for r in rows), 3),
                "solve_rate": sum(r["solved"] for r in rows) / len(rows)}

    res = {"gpu": torch.cuda.get_device_name(0), "n": len(puzzles), "baseline_T": args.baseline_T,
           "corrector_rounds": args.corrector_rounds, "torch": torch.__version__,
           "when": time.strftime("%Y-%m-%d %H:%M"),
           "latency": {m: summ(lat[m]) for m in methods},
           "latency_ms": {m: [r["ms"] for r in lat[m]] for m in methods},
           "batch": batch, "race": race}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f)
    print(json.dumps({k: res[k] for k in ("gpu", "latency", "batch")}, indent=1))
    print(f"race puzzles: {len(race)} -> {args.out}")


if __name__ == "__main__":
    main()
