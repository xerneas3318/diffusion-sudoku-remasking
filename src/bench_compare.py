"""Three-way benchmark on the local GPU: baseline vs rule-checker corrector vs self-correcting model.

  baseline   original model, confidence schedule, 6 passes             (src/decoding.py: decode)
  rule       original model, fill all + Sudoku-rule clash repair         (decode_corrector)
  self       self-correcting model (train_selfcorrect.py), NO rules: fill, then feed the board back in
             and accept the model's own corrections; stop when a pass changes nothing, or when the
             model is at least --tau confident in every cell (so a confident board skips the
             confirmation pass).

Every forward pass is followed by torch.cuda.synchronize() and timestamped. Clash marks in the race
traces are computed after the fact for display only; the self-correcting decoder never sees them.
"""
from __future__ import annotations

import argparse, json, os, statistics, time

import torch

import decoding
from data import load_sudoku_csv, solution_grid, build_batch
from model_io import load_model_and_tokenizer, DIFFVSAR_ROOT, forward_logits as _fwd
from sudoku_utils import MASK_ID, ID_OFFSET, ids_to_grid, matches, clash_mask_torch

STAMPS: list[float] = []
CELLS = slice(82, 163)


def fwd(model, xt, attention_mask=None):
    out = _fwd(model, xt, attention_mask)
    torch.cuda.synchronize()
    STAMPS.append(time.perf_counter())
    return out


decoding.forward_logits = fwd


@torch.no_grad()
def decode_self(model, x, sm, vs, max_passes, tau, trace=False):
    span = ~sm.bool()
    B = x.size(0)
    board = x.masked_fill(span, MASK_ID)
    lg = fwd(model, board).float(); lg[:, :, vs:] = -1e4
    conf, pred = torch.softmax(lg, -1).max(-1)
    board = board.masked_scatter(span, pred[span])
    cmin = conf.masked_fill(~span, 1.0).min(1)[0]
    passes = torch.ones(B, dtype=torch.long, device=x.device)
    active = cmin < tau
    steps = [[] for _ in range(B)] if trace else None

    def rec(idx_list, prev=None):
        if not trace:
            return
        g = (board[:, CELLS] - ID_OFFSET).clamp(0, 9)
        cl = clash_mask_torch(g)
        for b in idx_list:
            gs = "".join(str(int(v)) for v in g[b].tolist())
            ch = "0" * 81 if prev is None else "".join(
                "1" if gs[i] != prev[b][i] else "0" for i in range(81))
            steps[b].append({"g": gs, "c": "1" * 81, "x": "".join(str(int(v)) for v in cl[b].int().tolist()),
                             "f": ch})

    rec(range(B))
    for _ in range(max_passes - 1):
        idx = active.nonzero().squeeze(1)
        if idx.numel() == 0:
            break
        prev = {b: steps[b][-1]["g"] for b in idx.tolist()} if trace else None
        b_ = board[idx]
        lg = fwd(model, b_).float(); lg[:, :, vs:] = -1e4
        conf, pred = torch.softmax(lg, -1).max(-1)
        new = b_.masked_scatter(span[idx], pred[span[idx]])
        changed = (new != b_).any(1)
        cmin = conf.masked_fill(~span[idx], 1.0).min(1)[0]
        board[idx] = new
        passes[idx] += 1
        active[idx[(~changed) | (cmin >= tau)]] = False
        rec(idx.tolist(), prev)
    grids = [ids_to_grid(board[b, CELLS].tolist()) for b in range(B)]
    return {"grids": grids, "passes": passes.tolist(), "traces": steps}


def run(method, models, x, sm, cp, a, trace=False):
    if method == "baseline":
        o = decoding.decode(models["orig"], x, sm, a.baseline_T, cp, track="confidence",
                            record_trace=trace, vocab_size=a.vs)
        return o["grids"], [a.baseline_T] * x.size(0), o.get("traces")
    if method == "rule":
        o = decoding.decode_corrector(models["orig"], x, sm, cp, max_rounds=7, record_trace=trace,
                                      vocab_size=a.vs, escalate_after=2)
        return o["grids"], o["nfe_used"], o.get("traces")
    o = decode_self(models["self"], x, sm, a.vs, a.self_max, a.tau, trace)
    return o["grids"], o["passes"], o["traces"]


def timed(method, models, x, sm, cp, a, trace=False):
    STAMPS.clear(); torch.cuda.synchronize(); t0 = time.perf_counter()
    out = run(method, models, x, sm, cp, a, trace)
    torch.cuda.synchronize(); t1 = time.perf_counter()
    return out, (t1 - t0) * 1e3, [(s - t0) * 1e3 for s in STAMPS]


def to_steps(method, tr):
    """Normalise traces to {g, c, x, f} strings."""
    if method == "self":
        return tr
    out, prev = [], None
    for s in tr:
        g = s["grid"]; c = "".join(map(str, s["committed"]))
        f = "0" * 81 if prev is None else "".join(
            "1" if c[i] == "1" and (prev["c"][i] != "1" or prev["g"][i] != g[i]) else "0" for i in range(81))
        st = {"g": g, "c": c, "x": "".join(map(str, s["clash"])), "f": f}
        out.append(st); prev = st
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default=os.path.join(DIFFVSAR_ROOT, "output", "sudoku", "full"))
    ap.add_argument("--self_ckpt", default=os.path.join(DIFFVSAR_ROOT, "output", "sudoku_selfcorrect_step5000"))
    ap.add_argument("--test_csv", default=os.path.join(DIFFVSAR_ROOT, "data", "sudoku_test.csv"))
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--baseline_T", type=int, default=6)
    ap.add_argument("--self_max", type=int, default=6)
    ap.add_argument("--tau", type=float, default=2.0, help=">1 disables the confidence stop")
    ap.add_argument("--sweep_tau", default="")
    ap.add_argument("--race", type=int, default=8)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--accuracy_only", action="store_true")
    ap.add_argument("--out", default="../demo/compare.json")
    a = ap.parse_args()

    orig, tok = load_model_and_tokenizer(a.orig, device="cuda")
    selfm, _ = load_model_and_tokenizer(a.self_ckpt, device="cuda")
    models = {"orig": orig, "self": selfm}
    a.vs = orig.vocab_size
    P = load_sudoku_csv(a.test_csv, n=a.n)
    sols = [solution_grid(s) for _, s in P]

    if a.sweep_tau:
        for tau in [float(t) for t in a.sweep_tau.split(",")]:
            a.tau = tau; solved = 0; ps = []
            for i in range(0, len(P), a.batch):
                ch = P[i:i + a.batch]
                x, sm, cp = build_batch([q for q, _ in ch], tok, "cuda")
                g, p, _ = run("self", models, x, sm, cp, a)
                solved += sum(matches(gg, s) for gg, s in zip(g, sols[i:i + a.batch])); ps += p
            print(json.dumps({"tau": tau, "solve": solved / len(P), "mean_passes": round(sum(ps) / len(ps), 3),
                              "one_pass": sum(1 for q in ps if q == 1) / len(ps)}), flush=True)
        return

    methods = ("baseline", "rule", "self")
    x, sm, cp = build_batch([P[0][0]], tok, "cuda")
    for _ in range(20):
        for m in methods:
            run(m, models, x, sm, cp, a)

    lat = {m: [] for m in methods}
    for (q, s), sol in zip(P, sols):
        x, sm, cp = build_batch([q], tok, "cuda")
        for m in methods:
            (g, p, _), ms, _ = timed(m, models, x, sm, cp, a)
            lat[m].append({"ms": round(ms, 3), "nfe": p[0], "solved": bool(matches(g[0], sol))})

    race = []
    for idx, ((q, s), sol) in enumerate(zip(P, sols)):
        if len(race) >= a.race:
            break
        x, sm, cp = build_batch([q], tok, "cuda")
        tracks = {}
        for m in methods:
            (g, p, tr), _, _ = timed(m, models, x, sm, cp, a, trace=True)
            reps = sorted((timed(m, models, x, sm, cp, a) for _ in range(a.reps)), key=lambda r: r[1])
            _, total, stamps = reps[len(reps) // 2]
            tracks[m] = {"steps": to_steps(m, tr[0]), "stamps": [round(t, 3) for t in stamps],
                         "ms": round(total, 3), "solved": bool(matches(g[0], sol))}
        first_rule_clash = "1" in tracks["rule"]["steps"][0]["x"]
        self_fixed = len(tracks["self"]["steps"]) > 1 and "1" in tracks["self"]["steps"][1]["f"]
        if not (first_rule_clash and self_fixed and all(t["solved"] for t in tracks.values())):
            continue
        race.append({"idx": idx, "puzzle": q, "solution": s, "t": tracks})

    batch = {}
    chunks = [list(range(i, min(i + a.batch, len(P)))) for i in range(0, len(P), a.batch)]
    for m in methods:
        totals, solved, passes = [], 0, 0
        for r in range(a.reps):
            tot = 0.0
            for ch in chunks:
                x, sm, cp = build_batch([P[i][0] for i in ch], tok, "cuda")
                (g, p, _), ms, st = timed(m, models, x, sm, cp, a)
                tot += ms
                if r == 0:
                    passes += len(st); solved += sum(matches(gg, sols[i]) for gg, i in zip(g, ch))
            totals.append(tot)
        batch[m] = {"ms": round(statistics.median(totals), 1), "batch": a.batch, "passes": passes,
                    "solve_rate": solved / len(P)}

    def summ(rows):
        ms = sorted(r["ms"] for r in rows)
        return {"median_ms": round(statistics.median(ms), 3), "mean_ms": round(statistics.mean(ms), 3),
                "p95_ms": round(ms[int(0.95 * (len(ms) - 1))], 3),
                "mean_nfe": round(statistics.mean(r["nfe"] for r in rows), 3),
                "solve_rate": sum(r["solved"] for r in rows) / len(rows)}

    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "n": len(P),
           "when": time.strftime("%Y-%m-%d %H:%M"), "baseline_T": a.baseline_T, "tau": a.tau,
           "self_ckpt": os.path.basename(a.self_ckpt),
           "lat": {m: summ(lat[m]) for m in methods},
           "latms": {m: [r["ms"] for r in lat[m]] for m in methods},
           "nfes": {m: [r["nfe"] for r in lat[m]] for m in methods},
           "batch": batch, "race": race}
    with open(a.out, "w") as f:
        json.dump(res, f, separators=(",", ":"))
    print(json.dumps({k: res[k] for k in ("lat", "batch")}, indent=1))
    print(f"race puzzles: {len(race)} -> {a.out}")


if __name__ == "__main__":
    main()
