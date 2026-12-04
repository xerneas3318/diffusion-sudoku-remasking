"""Checker-free correction: the model finds its own mistakes.

No Sudoku rules are used while decoding. After filling the board, we hide each filled cell one at a
time (all hidden copies go through the model as one batched pass) and ask the model to re-predict it
from everything else. A cell whose re-prediction disagrees with the board is flagged as wrong by the
model itself. Flagged cells are re-masked and re-predicted together; repeat until the model agrees
with every cell or the round budget runs out. The solution is only used afterwards, for scoring.

Cost per repair round: one batched self-check pass + one refill pass.
"""
from __future__ import annotations

import argparse, json, os, time

import torch

from data import load_sudoku_csv, solution_grid, build_batch
from model_io import load_model_and_tokenizer, forward_logits, DIFFVSAR_ROOT
from sudoku_utils import MASK_ID, ID_OFFSET, ids_to_grid, matches, clash_mask_torch
from decoding import decode, decode_corrector


def _predict(model, xt, vs):
    s = torch.log_softmax(forward_logits(model, xt).float(), -1)
    s[:, :, vs:] = -1000.0
    return s


@torch.no_grad()
def decode_selfcheck(model, x, src_mask, cell_positions, quizzes, max_rounds, vs, sols=None,
                     flag_rule="disagree", diag=None):
    dev = x.device
    B = x.size(0)
    maskable = ~src_mask.bool()
    xt = x.masked_fill(maskable, MASK_ID)
    s = _predict(model, xt, vs)
    board = xt.masked_scatter(maskable, s.max(-1)[1][maskable])        # one-shot fill
    blank = torch.tensor([[c == "0" for c in q] for q in quizzes], device=dev)  # [B,81] cells to check
    active = torch.ones(B, dtype=torch.bool, device=dev)
    nfe = torch.ones(B, dtype=torch.long, device=dev)
    for rnd in range(max_rounds):
        idx = active.nonzero().squeeze(1)
        if idx.numel() == 0:
            break
        # --- self-check pass: hide each blank cell of each active board, one copy per cell ---
        rows, cells = blank[idx].nonzero(as_tuple=True)             # rows index into idx
        probe = board[idx][rows].clone()
        pos = cell_positions[cells]
        probe[torch.arange(len(rows), device=dev), pos] = MASK_ID
        ps = _predict(model, probe, vs)[torch.arange(len(rows), device=dev), pos]   # [N, V]
        cur = board[idx][rows, pos]
        if flag_rule == "disagree":
            bad = ps.argmax(-1) != cur
        else:  # low probability of own answer
            bad = ps.gather(1, cur[:, None]).squeeze(1).exp() < float(flag_rule)
        flags = torch.zeros(len(idx), 81, dtype=torch.bool, device=dev)
        flags[rows[bad], cells[bad]] = True
        nfe[idx] += 1
        if diag is not None and rnd == 0 and sols is not None:
            g = (board[idx][:, cell_positions] - ID_OFFSET)
            truth = torch.stack([torch.tensor(sols[i].reshape(-1), device=dev) for i in idx.tolist()])
            wrong = (g != truth) & blank[idx]
            clash = clash_mask_torch(g.clamp(0, 9)) & blank[idx]
            diag["flagged"] += int(flags.sum()); diag["wrong"] += int(wrong.sum())
            diag["hit"] += int((flags & wrong).sum()); diag["clash"] += int(clash.sum())
            diag["clash_hit"] += int((flags & clash).sum())
            diag["wrong_noclash"] += int((wrong & ~clash).sum())
            diag["wrong_noclash_hit"] += int((flags & wrong & ~clash).sum())
        done = ~flags.any(1)
        active[idx[done]] = False
        fix = idx[~done]
        if fix.numel() == 0:
            break
        # --- refill pass: re-mask the flagged cells, re-predict them jointly ---
        rem = torch.zeros(len(fix), board.size(1), dtype=torch.bool, device=dev)
        rem[:, cell_positions] = flags[~done]
        xf = board[fix].masked_fill(rem, MASK_ID)
        sf = _predict(model, xf, vs)
        board[fix] = xf.masked_scatter(rem, sf.max(-1)[1][rem])
        nfe[fix] += 1
    grids = [ids_to_grid(board[b, cell_positions].tolist()) for b in range(B)]
    return grids, nfe.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(DIFFVSAR_ROOT, "output", "sudoku", "full"))
    ap.add_argument("--test_csv", default=os.path.join(DIFFVSAR_ROOT, "data", "sudoku_test.csv"))
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--rounds", default="1,2,3,4,6")
    ap.add_argument("--flag", default="disagree")
    ap.add_argument("--out", default="../results/selfcheck.json")
    a = ap.parse_args()
    model, tok = load_model_and_tokenizer(a.ckpt, device="cuda")
    vs = model.vocab_size
    P = load_sudoku_csv(a.test_csv, n=a.n)
    res = {"flag": a.flag, "n": len(P), "rows": []}
    for R in [int(r) for r in a.rounds.split(",")]:
        solved, nfes, diag, t0 = 0, [], dict.fromkeys(
            ["flagged", "wrong", "hit", "clash", "clash_hit", "wrong_noclash", "wrong_noclash_hit"], 0), time.time()
        for i in range(0, len(P), a.batch):
            ch = P[i:i + a.batch]
            x, sm, cp = build_batch([q for q, _ in ch], tok, "cuda")
            sols = [solution_grid(s) for _, s in ch]
            grids, nfe = decode_selfcheck(model, x, sm, cp, [q for q, _ in ch], R, vs, sols, a.flag, diag)
            solved += sum(matches(g, s) for g, s in zip(grids, sols)); nfes += nfe
        row = {"rounds": R, "solve_rate": solved / len(P), "mean_nfe": round(sum(nfes) / len(nfes), 2),
               "sec": round(time.time() - t0, 1), "first_check": diag}
        res["rows"].append(row)
        print(json.dumps(row))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
