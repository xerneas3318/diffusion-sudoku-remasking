"""Fine-tune the Sudoku MDM to find and fix its own mistakes, with no rule checker.

Standard MDM training only scores masked cells, so the model never learns to judge a digit that is
already on the board. Here every training board also contains wrong digits:
  * self-generated: the model's own one-shot fill from an all-masked board (realistic errors), or
  * random: a fraction of cells replaced with a wrong digit.
A random fraction of cells is then masked on top. The loss is cross-entropy against the true
solution at EVERY solution cell (masked, wrong and correct), so one forward pass learns to fill
blanks, keep correct digits and overwrite wrong ones.

Decoding (decode_selfcorrect): fill from all-masked, then feed the board back in and replace every
cell with the model's prediction; stop when a pass changes nothing. No Sudoku rules anywhere; the
solution is used only for scoring.
"""
from __future__ import annotations

import argparse, csv, json, math, os, random, shutil, time

import torch
import torch.nn.functional as F

from data import load_sudoku_csv, solution_grid, build_batch
from model_io import load_model_and_tokenizer, forward_logits, DIFFVSAR_ROOT
from sudoku_utils import MASK_ID, ID_OFFSET, ids_to_grid, matches

SPAN = slice(82, 164)          # 81 solution cells + EOS
CELLS = slice(82, 163)


def forward_train(model, xt):
    """Same as model_io.forward_logits (incl. the +1 position shift) but with gradients."""
    t = torch.zeros(xt.size(0), device=xt.device, dtype=torch.long)
    lg = model(xt, t, attention_mask=torch.ones_like(xt))
    return torch.cat([lg[:, 0:1], lg[:, :-1]], dim=1)


def load_train(path):
    with open(path) as f:
        return [(r["quizzes"].strip(), r["solutions"].strip()) for r in csv.DictReader(f)]


def make_batch(rows, tok, dev):
    x, sm, _ = build_batch([q for q, _ in rows], tok, dev)
    y = x.clone()
    y[:, CELLS] = torch.tensor([[int(c) + ID_OFFSET for c in s] for _, s in rows], device=dev)
    return x, sm, y


def logits_of(model, xt, vs):
    lg = forward_logits(model, xt).float()
    lg[:, :, vs:] = -1e4
    return lg


@torch.no_grad()
def decode_selfcorrect(model, x, src_mask, vs, max_passes):
    """Returns final boards [B,164] and passes used per board (fill + correction passes)."""
    span = ~src_mask.bool()
    board = x.masked_fill(span, MASK_ID)
    board = board.masked_scatter(span, logits_of(model, board, vs).argmax(-1)[span])
    passes = torch.ones(x.size(0), dtype=torch.long, device=x.device)
    active = torch.ones(x.size(0), dtype=torch.bool, device=x.device)
    for _ in range(max_passes - 1):
        idx = active.nonzero().squeeze(1)
        if idx.numel() == 0:
            break
        b = board[idx]
        pred = b.masked_scatter(span[idx], logits_of(model, b, vs).argmax(-1)[span[idx]])
        changed = (pred != b).any(1)
        board[idx] = pred
        passes[idx] += 1
        active[idx[~changed]] = False
    return board, passes, active


def evaluate(model, tok, test, vs, dev, budgets=(1, 2, 3, 4, 6, 8)):
    model.eval()
    out = {}
    for T in budgets:
        solved, ps, unsettled = 0, [], 0
        for i in range(0, len(test), 100):
            ch = test[i:i + 100]
            x, sm, _ = build_batch([q for q, _ in ch], tok, dev)
            board, passes, active = decode_selfcorrect(model, x, sm, vs, T)
            for b, (_, s) in enumerate(ch):
                solved += matches(ids_to_grid(board[b, CELLS].tolist()), solution_grid(s))
            ps += passes.tolist(); unsettled += int(active.sum())
        out[T] = {"solve": round(solved / len(test), 4), "mean_passes": round(sum(ps) / len(ps), 2),
                  "unsettled": unsettled}
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=os.path.join(DIFFVSAR_ROOT, "output", "sudoku", "full"))
    ap.add_argument("--out", default=os.path.join(DIFFVSAR_ROOT, "output", "sudoku_selfcorrect"))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--p_self", type=float, default=0.5, help="fraction of boards built from the model's own fill")
    ap.add_argument("--max_rand_corrupt", type=float, default=0.2)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--n_eval", type=int, default=500)
    a = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(0); random.seed(0)
    model, tok = load_model_and_tokenizer(a.init, device=dev)
    vs = model.vocab_size
    os.makedirs(a.out, exist_ok=True)
    for f in ("config.json", "tokenizer_config.json"):
        shutil.copy(os.path.join(a.init, f), a.out)
    train = load_train(os.path.join(DIFFVSAR_ROOT, "data", "sudoku_train.csv"))
    test = load_sudoku_csv(os.path.join(DIFFVSAR_ROOT, "data", "sudoku_test.csv"), n=a.n_eval)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    scaler = torch.cuda.amp.GradScaler()
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")

    ev = evaluate(model, tok, test, vs, dev)
    print(json.dumps({"step": 0, "eval": ev}), flush=True); log.write(json.dumps({"step": 0, "eval": ev}) + "\n")
    best = -1
    model.train()
    t0, stats = time.time(), {"loss": 0.0, "wrong": 0, "fixed": 0, "right": 0, "broke": 0, "n": 0}
    for step in range(1, a.steps + 1):
        for _ in range(a.accum):
            x, sm, y = make_batch(random.sample(train, a.bs), tok, dev)
            B = x.size(0)
            span = ~sm.bool()
            board = y.clone()
            # self-generated errors: the model's own one-shot fill
            use_self = torch.rand(B, device=dev) < a.p_self
            if use_self.any():
                model.eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    xm = x[use_self].masked_fill(span[use_self], MASK_ID)
                    fill = logits_of(model, xm, vs).argmax(-1)
                model.train()
                bs_ = board[use_self]
                bs_[span[use_self]] = fill[span[use_self]]
                board[use_self] = bs_
            # random wrong digits on the remaining boards
            rnd = ~use_self
            frac = torch.rand(B, 1, device=dev) * a.max_rand_corrupt
            cell = torch.zeros_like(span); cell[:, CELLS] = True
            corrupt = cell & rnd[:, None] & (torch.rand(board.shape, device=dev) < frac)
            wrong_digit = (y - ID_OFFSET - 1 + torch.randint(1, 9, y.shape, device=dev)) % 9 + 1 + ID_OFFSET
            board = torch.where(corrupt, wrong_digit, board)
            # mask a random fraction on top (standard MDM noise)
            r = torch.rand(B, 1, device=dev)
            mask = span & (torch.rand(board.shape, device=dev) < r)
            xt = board.masked_fill(mask, MASK_ID)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = forward_train(model, xt)
            lg = lg.float(); lg[:, :, vs:] = -1e4
            loss = F.cross_entropy(lg[span], y[span])
            scaler.scale(loss / a.accum).backward()
            with torch.no_grad():
                vis = span & ~mask
                pred = lg.argmax(-1)
                w = vis & (xt != y); ok = vis & (xt == y)
                stats["wrong"] += int(w.sum()); stats["fixed"] += int((w & (pred == y)).sum())
                stats["right"] += int(ok.sum()); stats["broke"] += int((ok & (pred != y)).sum())
                stats["loss"] += float(loss); stats["n"] += 1
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()

        if step % 100 == 0:
            rec = {"step": step, "loss": round(stats["loss"] / stats["n"], 4),
                   "fix_rate": round(stats["fixed"] / max(stats["wrong"], 1), 4),
                   "false_change": round(stats["broke"] / max(stats["right"], 1), 5),
                   "lr": sched.get_last_lr()[0], "min": round((time.time() - t0) / 60, 1)}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            stats = dict.fromkeys(stats, 0); stats["loss"] = 0.0
        if step % a.eval_every == 0 or step == a.steps:
            ev = evaluate(model, tok, test, vs, dev)
            rec = {"step": step, "eval": ev}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            torch.save(model.state_dict(), os.path.join(a.out, "last.bin"))
            score = ev[4]["solve"]
            if score > best:
                best = score
                torch.save(model.state_dict(), os.path.join(a.out, "pytorch_model.bin"))
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
