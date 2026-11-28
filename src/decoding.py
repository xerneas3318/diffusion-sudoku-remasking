"""Masked-diffusion decoding for Sudoku with pluggable remasking / correction tracks.

The denoiser runs for ``T`` steps. Each step it re-predicts every solution cell, keeps a
``rate = t/T`` fraction MASKED (chosen by a per-cell *remask score*), and commits the rest.
Fewer steps => more cells committed per step => faster but more clashes. The three tracks differ
only in how the remask score is computed, i.e. which committed cells get sent back to [MASK]:

  * ``confidence`` -- rank by model confidence (deterministic). Reproduces the paper's top-k
    decoding; this is our baseline.
  * ``rule``       -- confidence, but any cell that currently violates a Sudoku row/col/box
    constraint is force-remasked regardless of confidence. Exact, domain-specific corrector.
  * ``remdm``      -- confidence with a ReMDM-style stochastic remask schedule (Gumbel noise that
    decays over steps), so some committed cells are probabilistically re-opened early then locked
    in late. Approximates predictor-corrector remasking (ReMDM / DDPD).

NFE (number of function evaluations) == T, which is our speed axis.
"""
from __future__ import annotations

import torch

import numpy as np

from sudoku_utils import (clash_mask_torch, ids_to_grid, anchored_remask, clashing_unit_cells,
                          MASK_ID, ID_OFFSET)
from model_io import forward_logits


def _solution_region(src_mask: torch.Tensor) -> torch.Tensor:
    """Bool [B, L]: positions that are denoised (not source). We restrict traces to the 81 cells."""
    return ~src_mask.bool()


def _remask_score(track, x0_full, x0_scores, init_maskable, cell_positions, t, T, params):
    """Per-position score; the lowest `rate` fraction get remasked. Higher == keep committed."""
    score = x0_scores.clone()

    if track == "confidence":
        return score

    if track == "rule":
        # Flag constraint-violating cells and push them below the cutoff so they get remasked.
        # Because the penalty is uniform, clashing cells keep their confidence ordering among
        # themselves, so the LOWER-confidence member of a clashing pair is remasked first and the
        # surer cell survives as the anchor (matches the recommended tie-break).
        cells = x0_full[:, cell_positions]                     # [B, 81] token ids
        grid_vals = (cells - ID_OFFSET).clamp(min=0, max=9)    # 1..9 valid, else 0
        grid_vals = torch.where((grid_vals >= 1) & (grid_vals <= 9), grid_vals,
                                torch.zeros_like(grid_vals))
        clash = clash_mask_torch(grid_vals)                    # [B, 81] bool
        penalty = params.get("rule_penalty", 1e4)
        full_clash = torch.zeros_like(score, dtype=torch.bool)
        full_clash[:, cell_positions] = clash
        score = score - penalty * full_clash.float()
        return score

    if track == "remdm":
        eta = params.get("remdm_eta", 1.0)
        temp = eta * (t / max(T - 1, 1))                       # noise decays as t -> 0
        gumbel = -torch.log(-torch.log(torch.rand_like(score) + 1e-8) + 1e-8)
        return score + temp * gumbel

    raise ValueError(f"unknown track {track}")


def _topk_remask(x0_full, score, init_maskable, t, T, schedule="linear"):
    """Mask the lowest-score `rate` fraction of denoised positions. Returns (xt, remask_bool)."""
    if schedule == "linear":
        rate = t / T
    elif schedule == "cosine":
        import math
        rate = math.cos((T - t) / T * math.pi * 0.5)
    else:
        raise ValueError(schedule)

    cutoff_len = (init_maskable.sum(1, keepdim=True).float() * rate).long()
    big = score.masked_fill(~init_maskable, 1e9)               # never remask source cells
    sorted_scores = big.sort(-1)[0]
    cutoff = sorted_scores.gather(-1, cutoff_len.clamp(max=big.size(1) - 1))
    remask = big < cutoff
    xt = x0_full.masked_fill(remask, MASK_ID)
    return xt, remask


@torch.no_grad()
def decode(model, x, src_mask, T, cell_positions, track="confidence", schedule="linear",
           params=None, record_trace=False, vocab_size=None):
    """Run T-step diffusion decoding on a batch.

    ``cell_positions`` are the indices of the 81 Sudoku cells within the sequence (the denoised
    span also contains the trailing [EOS], which participates in the mask schedule but is not a
    board cell). The masking mechanism uses the full denoised span; grids/clashes/traces use only
    ``cell_positions``.

    Returns dict with: final_ids [B, L], per-example grids (9x9), nfe (==T), clash_curves, traces.
    """
    params = params or {}
    device = x.device
    init_maskable = _solution_region(src_mask).to(device)      # [B, L] denoised span (cells + EOS)
    cell_positions = cell_positions.to(device)
    B = x.size(0)
    if vocab_size is None:
        vocab_size = model.vocab_size

    xt = x.masked_fill(init_maskable, MASK_ID)
    traces = [[] for _ in range(B)] if record_trace else None
    clash_curves = [[] for _ in range(B)]

    for t in range(T - 1, -1, -1):
        logits = forward_logits(model, xt)
        scores = torch.log_softmax(logits.float(), dim=-1)
        scores[:, :, vocab_size:] = -1000.0                    # forbid special tokens beyond vocab
        x0_scores, x0 = scores.max(-1)
        x0_full = xt.masked_scatter(init_maskable, x0[init_maskable])

        # record the current full-grid guess + clashes
        cells = x0_full[:, cell_positions]
        grid_vals = (cells - ID_OFFSET).clamp(min=0, max=9)
        grid_vals = torch.where((grid_vals >= 1) & (grid_vals <= 9), grid_vals,
                                torch.zeros_like(grid_vals))
        clash = clash_mask_torch(grid_vals)
        for b in range(B):
            clash_curves[b].append(int(clash[b].sum()))

        remask_score = _remask_score(track, x0_full, x0_scores, init_maskable,
                                     cell_positions, t, T, params)
        if t > 0:
            xt, remask = _topk_remask(x0_full, remask_score, init_maskable, t, T, schedule)
        else:
            xt, remask = x0_full, torch.zeros_like(init_maskable)

        if record_trace:
            committed = (init_maskable & ~remask)
            for b in range(B):
                traces[b].append({
                    "t": t,
                    "grid": "".join(str(int(v)) for v in grid_vals[b].tolist()),
                    "committed": committed[b, cell_positions].int().tolist(),
                    "clash": clash[b].int().tolist(),
                })

    final_cells = xt[:, cell_positions]
    grids = [ids_to_grid(final_cells[b].tolist()) for b in range(B)]
    out = {"final_ids": xt, "grids": grids, "nfe": T, "clash_curves": clash_curves}
    if record_trace:
        out["traces"] = traces
    return out


@torch.no_grad()
def decode_corrector(model, x, src_mask, cell_positions, max_rounds, record_trace=False,
                     vocab_size=None, escalate_after=None):
    """Aggressive-commit + verifier-guided repair.

    Round 0 commits ALL solution cells from one forward pass (maximum parallelism). Each later
    round recomputes the board, re-masks only the clashing cells (keeping the higher-confidence
    anchor of each conflict), and re-predicts them conditioned on everything else still committed.
    Stops when a board is clash-free. NFE per puzzle == the round at which it first cleared (or
    max_rounds+1). This is the correction that actually buys speed: it targets the exact failure
    mode of parallel decoding instead of re-rolling a fixed fraction of cells.

    ``escalate_after``: if a puzzle's clash count fails to decrease for this many rounds, re-mask
    the WHOLE conflicted unit (anchor included) to escape a stuck clash the keep-one rule can't fix.
    """
    device = x.device
    init_maskable = _solution_region(src_mask).to(device)
    cell_positions = cell_positions.to(device)
    B = x.size(0)
    if vocab_size is None:
        vocab_size = model.vocab_size

    xt = x.masked_fill(init_maskable, MASK_ID)
    nfe_used = [None] * B
    traces = [[] for _ in range(B)] if record_trace else None
    clash_curves = [[] for _ in range(B)]
    last_x0 = xt
    prev_clash = [10 ** 9] * B
    stuck = [0] * B

    for rnd in range(max_rounds + 1):
        logits = forward_logits(model, xt)
        scores = torch.log_softmax(logits.float(), dim=-1)
        scores[:, :, vocab_size:] = -1000.0
        x0_scores, x0 = scores.max(-1)
        x0_full = xt.masked_scatter(init_maskable, x0[init_maskable])
        last_x0 = x0_full

        cells = x0_full[:, cell_positions]
        grid_vals = (cells - ID_OFFSET).clamp(min=0, max=9)
        grid_vals = torch.where((grid_vals >= 1) & (grid_vals <= 9), grid_vals,
                                torch.zeros_like(grid_vals))
        clash = clash_mask_torch(grid_vals)                    # [B, 81]
        conf = x0_scores[:, cell_positions]
        for b in range(B):
            n = int(clash[b].sum())
            clash_curves[b].append(n)
            if nfe_used[b] is None and n == 0:
                nfe_used[b] = rnd + 1
            stuck[b] = stuck[b] + 1 if (n > 0 and n >= prev_clash[b]) else 0
            prev_clash[b] = n

        gv = grid_vals.cpu().numpy()
        cf = conf.float().cpu().numpy()
        remask_cells = np.zeros((B, 81), dtype=bool)
        for b in range(B):
            if clash[b].any():
                if escalate_after is not None and stuck[b] >= escalate_after:
                    remask_cells[b] = clashing_unit_cells(gv[b])
                else:
                    remask_cells[b] = anchored_remask(gv[b], cf[b])

        if record_trace:
            # The corrector fills the whole board each round, so show every filled cell (clashing
            # ones highlighted); the next round clears + re-predicts the clashers.
            for b in range(B):
                filled = [1 if 1 <= int(v) <= 9 else 0 for v in gv[b].tolist()]
                traces[b].append({
                    "t": rnd,
                    "grid": "".join(str(int(v)) for v in gv[b].tolist()),
                    "committed": filled,
                    "clash": clash[b].int().tolist(),
                })

        if rnd < max_rounds and remask_cells.any():
            full_remask = torch.zeros_like(init_maskable)
            full_remask[:, cell_positions] = torch.tensor(remask_cells, device=device)
            xt = x0_full.masked_fill(full_remask, MASK_ID)
        else:
            break

    for b in range(B):
        if nfe_used[b] is None:
            nfe_used[b] = max_rounds + 1

    final_cells = last_x0[:, cell_positions]
    grids = [ids_to_grid(final_cells[b].tolist()) for b in range(B)]
    out = {"grids": grids, "nfe_used": nfe_used, "clash_curves": clash_curves,
           "max_nfe": max_rounds + 1}
    if record_trace:
        out["traces"] = traces
    return out
