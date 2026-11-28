"""Verifier-guided corrector for the path-planning task (plan, then backtrack from the first
broken edge). Analogous to the Sudoku clash-repair corrector, but the violation is "this edge
isn't in the graph / doesn't connect", and re-masking means re-planning the tail of the path.

Round 0 commits the whole span in one forward pass. Each later round decodes the current path,
finds the first invalid edge, re-masks every span token from that edge onward, and re-predicts the
tail conditioned on the valid prefix. Stops when the path is valid. NFE == rounds used.
"""
from __future__ import annotations

import torch

from decoding import _solution_region
from model_io import forward_logits
from tasks import decode_response, path_parse_input, path_validate

MASK_ID = 2


@torch.no_grad()
def decode_corrector_path(model, x, src_mask, inputs, tok, max_rounds, vocab_size=None,
                          record_trace=False):
    device = x.device
    init_maskable = _solution_region(src_mask).to(device)
    B = x.size(0)
    if vocab_size is None:
        vocab_size = model.vocab_size
    span_pos = [init_maskable[b].nonzero(as_tuple=True)[0] for b in range(B)]
    parsed = [path_parse_input(s) for s in inputs]

    xt = x.masked_fill(init_maskable, MASK_ID)
    nfe_used = [None] * B
    final_pred = [""] * B
    traces = [[] for _ in range(B)] if record_trace else None

    for rnd in range(max_rounds + 1):
        logits = forward_logits(model, xt)
        scores = torch.log_softmax(logits.float(), dim=-1)
        scores[:, :, vocab_size:] = -1000.0
        _, x0 = scores.max(-1)
        x0_full = xt.masked_scatter(init_maskable, x0[init_maskable])

        next_xt = x0_full.clone()
        all_valid = True
        for b in range(B):
            span_ids = x0_full[b][span_pos[b]].tolist()
            pred = decode_response(span_ids, tok)
            final_pred[b] = pred
            adj, start, goal = parsed[b]
            valid, bad = path_validate(pred, adj, start, goal)
            if record_trace:
                traces[b].append({"t": rnd, "path": pred, "valid": bool(valid),
                                  "bad_at": bad})
            if valid:
                if nfe_used[b] is None:
                    nfe_used[b] = rnd + 1
            else:
                all_valid = False
                if rnd < max_rounds:
                    p = bad if bad is not None else 0
                    p = min(p, len(span_pos[b]) - 1)
                    next_xt[b, span_pos[b][p:]] = MASK_ID
        xt = next_xt
        if all_valid:
            break

    for b in range(B):
        if nfe_used[b] is None:
            nfe_used[b] = max_rounds + 1
    out = {"preds": final_pred, "nfe_used": nfe_used, "max_nfe": max_rounds + 1}
    if record_trace:
        out["traces"] = traces
    return out
