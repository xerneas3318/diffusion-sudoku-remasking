"""Task-agnostic scheduled diffusion decoding (confidence / ReMDM), no Sudoku-specific structure.

Works on any denoised span defined by ``src_mask`` (variable length per example). Used for the
cross-task speed sweep. The Sudoku-specific clash tracking and the rule-guided corrector live in
decoding.py; this module is the plain baseline every task shares.
"""
from __future__ import annotations

import torch

from decoding import _remask_score, _topk_remask, _solution_region
from model_io import forward_logits
from tasks import decode_response


@torch.no_grad()
def generic_decode(model, x, src_mask, T, track="confidence", schedule="linear",
                   params=None, vocab_size=None):
    """Return final token ids [B, L] after T denoising steps (one forward pass each)."""
    params = params or {}
    device = x.device
    init_maskable = _solution_region(src_mask).to(device)
    if vocab_size is None:
        vocab_size = model.vocab_size

    xt = x.masked_fill(init_maskable, 2)  # [MASK] id == 2
    for t in range(T - 1, -1, -1):
        logits = forward_logits(model, xt)
        scores = torch.log_softmax(logits.float(), dim=-1)
        scores[:, :, vocab_size:] = -1000.0
        x0_scores, x0 = scores.max(-1)
        x0_full = xt.masked_scatter(init_maskable, x0[init_maskable])
        remask_score = _remask_score(track, x0_full, x0_scores, init_maskable, None, t, T, params)
        if t > 0:
            xt, _ = _topk_remask(x0_full, remask_score, init_maskable, t, T, schedule)
        else:
            xt = x0_full
    return xt


@torch.no_grad()
def decode_strings(model, x, src_mask, T, tok, track="confidence", params=None, vocab_size=None):
    """Decode a batch and return the list of response strings."""
    xt = generic_decode(model, x, src_mask, T, track=track, params=params, vocab_size=vocab_size)
    init_maskable = _solution_region(src_mask)
    out = []
    for b in range(x.size(0)):
        span_ids = xt[b][init_maskable[b]].tolist()
        out.append(decode_response(span_ids, tok))
    return out
