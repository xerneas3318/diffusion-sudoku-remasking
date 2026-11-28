"""Per-task I/O and correctness checks for the diffusion-vs-ar tasks.

Each task is a prompt->response string pair with the project's char tokenizer. The response is
decoded from the denoised span (everything after the prompt + [SEP]); correctness follows the
paper's metric (``src/llmtuner/tuner/core/metric.py``): exact string match, except countdown
(every sub-equation must evaluate and the final value must match) and path (either orientation).
"""
from __future__ import annotations

import re
import torch

MASK_ID = 2


# --------------------------- encoding / batching ---------------------------
def encode_input(s, tok):
    return tok.convert_tokens_to_ids(list(s))


def build_batch_generic(inputs, tok, cutoff_len, device):
    """prompt -> [prompt][SEP][MASK...] padded to cutoff_len. src_mask protects prompt + SEP.

    Returns (x, src_mask, src_lens). The denoised span length varies per example (longer prompt =>
    shorter span); the model learns to emit the response, then [EOS], then padding.
    """
    sep, mask = tok.sep_token_id, tok.mask_token_id
    input_ids, src_mask, src_lens = [], [], []
    for s in inputs:
        src = encode_input(s, tok)
        if len(src) + 2 > cutoff_len:
            src = src[:cutoff_len - 2]
        span = cutoff_len - len(src) - 1
        input_ids.append(src + [sep] + [mask] * span)
        src_mask.append([1] * (len(src) + 1) + [0] * span)
        src_lens.append(len(src))
    x = torch.tensor(input_ids, dtype=torch.long, device=device)
    sm = torch.tensor(src_mask, dtype=torch.long, device=device)
    return x, sm, src_lens


def decode_response(id_row, tok):
    """Turn generated token ids (denoised span) into the response string: stop at first [EOS],
    drop PAD/SEP/MASK/UNK, join the char tokens."""
    eos, pad, sep, unk = (tok.eos_token_id, tok.pad_token_id, tok.sep_token_id, tok.unk_token_id)
    specials = {pad, sep, MASK_ID, unk}
    inv = tok._vocab_int_to_str
    out = []
    for i in id_row:
        i = int(i)
        if i == eos:
            break
        if i in specials:
            continue
        out.append(inv.get(i, ""))
    return "".join(out)


# --------------------------- correctness checks ---------------------------
def _check_eq(left, right):
    if re.match(r'(\d+)([+\-*/])(\d+)', left):
        try:
            return eval(left) == float(right)
        except Exception:
            return False
    return False


def _reverse_path(pred):
    try:
        items = pred.split('/')
        return "/".join(f'{i.split(",")[1]},{i.split(",")[0]}' for i in items[::-1])
    except Exception:
        return None


def path_parse_input(inp):
    """'u,v/u,v/...-START,GOAL' -> (undirected adjacency set, start, goal)."""
    edges_part, query = inp.rsplit('-', 1)
    start, goal = query.split(',')
    adj = set()
    for e in edges_part.split('/'):
        u, v = e.split(',')
        adj.add((u, v)); adj.add((v, u))
    return adj, start, goal


def path_validate(pred, adj, start, goal):
    """Return (is_valid_path, first_bad_char_index). The char index is where re-planning should
    restart (the start of the first offending edge); None if the whole path is valid."""
    edges = pred.split('/')
    pos = 0
    prev_v = None
    for j, e in enumerate(edges):
        parts = e.split(',')
        if len(parts) != 2 or parts[0] == "" or parts[1] == "":
            return False, pos
        u, v = parts
        if j == 0 and u != start:
            return False, pos
        if (u, v) not in adj:
            return False, pos
        if prev_v is not None and u != prev_v:
            return False, pos
        prev_v = v
        pos += len(e) + 1  # edge + '/'
    if prev_v != goal:
        return False, max(pos - 1, 0)
    return True, None


def check(task, pred, gold, inp=None):
    """True if `pred` solves the instance, following the paper's metric per task."""
    if task.startswith("cd"):
        ok = True
        for subeq in pred.split(','):
            try:
                left, right = subeq.split('=')
                ok &= _check_eq(left, right)
            except Exception:
                ok = False
            if not ok:
                break
        return bool(ok and gold.split('=')[-1] == pred.split('=')[-1])
    if task.startswith("path"):
        return pred == gold or _reverse_path(pred) == gold
    # 3-sat, sudoku-as-string, etc.: exact match
    return pred == gold
