"""Load Sudoku test puzzles and build model inputs matching the training format.

Each sequence is: givens(81) + [SEP] + [MASK]x81 + [EOS] = 164 tokens. The givens (puzzle, with
0 for blanks) and the SEP are the fixed source; the 81 solution cells + trailing EOS are the
denoised span. Digit ``d`` maps to token id ``d + 5`` via the project's char tokenizer.
"""
from __future__ import annotations

import csv
import numpy as np
import torch

N_CELLS = 81


def load_sudoku_csv(path, n=None):
    """Return list of (quiz_str, solution_str), each an 81-char digit string (0 = blank)."""
    out = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if n is not None and i >= n:
                break
            out.append((row["quizzes"].strip(), row["solutions"].strip()))
    return out


def solution_grid(sol_str) -> np.ndarray:
    return np.array([int(c) for c in sol_str], dtype=np.int64).reshape(9, 9)


def build_batch(quizzes, tokenizer, device):
    """Build (input_ids, src_mask, cell_positions) for a list of quiz strings."""
    sep, eos, mask = tokenizer.sep_token_id, tokenizer.eos_token_id, tokenizer.mask_token_id
    input_ids, src_mask = [], []
    for quiz in quizzes:
        src_ids = tokenizer.convert_tokens_to_ids(list(quiz))      # 81 ids, '0' -> 5
        seq = src_ids + [sep] + [mask] * N_CELLS + [eos]           # 164
        sm = [1] * (N_CELLS + 1) + [0] * (N_CELLS + 1)             # protect givens + SEP
        input_ids.append(seq)
        src_mask.append(sm)
    x = torch.tensor(input_ids, dtype=torch.long, device=device)
    sm = torch.tensor(src_mask, dtype=torch.long, device=device)
    cell_positions = torch.arange(N_CELLS + 1, 2 * N_CELLS + 1, device=device)  # 82..162
    return x, sm, cell_positions
