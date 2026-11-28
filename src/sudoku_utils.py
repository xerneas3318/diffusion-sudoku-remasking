"""Sudoku board utilities: id<->grid conversion, constraint/clash detection, solve checks.

The masked-diffusion model emits one token per solution cell. With the project's character
tokenizer a digit ``d`` maps to token id ``d + ID_OFFSET`` (ID_OFFSET = 5), and the [MASK]
token is id 2. A "clash" is a cell whose value repeats within its row, column, or 3x3 box.
Sudoku makes clashes exact and countable, which is the whole reason we use it to measure how
aggressively we can unmask cells per step before correctness breaks.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

ID_OFFSET = 5          # token id of digit d is d + ID_OFFSET
MASK_ID = 2
EMPTY = 0

# The 27 Sudoku units (9 rows + 9 cols + 9 boxes) as flat 0..80 cell indices.
_ROWS = [[r * 9 + c for c in range(9)] for r in range(9)]
_COLS = [[r * 9 + c for r in range(9)] for c in range(9)]
_BOXES = [[(br * 3 + i) * 9 + (bc * 3 + j) for i in range(3) for j in range(3)]
          for br in range(3) for bc in range(3)]
UNITS = _ROWS + _COLS + _BOXES


def anchored_remask(grid81: np.ndarray, conf81: np.ndarray) -> np.ndarray:
    """Pick cells to re-mask: within each unit, for a repeated value keep the highest-confidence
    cell (the anchor) and mark the rest. Returns bool[81]. Keeping an anchor stops oscillation."""
    remask = np.zeros(81, dtype=bool)
    for unit in UNITS:
        by_val = {}
        for c in unit:
            v = int(grid81[c])
            if v != EMPTY:
                by_val.setdefault(v, []).append(c)
        for cells in by_val.values():
            if len(cells) > 1:
                anchor = max(cells, key=lambda c: conf81[c])
                for c in cells:
                    if c != anchor:
                        remask[c] = True
    return remask


def ids_to_grid(ids_81) -> np.ndarray:
    """81 token ids (solution region) -> 9x9 int grid; non 1-9 values become 0 (empty)."""
    vals = []
    for i in list(ids_81):
        d = int(i) - ID_OFFSET
        vals.append(d if 1 <= d <= 9 else 0)
    return np.asarray(vals, dtype=np.int64).reshape(9, 9)


def grid_to_str(grid: np.ndarray) -> str:
    return "".join(str(int(v)) for v in grid.reshape(-1))


def clash_mask(grid: np.ndarray) -> np.ndarray:
    """9x9 bool: True where the cell's value duplicates within its row, col, or box."""
    clash = np.zeros((9, 9), dtype=bool)

    def mark(line_vals, out_slice):
        seen = {}
        for v in line_vals:
            if v != EMPTY:
                seen[v] = seen.get(v, 0) + 1
        for idx, v in enumerate(line_vals):
            if v != EMPTY and seen[v] > 1:
                out_slice[idx] = True

    for r in range(9):
        mark(grid[r, :], clash[r, :])
    for c in range(9):
        mark(grid[:, c], clash[:, c])
    for br in range(3):
        for bc in range(3):
            sub = grid[br * 3:br * 3 + 3, bc * 3:bc * 3 + 3].reshape(-1)
            out = np.zeros(9, dtype=bool)
            mark(sub, out)
            clash[br * 3:br * 3 + 3, bc * 3:bc * 3 + 3] |= out.reshape(3, 3)
    return clash


def num_clashing_cells(grid: np.ndarray) -> int:
    return int(clash_mask(grid).sum())


def clashing_unit_cells(grid81: np.ndarray) -> np.ndarray:
    """bool[81]: every cell belonging to a unit (row/col/box) that currently contains a duplicate.
    Used to escalate the corrector — re-predict a whole conflicted region jointly, including the
    anchor, to escape a stuck clash the anchored (keep-one) rule can't resolve."""
    g = grid81.reshape(9, 9)
    out = np.zeros(81, dtype=bool)
    for unit in UNITS:
        seen = {}
        for c in unit:
            v = int(grid81[c])
            if v != EMPTY:
                seen[v] = seen.get(v, 0) + 1
        if any(cnt > 1 for cnt in seen.values()):
            for c in unit:
                out[c] = True
    return out


def is_complete(grid: np.ndarray) -> bool:
    return bool((grid != EMPTY).all())


def is_valid_solution(grid: np.ndarray) -> bool:
    """Complete and no row/col/box violations == a correct solution (unique for a proper puzzle)."""
    return is_complete(grid) and num_clashing_cells(grid) == 0


def matches(grid: np.ndarray, solution: np.ndarray) -> bool:
    return bool(np.array_equal(grid, solution))


# ---------------------------------------------------------------------------
# Batched torch clash detection (used inside the decoding loop for rule-guided
# remasking). grids: LongTensor [B, 81] of values 0..9 (0 = empty/masked).
# Returns bool [B, 81], True where the cell participates in a duplicate.
# ---------------------------------------------------------------------------
def clash_mask_torch(grids_b81: torch.Tensor) -> torch.Tensor:
    B = grids_b81.shape[0]
    g = grids_b81.view(B, 9, 9).clamp(min=0, max=9)
    onehot = F.one_hot(g, num_classes=10).to(torch.int16)  # [B,9,9,10]; channel 0 == empty

    row_counts = onehot.sum(dim=2)                          # [B,9,10] counts per row
    col_counts = onehot.sum(dim=1)                          # [B,9,10] counts per col
    boxes = onehot.view(B, 3, 3, 3, 3, 10).sum(dim=(2, 4))  # [B,3,3,10] counts per box

    row_c = row_counts.unsqueeze(2).expand(B, 9, 9, 10)                 # [B,9,9,10] by (r,*)
    col_c = col_counts.unsqueeze(1).expand(B, 9, 9, 10)                 # by (*,c)
    box_c = boxes.repeat_interleave(3, dim=1).repeat_interleave(3, dim=2)  # [B,9,9,10]

    val = g.unsqueeze(-1)                                   # [B,9,9,1]
    rc = row_c.gather(-1, val).squeeze(-1)
    cc = col_c.gather(-1, val).squeeze(-1)
    bc = box_c.gather(-1, val).squeeze(-1)
    dup = (rc > 1) | (cc > 1) | (bc > 1)
    dup = dup & (g > 0)
    return dup.view(B, 81)
