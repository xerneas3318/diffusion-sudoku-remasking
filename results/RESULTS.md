# Results

## Sudoku (6M-parameter diffusion model, 500 held-out puzzles)

Trained on 100k Sudoku puzzles to training loss ~0.003. Metric: exact match to the unique
ground-truth solution. NFE = model forward passes. For the corrector, "mean NFE" is the average
actually used (it early-stops once a board is clash-free).

| NFE (budget) | Baseline confidence | Corrector (clash repair + escalation) | Corrector, no escalation (ablation) | ReMDM |
|----:|----:|----:|----:|----:|
| 1 | 0.466 | 0.466 (1.0) | 0.466 (1.0) | 0.466 |
| 2 | 0.780 | 0.892 (1.53) | 0.892 (1.53) | 0.768 |
| 3 | 0.910 | 0.946 (1.64) | 0.946 (1.64) | 0.834 |
| 4 | 0.960 | 0.964 (1.70) | 0.954 (1.70) | 0.898 |
| 5 | 0.986 | 0.976 (1.73) | 0.954 (1.74) | 0.914 |
| 6 | 0.994 | 0.982 (1.76) | 0.954 (1.79) | 0.940 |
| 8 | 0.998 | 0.988 (1.79) | 0.954 (1.88) | 0.940 |
| 10 | 1.000 | 0.988 (1.81) | 0.954 (1.97) | 0.964 |

(Parenthesised value = mean NFE actually used by the corrector at that budget.)

### NFE@target (fewest forward passes to reach the target)

| Target | Baseline | Corrector (mean NFE) | Speedup |
|---|---|---|---|
| 90% | 3 | ~1.5 | ~2.0× |
| 95% | 4 | ~1.6 | ~2.4× |
| ~99% (98.8%) | 6 | ~1.8 | ~3.3× |

### Reading

1. **The gap is real.** Forced to commit most cells in 1–2 passes, the baseline clashes and solve
   rate collapses (0.47 at 1 pass, 0.78 at 2). That is the regime correction targets.
2. **Targeted repair is ~2–3× faster.** Commit everything at once, re-mask only the clashing cells,
   re-predict: 90% at ~1.5 passes, 95% at ~1.6, **98.8% at ~1.8**, vs 3 / 4 / 6 for the baseline.
3. **Escalation is what closes the plateau.** The keep-one-anchor rule alone plateaus at 95.4%
   (a few boards get stuck: the surer cell of a clash is sometimes the wrong one). Re-masking the
   whole conflicted unit when a board stops improving lifts the ceiling to 98.8% at the same cost.
4. **Targeting beats blind remasking.** ReMDM's non-targeted schedule stays below the baseline.

Figures: `fig_pareto.png` (solve rate vs NFE), `fig_clashes.png` (residual violations vs NFE).
Raw numbers: `sweep_tiny6m.json`.

## Scale check: does the corrector help at 85M? (14× the model)

An 85M-parameter Sudoku model (same architecture, ~20 epochs — a fully-trained 85M needs ~56h on
one 12 GB GPU, out of scope here, so this model is deliberately undertrained).

| NFE | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 14 |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.102 | 0.312 | 0.480 | 0.640 | 0.722 | 0.814 | 0.870 | 0.978 |
| corrector (mean NFE) | 0.360 (2.0) | 0.542 (2.6) | 0.614 (3.1) | 0.626 (3.5) | 0.662 (3.8) | 0.740 (4.4) | 0.766 (4.9) | 0.772 (5.7) |
| corrector, no escalation | 0.360 | 0.542 | 0.614 | 0.626 | 0.628 | 0.628 | 0.628 | 0.628 |

![85M scale](fig_s85_pareto.png)

Two things **transfer to 14× scale**: (1) the corrector's large low-NFE advantage (36% vs 10% at
2 passes, 61% vs 48% at 4), and (2) the escalation benefit (ceiling 63% → 77%). But there is a
caveat: the *undertrained* 85M caps the corrector at ~77%, below the baseline's 97.8% at 14 passes,
because at 20 epochs its clash re-predictions are not yet reliable. **The corrector is a competence
*multiplier*, not a substitute for training** — it makes a model faster at whatever accuracy it has.
On the fully-trained 6M it reaches ~99% at ~1.8 NFE; a fully-trained 85M would be expected to do the
same at low NFE, but confirming that needs compute beyond this single GPU.

## Other puzzles (cross-task speed study)

Baseline solve-rate-vs-NFE for different puzzle families, same 6M architecture, one model per task.
The question: how much parallel decoding does each puzzle tolerate before it breaks?

![cross-task speed](fig_tasks.png)

**Countdown-3** (reach a target from 3 numbers; arithmetic): 6M model, 50k-example subset, ~240
epochs.

| NFE | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 24 |
|---|---|---|---|---|---|---|---|---|
| solve | 0.608 | 0.736 | 0.760 | 0.776 | 0.800 | 0.812 | 0.820 | 0.820 |

Countdown-3 tolerates parallelism **better than Sudoku**: 61% already solve in a single forward pass
(vs 47% for Sudoku), and the curve saturates by ~8 passes. A 3-number arithmetic chain has weaker
cross-token coupling than a Sudoku grid, so committing many tokens at once causes fewer conflicts.
Its ceiling (~82%) is partly undertraining (subset + limited epochs).

**Countdown-4** (reach a target from 4 numbers; a longer arithmetic expression): 6M model, full
500k set, **600 epochs** (~19 h on one GPU, fully trained).

| NFE | 1 | 2 | 4 | 8 | 16 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| solve | 0.136 | 0.258 | 0.398 | 0.492 | 0.540 | 0.552 | 0.556 | 0.546 | 0.552 |

The jump from 3 to 4 numbers is the sharpest contrast in the whole study. Countdown-4 is the **least
parallelizable** task — only **13.6% solve in one forward pass** (vs 61% for Countdown-3) — and needs
~32 passes to reach its ceiling (vs ~8 for Countdown-3), at a much lower ceiling (~56% vs ~82%). A
longer arithmetic expression is a tightly-coupled sequential chain (each sub-equation consumes the
previous result), so parallel commits conflict far more. **Within one task family, adding one number
makes the task both harder and dramatically less parallel-decodable.** (At 600 epochs it is fully
trained — the ~56% ceiling is the task's difficulty for a 6M model, not undertraining; it climbed
23% → 52% → 56% over 29 → 264 → 600 epochs.)

**3-SAT** (3sat5: 5-variable boolean satisfiability): 6M model, 50k rows, ~160 epochs. Exact match
to the dataset's assignment (undercounts, since SAT can have several satisfying assignments).

| NFE | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| solve | 0.784 | 0.786 | 0.800 | 0.820 | 0.846 | 0.872 |

3-SAT tolerates parallelism the best of the three: 78% already solve in a single forward pass, rising
gently to ~87% by 8 passes. Its output is short (a 5-token assignment), so there is little room for
parallel commits to conflict.

**Ordering across puzzles (solve rate at 1 forward pass): Countdown-4 14% < Sudoku 47% <
Countdown-3 61% < 3-SAT 78% < Path 98%.** This tracks how tightly each task's output tokens are
coupled — a long arithmetic chain (Countdown-4) and a dense grid (Sudoku) are the most sensitive to
committing many tokens at once, so they break hardest at high parallelism; a short SAT assignment or
a planning path is nearly coupling-free and decodes in ~1 pass. The clash-repair method pays off
exactly where coupling is tight.

**Path planning** (minimal-planning / shortest path): 6M model, full 1M set, ~45 epochs.

| NFE | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| baseline solve | 0.980 | 0.994 | 0.998 | 1.000 | 1.000 | 1.000 |
| corrector solve (mean NFE) | 0.980 (1.0) | 0.998 (1.02) | 0.998 (1.02) | 0.998 (1.02) | 0.998 (1.03) | 0.998 (1.03) |

Path **parallelizes the best of all four puzzles: 98% solve in a single forward pass**, 100% by 4.
Once the model has learned to plan, the output (a short sequence of edges) has almost no
within-step token coupling, so there is essentially no parallel-decoding penalty and little for a
corrector to fix (98% → 99.8% on the ~2% of one-shot paths that start invalid; the demo shows those
backtrack-and-reroute cases). The difficulty of this task is in *learning* (0% valid at 9 epochs,
87% at 20, ~100% at 45), not in *decoding*. Training on the full set is essential — a 50k subset
never generalized (arithmetic composes from a subset; graph planning does not).

### Takeaway across all four puzzles

Solve rate at a single forward pass: **Sudoku 47% < Countdown 61% < 3-SAT 78% < Path 98%.** The point
where parallel decoding breaks is **task-dependent and tracks how tightly the output tokens couple**:
Sudoku's dense 81-cell grid constraints break hardest at high parallelism and gain the most from a
correction rule; a short planning path or SAT assignment barely feels the pressure. The method
contribution (rule-guided clash repair) matters exactly where the coupling is tight.

## Self-correction without a checker

Can the model find its own mistakes, with no Sudoku rules? Two approaches.

### 1. Training-free self-check (`src/selfcheck.py`, `results/selfcheck.json`)

Fill the board, then hide each filled cell and let the original model re-predict it from everything
else (one batched pass). Cells where it disagrees with its own board are re-masked and re-filled.

On the first check over 500 boards, the model flagged 539 of the 589 wrong cells (91.5%), including
7 of the 32 wrong cells that break no rule, with 189 false alarms out of 728 flags. End to end:
97.2% solved at ~3.2 passes. Better than the baseline at the same pass count, but behind the rule
checker, because every board pays for the check pass and false alarms cause extra refills.

### 2. Fine-tuned self-correcting model (`src/train_selfcorrect.py`)

Fine-tune from the trained 6M model. Each training board contains mistakes: half are the model's own
one-shot fill from an all-masked board (realistic errors), half have up to 20% of cells replaced with
random wrong digits. A random fraction of cells is then masked on top. Loss: cross-entropy against
the true solution at every solution cell. Effective batch 256, AdamW 3e-4 cosine, fp16.

Decoding: fill from all-masked, then feed the board back in and take the model's prediction at every
cell; stop when nothing changes or the model is at least tau confident in every cell.

Test solve rate (500 puzzles) during training, stopping when a pass changes nothing:

| Step | 1 pass | 2 | 3 | 4 | 6 | Mean passes |
|---|---|---|---|---|---|---|
| 0 (original model) | 0.466 | 0.778 | 0.864 | 0.888 | 0.900 | 3.04 |
| 1000 | 0.432 | 0.962 | 0.988 | 0.994 | 0.998 | 2.62 |
| 5000 | 0.472 | 0.966 | 0.994 | 0.996 | 0.998 | 2.57 |

Confidence stop (step 5000). The plain stop needs a final pass that changes nothing; stopping when
every cell is at least tau confident removes it:

| tau | Solved | Mean passes |
|---|---|---|
| none | 0.998 | 2.57 |
| 0.99 | 0.998 | 2.11 |
| 0.95 | 0.998 | 2.00 |
| 0.90 | 0.996 | 1.92 |
| 0.80 | 0.980 | 1.80 |

### Three-way wall-clock comparison (RTX 4070 SUPER, other GPU jobs paused)

| | Baseline (T=6) | Rule checker | Self-correcting (tau=0.95) |
|---|---|---|---|
| Solved exactly | 0.994 | 0.988 | **0.998** |
| Median ms / puzzle (batch 1) | 6.07 | 2.07 | **1.79** |
| p95 ms / puzzle | 6.25 | 4.18 | **2.67** |
| Mean forward passes | 6 | **1.79** | 2.00 |
| All 500, batches of 100 | 1.08 s | 1.42 s | **0.35 s** |

The self-correcting model is the most accurate and the fastest, without ever seeing the rules. It is
faster per puzzle than the rule checker despite slightly more passes, because nothing runs on the CPU
between passes. Its batch advantage is partly the decoder: it drops finished boards from the batch,
which the rule-checker decoder does not. Raw numbers: `demo/compare.json`.
