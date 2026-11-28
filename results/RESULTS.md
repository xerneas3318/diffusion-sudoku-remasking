# Results

6M-parameter masked-diffusion model (`model_config_tiny`), trained on 100k Sudoku puzzles to
training loss ~0.003. Evaluated on 500 held-out test puzzles. Metric: exact match to the unique
ground-truth solution. NFE = model forward passes.

## Solve rate vs forward passes

| NFE | Baseline (confidence) | Corrector (rule-guided) | ReMDM (scheduled) |
|----:|----------------------:|------------------------:|------------------:|
| 1 | 0.466 | 0.466 | 0.466 |
| 2 | 0.780 | **0.892** (mean NFE 1.53) | 0.774 |
| 3 | 0.910 | **0.946** (mean NFE 1.64) | 0.870 |
| 4 | 0.960 | 0.954 (mean NFE 1.70) | 0.898 |
| 5 | 0.986 | 0.954 | 0.912 |
| 6 | 0.994 | 0.954 | 0.908 |
| 8 | 0.998 | 0.954 | 0.960 |
| 10 | 1.000 | 0.954 | 0.952 |

(For the corrector, the budget column is the max forward passes; "mean NFE" is the average actually
used, since it early-stops once a board is clash-free.)

## NFE@target (fewest forward passes to reach the target)

| Target | Baseline | Corrector | ReMDM |
|---|---|---|---|
| 90% | 3 | ~1.5 (mean) | 5 |
| 95% | 4 | ~1.7 (mean) | 8 |
| 99% | 6 | plateaus ~95% | never |

## Reading

1. **The gap is real.** Forced to commit most cells in 1–2 passes, the baseline clashes and solve
   rate collapses (0.47 at 1 pass, 0.78 at 2). This is the regime correction targets.
2. **Targeted repair is ~2× faster in that regime.** Committing everything at once and re-masking
   only the clashing cells reaches ~90% in ~1.5 passes and ~95% in ~1.7, vs 3 and 4 for the baseline.
3. **It plateaus at ~95%.** The remaining failures are clash-free but wrong — a constraint verifier
   cannot see them. Closing this needs a learned "which cell is wrong" planner (DDPD) — see PLAN.md.
4. **Targeting beats blind remasking.** ReMDM's non-targeted schedule is below the baseline here.

Figures: `fig_pareto.png` (solve rate vs NFE), `fig_clashes.png` (residual violations vs NFE).
Raw numbers: `sweep_tiny6m.json`.
