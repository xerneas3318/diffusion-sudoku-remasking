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

## Other puzzles (cross-task speed study)

Baseline solve-rate-vs-NFE for path planning, countdown, and 3-SAT (same 6M architecture, per-task
models). See `sweep_path.json`, `sweep_cd4.json`, `sweep_3sat5.json` and `fig_tasks.png`. These show
where parallel decoding breaks for each puzzle; path additionally has a verifier-guided corrector
(backtrack from the first broken edge). Training budgets and notes are in `docs/PLAN.md`.
