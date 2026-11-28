# Diffusion Sudoku: remasking & correction for faster parallel decoding

**GenAI @ Cornell research project.** Can a masked diffusion model solve Sudoku in *fewer forward
passes* if we let it detect and fix its own mistakes while decoding?

Masked discrete-diffusion models generate by unmasking many cells per step, sampling each cell
independently. Commit too many dependent cells at once and they **clash** — two 5s in a row. The
usual fix is to take more, smaller steps (slower). We instead keep the number of steps tiny and add
a **correction / remasking** rule that re-opens the clashing cells and re-predicts them conditioned
on everything else. Sudoku is the ideal testbed: a clash is exact and countable, and it makes a
great visual.

We build directly on **Ye et al., *Beyond Autoregression: Discrete Diffusion for Complex Reasoning
and Planning*** (arXiv [2410.14157](https://arxiv.org/abs/2410.14157), HKUNLP/diffusion-vs-ar).
Their Sudoku model already solves ~100%, so accuracy is saturated — we reframe the question as
**speed: how few forward passes (NFE) to solve, and does correction buy it back at high
parallelism.**

## Headline result (6M-param model, 500 held-out puzzles)

The baseline (confidence schedule) breaks when forced to commit many cells per step. Rule-guided
clash repair recovers the accuracy in far fewer forward passes:

| Target exact-solve | Baseline (NFE) | Rule-guided corrector (mean NFE) | Speedup |
|---|---|---|---|
| 90% | 3 | ~1.5 | ~2.0× |
| 95% | 4 | ~1.6 | ~2.4× |
| ~99% (98.8%) | 6 | ~1.8 | ~3.3× |

![solve rate vs NFE](results/fig_pareto.png)

- **Confidence schedule (baseline):** solve rate climbs 0.47 → 0.78 → 0.91 → 0.96 → 0.99 at NFE =
  1,2,3,4,5; reaches 100% by NFE 10.
- **Rule-guided clash repair (ours):** commits *all* cells in one pass, then re-masks only the
  clashing cells (keeping the higher-confidence anchor of each conflict) and re-predicts. Reaches
  **98.8% exact-solve at a mean of ~1.8 forward passes** — vs ~6 for the baseline, a **~3.3×**
  decoding speedup at matched accuracy.
- **Escalation matters (ablation):** without it (keep-one-anchor only) the corrector *plateaus at
  95.4%* — a few puzzles get stuck when the high-confidence cell of a clash is the wrong one. When a
  board stops improving, re-masking the whole conflicted unit (anchor included) and re-predicting it
  jointly escapes the deadlock and lifts the ceiling 95.4% → 98.8% at the same cost.
- **ReMDM stochastic remasking:** blind (non-targeted) remasking is *worse* than the baseline here —
  targeting the actual violations is what matters.

## The three correction tracks

1. **Confidence** (baseline) — commit the most-confident cells each step, re-mask the rest. This is
   the paper's own top-k decoder.
2. **Rule-guided clash repair** (our headline) — commit aggressively, then an exact O(81) Sudoku
   verifier re-masks the cells in any row/col/box duplicate. Targets the exact failure mode of
   parallel decoding at zero extra forward-pass cost.
3. **ReMDM-style scheduled remasking** — re-mask a scheduled, confidence-weighted fraction of
   committed cells regardless of constraints (predictor–corrector). Tests whether a generic
   schedule matches the task-specific verifier.

## Across puzzles

The same setup extends to other reasoning tasks from the paper (one 6M model per task). How much
parallel decoding each puzzle tolerates is **task-dependent**: Sudoku's tight grid constraints break
hard at high parallelism (47% solved in one pass), while Countdown's arithmetic chain parallelizes
more gracefully (61% in one pass, saturating ~82%). See `results/fig_tasks.png` and `results/RESULTS.md`.
3-SAT is training; path planning needs far more epochs than fit this run (the corrector + graph demo
for it are built and ready). Full notes in `docs/PLAN.md`.

## Live demo

`demo/index.html` replays recorded decoding traces: two Sudoku grids side by side (baseline vs
corrector), cells flashing green as they commit and red when they clash, with a live NFE counter.
Open it directly in a browser (traces are bundled as `demo/traces.js`, no server needed) or host the
`demo/` folder as a static site.

## Repo layout

```
src/
  sudoku_utils.py   board <-> tokens, exact clash detection, anchored remask selection
  model_io.py       load a trained MDM checkpoint + tokenizer (wraps the upstream code)
  data.py           Sudoku test loader + input construction (givens + [SEP] + masks + [EOS])
  decoding.py       pluggable T-step decoder (3 tracks) + the aggressive-commit corrector
  evaluate.py       NFE sweep: solve/valid rate + clashes per track; NFE@target summary
  export_traces.py  dump per-puzzle decoding traces to JSON for the demo
  plot_results.py   Pareto (solve vs NFE) and clash-vs-NFE figures
scripts/            training + eval commands (single-GPU)
demo/               static HTML/JS visualizer + bundled traces
docs/               PLAN.md (design) and research-notes.md (prior work, verified citations)
results/            sweep JSON + figures
```

## Reproduce

Training data and the base trainer come from HKUNLP/diffusion-vs-ar. See `scripts/train_sudoku.sh`
for the single-GPU training command (6M model, ~30 min on a 12 GB GPU) and `scripts/run_eval.sh` for
the sweep. Point `DIFFVSAR_ROOT` at your clone of that repo.

## Team & credit

GenAI @ Cornell: Avinash Senthil (lead), Mihir Joshi, Dhruv Mandalik, Alexei Manuel. Compute
provided via the club (J.D. Krasnick). Built on Ye et al. 2024 (arXiv 2410.14157). Correction
methods draw on ReMDM (arXiv 2503.00307), DDPD (arXiv 2410.06264), and Fast-dLLM (arXiv 2505.22618);
see `docs/research-notes.md`.
