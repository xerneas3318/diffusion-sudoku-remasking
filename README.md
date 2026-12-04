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

### Measured on the GPU (RTX 4070 SUPER)

Fewer forward passes turn into real time. Timing every pass with `torch.cuda.synchronize()`, one
puzzle at a time over the 500 test puzzles:

| | Baseline (6 passes) | Corrector |
|---|---|---|
| Median time per puzzle | 7.14 ms | **2.46 ms (2.9× faster)** |
| Mean forward passes | 6 | 1.79 |
| Solved exactly | 99.4% | 98.8% |
| All 500, batches of 100 | **1.09 s** | 1.43 s |

In large batches the corrector is currently slower: a batch waits for its slowest puzzle, and the
clash repair runs on the CPU. See `demo/speed.html` for the side-by-side race and
`docs/PROJECT_LOG.md` for the fix we plan.

## A model that finds its own mistakes (no rules)

The rule checker above is told the Sudoku rules. We also fine-tuned the model so it can spot and fix
its own wrong digits without being told anything (`src/train_selfcorrect.py`). Standard masked
diffusion training only scores masked cells, so the model never learns to judge a digit already on
the board. Here every training board contains mistakes (the model's own one-shot fills, or random
wrong digits), and the loss asks for the correct digit at **every** cell. At decode time the model
fills the board, re-reads it, and rewrites what it thinks is wrong; it stops when it is at least 95%
sure of every cell. No checker, and the solution is only used for scoring.

Measured on the RTX 4070 SUPER, 500 held-out puzzles (`src/bench_compare.py`):

| | Baseline | Rule checker | Self-correcting (no rules) |
|---|---|---|---|
| Solved exactly | 99.4% | 98.8% | **99.8%** |
| Median time per puzzle | 6.07 ms | 2.07 ms | **1.79 ms** |
| Slowest 5% of puzzles | 6.25 ms | 4.18 ms | **2.67 ms** |
| Mean forward passes | 6 | **1.79** | 2.00 |
| All 500, batches of 100 | 1.08 s | 1.42 s | **0.35 s** |

The fine-tune starts from the trained Sudoku model and reached this in 5,000 steps (~40 min on a
shared GPU). The self-correcting decoder also drops finished boards from a batch and never leaves
the GPU, which is part of its batch advantage. `demo/compare.html` races all three.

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

The same setup extends to every reasoning task from the paper (one 6M model per task). How much
parallel decoding each puzzle tolerates is **task-dependent**, and tracks how tightly each task's
output tokens are coupled — solve rate at a single forward pass:

**Countdown-4 14% < Sudoku 47% < Countdown-3 61% < 3-SAT 78% < Path planning 98%.**

![cross-task speed](results/fig_tasks.png)

A long arithmetic chain (Countdown-4) and a dense grid (Sudoku) break hardest when many tokens
commit at once and benefit most from a correction rule; a short planning path or SAT assignment
barely feels the pressure (path solves 98% in a single forward pass once trained). The sharpest
contrast is within one family: going from **Countdown-3 to Countdown-4** (one extra number, a longer
expression) drops single-pass solve 61% → 14% and the ceiling 82% → 56%, and needs ~32 passes to
saturate instead of ~8 — more coupling, less parallel-decodable. So the clash-repair method pays off
exactly where token coupling is tight. (Path needed the full 1M set — a 50k subset never generalized;
Countdown-4 is a fully-trained 600-epoch, ~19 h run.) See `results/RESULTS.md` and `docs/PLAN.md`.

## Scale (85M, 14× the model)

The corrector's low-NFE speedup and the escalation benefit **both transfer to an 85M model** (36%
vs 10% baseline at 2 passes; escalation lifts the ceiling 63% → 77%). But that 85M is undertrained
(a fully-trained one needs ~56h on one GPU), which caps the corrector at ~77% — so the corrector is
a competence *multiplier*, not a substitute: it makes a model faster at whatever accuracy it has.
See `results/fig_s85_pareto.png` and `results/RESULTS.md`.

## How it works

[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) has diagrams of the model, the training objective,
both decoders and the speed harness. [`docs/PROJECT_LOG.md`](docs/PROJECT_LOG.md) walks through
what was built, in order, with the results at each step.

## Live demo

`demo/compare.html` races all three decoders (baseline, rule checker, self-correcting model) on
timings measured on the RTX 4070 SUPER, with a scoreboard.

`demo/speed.html` races the two original decoders on timings measured on the RTX 4070 SUPER: one puzzle in
slow motion with every forward pass placed at its real time, all 500 test puzzles played back at
real speed, and a histogram of per-puzzle solve time.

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
  bench_speed.py    wall-clock GPU benchmark (batch-1 latency, traces, batched throughput)
  train_selfcorrect.py  fine-tune the model to find and fix its own mistakes (no rule checker)
  bench_compare.py  three-way GPU benchmark: baseline vs rule checker vs self-correcting model
  selfcheck.py      training-free variant: hide each cell and see if the model disagrees with itself
  export_traces.py  dump per-puzzle decoding traces to JSON for the demo
  plot_results.py   Pareto (solve vs NFE) and clash-vs-NFE figures
scripts/            training + eval commands (single-GPU)
demo/               static HTML/JS visualizer + bundled traces
docs/               ARCHITECTURE.md (diagrams), PROJECT_LOG.md (what was built), PLAN.md,
                    research-notes.md (prior work, verified citations)
results/            sweep JSON + figures
```

## Reproduce

Training data and the base trainer come from HKUNLP/diffusion-vs-ar. See `scripts/train_sudoku.sh`
for the single-GPU training command (6M model, ~6 h for 300 epochs on a 12 GB GPU),
`scripts/run_eval.sh` for the sweep, and `scripts/run_speed.sh` for the wall-clock benchmark. Point `DIFFVSAR_ROOT` at your clone of that repo.

## Team & credit

GenAI @ Cornell: Avinash Senthil (lead), Mihir Joshi, Dhruv Mandalik, Alexei Manuel. Compute
provided via the club (J.D. Krasnick). Built on Ye et al. 2024 (arXiv 2410.14157). Correction
methods draw on ReMDM (arXiv 2503.00307), DDPD (arXiv 2410.06264), and Fast-dLLM (arXiv 2505.22618);
see `docs/research-notes.md`.
