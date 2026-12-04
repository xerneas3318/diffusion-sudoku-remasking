# Project log: what was built, in order

A chronological account of the project, from the first training run to the wall-clock speed demo.
For how the pieces work, see [ARCHITECTURE.md](ARCHITECTURE.md). For every number, see
[../results/RESULTS.md](../results/RESULTS.md).

```mermaid
timeline
    title Diffusion Sudoku, Nov 28 to Dec 3 2026
    Nov 28 : Set up upstream trainer on the 4070 SUPER (torch 2.4.1)
           : Trained 6M Sudoku model, 100k puzzles, ~300 epochs
           : Built pluggable decoder, 3 tracks, NFE sweep, replay demo
           : Added clash-unit escalation, ceiling 95.4% to 98.8%
           : Trained Countdown-3 and 3-SAT, started cross-task study
    Nov 29 : Path planning on full 1M set, 98% in one pass
           : 85M scale check, corrector advantage transfers
    Nov 30 : Countdown-4, 600 epochs (~19 h), least parallel task
    Dec 3  : Wall-clock benchmark on the 4070 SUPER
           : Speed-race demo, architecture and training docs
           : Self-check without rules, then a fine-tuned self-correcting model
           : 99.8% solved at 1.79 ms, fastest and most accurate
```

## 1. Starting point and question

Ye et al. (arXiv 2410.14157, HKUNLP/diffusion-vs-ar) showed a small masked diffusion model solves
Sudoku almost perfectly. With accuracy saturated, this project asks a speed question instead: **how
few forward passes does the model need**, and can a correction rule let it commit many cells at
once without losing accuracy?

## 2. Getting the upstream code running (Nov 28)

- Upstream pins torch 1.13, which does not support the 4070 SUPER (Ada). Rebuilt the environment on
  torch 2.4.1 + CUDA 12.1 and pinned the working stack in `requirements.txt`.
- The trainer always initialises NCCL distributed training; `scripts/train_sudoku.sh` creates a
  one-process group so it runs on a single GPU.
- Batch 256 × 4 accumulation (effective 1024, as in the paper) fits in 12 GB; larger batches run out
  of memory because GPT-2 attention here is eager.

## 3. Training the Sudoku model (Nov 28)

5.5M-parameter bidirectional GPT-2 (3 layers, 384 wide), 100k puzzles, ~298 epochs, 29,100 steps,
5.9 h. Final training loss 0.0031. Checkpoint at `diffusion-vs-ar/output/sudoku/full`.

## 4. The decoder and the speed sweep (Nov 28)

- Re-implemented upstream's decoding loop as `src/decoding.py` with a pluggable re-mask rule:
  confidence (baseline), rule-guided, and ReMDM-style stochastic.
- Added `decode_corrector()`: fill the whole board in one pass, find clashes with an exact Sudoku
  check, re-mask only the clashing cells (keeping the most confident one as an anchor), repeat.
- `src/evaluate.py` sweeps the pass budget on 500 held-out puzzles. First finding: the baseline
  collapses when forced to go fast (47% at 1 pass, 78% at 2), which is the gap a corrector can close.
- First demo (`demo/index.html`) replays recorded traces of both decoders side by side.

## 5. Escalation (Nov 28)

The anchor-only corrector plateaued at 95.4%: some boards got stuck because the more confident cell
of a clash was the wrong one. Added escalation: if the clash count stops going down for 2 rounds,
re-mask the whole row/column/box, anchor included. Ceiling rose to **98.8% at ~1.8 mean passes**,
against 6 passes for the baseline at the same accuracy (~3.3× fewer).

## 6. Cross-task study (Nov 28 to 30)

Trained one 6M model per upstream puzzle to see where parallel decoding breaks:

| Task | Training | Solved in 1 pass |
|---|---|---|
| Countdown-4 | full 500k, 600 epochs, ~19 h | 14% |
| Sudoku | 100k, ~300 epochs | 47% |
| Countdown-3 | 50k subset, ~240 epochs | 61% |
| 3-SAT (5 vars) | 50k, ~160 epochs | 78% |
| Path planning | full 1M, ~45 epochs | 98% |

The ordering tracks how tightly each task's output tokens depend on each other. Path needed the
full 1M set (a 50k subset never generalised). Countdown-3 → Countdown-4 is the sharpest contrast:
one extra number drops single-pass solve from 61% to 14%.

## 7. Scale check at 85M (Nov 29)

An 85M Sudoku model (14× larger, ~20 epochs, deliberately undertrained because a full run would
take ~56 h on one GPU). The corrector's advantage at low pass counts holds (36% vs 10% at 2 passes)
and escalation still helps (63% → 77%), but the undertrained model caps it at 77%. The corrector
multiplies a model's competence; it does not replace training.

## 8. Wall-clock speed on the GPU (Dec 3)

Forward-pass counts don't include the CPU work between passes, so `src/bench_speed.py` times the
real thing on the RTX 4070 SUPER, synchronising the GPU after every pass. 500 held-out puzzles:

| | Baseline (6 passes) | Corrector |
|---|---|---|
| Median time per puzzle (batch 1) | 7.14 ms | **2.46 ms (2.9× faster)** |
| Mean forward passes | 6 | 1.79 |
| Solved exactly | 99.4% | 98.8% |
| All 500 in batches of 100 | **1.09 s** | 1.43 s |

One puzzle at a time, the forward-pass saving turns directly into wall-clock speed (~1.2 ms per
pass). In large batches the corrector loses: a batch is only done when its slowest puzzle is, every
puzzle keeps running until then, and the clash repair runs in NumPy on the CPU. The page
`demo/speed.html` shows all of this, built from the measured timings.

## 9. A model that finds its own mistakes (Dec 3)

The rule checker is told the Sudoku rules. The goal here: the model should tell what is wrong on
its own.

- **Training-free self-check** (`src/selfcheck.py`): hide each filled cell and see if the original
  model disagrees with its own answer. It found 91.5% of its wrong cells (and some that break no
  rule), reaching 97.2% at ~3.2 passes. It works, but every board pays for an extra check pass.
- **Fine-tuned self-correcting model** (`src/train_selfcorrect.py`): train on boards that contain
  mistakes (the model's own fills plus random wrong digits) with the correct digit as the target at
  every cell, so one pass learns to fill blanks, keep right digits and overwrite wrong ones. Within
  1,000 steps it fixed ~97% of wrong digits while changing under 0.1% of correct ones. Step 5,000:
  99.8% solved.
- Stopping when the model is at least 95% sure of every cell removes the final confirmation pass:
  **99.8% solved, 2.0 passes, 1.79 ms per puzzle** on the 4070 SUPER, against 6.07 ms for the
  baseline and 2.07 ms for the rule checker. In batches of 100 it does all 500 puzzles in 0.35 s.
- `demo/compare.html` races all three; `src/bench_compare.py` produced the numbers.

## 10. Open items

- **Fix batched decoding:** drop solved puzzles from the batch and move the clash repair to the GPU
  (`clash_mask_torch` already exists), so the per-puzzle speedup carries over to throughput.
- **Self-correction on the other puzzles:** the fine-tune needs no task rules, so it should carry
  over directly to Countdown, 3-SAT and path planning, and to the 85M model.
- **Fair batch comparison:** give the rule-checker decoder the same drop-finished-boards logic.
- **Fully train the 85M model** (~56 h) to confirm the corrector reaches ~99% at scale.
- **Novelty scan** before any public write-up claims priority for the constraint-guided corrector.
