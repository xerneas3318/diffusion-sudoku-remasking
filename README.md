# Diffusion Sudoku: Remasking and Correction for Faster Parallel Decoding

<div align="center">

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)](https://www.python.org/)
[![PyTorch 2.4](https://img.shields.io/badge/PyTorch-2.4.1-EE4C2C?style=flat-square&logo=pytorch)](https://pytorch.org/)
[![CUDA 12.1](https://img.shields.io/badge/CUDA-12.1-76B900?style=flat-square&logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![arXiv 2410.14157](https://img.shields.io/badge/arXiv-2410.14157-b31b1b?style=flat-square)](https://arxiv.org/abs/2410.14157)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)
[![GenAI @ Cornell](https://img.shields.io/badge/GenAI%20%40%20Cornell-research-b31b1b?style=flat-square)](#authors)

<img src="results/fig_pareto.png" width="620" alt="Exact-solve rate versus forward passes for the confidence baseline, the rule-guided corrector, and ReMDM remasking" />

**99.8 percent of held-out Sudoku solved in 1.79 ms per puzzle, by a model that finds and fixes its own mistakes without being told the rules.**

</div>

Faster parallel decoding for masked diffusion models. A masked diffusion model solves Sudoku in fewer forward passes when it is allowed to detect and repair its own conflicting predictions during decoding. At matched accuracy, rule-guided clash repair needs about 3.3x fewer forward passes than the confidence-schedule baseline, and a fine-tuned self-correcting model is both more accurate and 3.4x faster on the GPU than the baseline, with no rule checker.

## Contents
- [Abstract](#abstract)
- [Installation](#installation)
- [Method](#method)
  - [Model](#model)
  - [Training](#training)
  - [Decoders](#decoders)
  - [Self-correcting fine-tune](#self-correcting-fine-tune)
- [Results](#results)
  - [Forward passes](#forward-passes)
  - [Wall-clock on the GPU](#wall-clock-on-the-gpu)
  - [Self-correction without a checker](#self-correction-without-a-checker)
  - [Across puzzles](#across-puzzles)
  - [Scale](#scale)
- [Demo](#demo)
- [Repository layout](#repository-layout)
- [Reproduction](#reproduction)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)
- [Authors](#authors)

## Abstract

Masked discrete-diffusion models generate by unmasking many tokens per step and sampling each one independently. When too many dependent tokens are committed in the same step they clash: on a Sudoku board, two 5s in one row. The standard remedy is to take more, smaller steps, which is slower. This project keeps the number of steps small and adds a correction rule that re-opens the conflicting cells and re-predicts them conditioned on the rest of the board. Sudoku is the testbed because a clash is exact and countable.

The work builds on Ye et al., *Beyond Autoregression: Discrete Diffusion for Complex Reasoning and Planning* (arXiv [2410.14157](https://arxiv.org/abs/2410.14157)), whose Sudoku model already solves close to 100 percent of puzzles. Accuracy is therefore saturated, and the question becomes speed: how few forward passes (NFE) are needed to solve a puzzle, and whether correction recovers the accuracy lost at high parallelism.

Three results follow on 500 held-out puzzles with a 5.5M-parameter model. First, rule-guided clash repair reaches 98.8 percent exact-solve at a mean of 1.8 forward passes, against 6 for the baseline (a 3.3x reduction), and an escalation step that re-masks the whole conflicted unit lifts its ceiling from 95.4 to 98.8 percent. Second, a model fine-tuned to score every cell, not only masked ones, learns to find and overwrite its own wrong digits without any Sudoku rules: 99.8 percent solved at 1.79 ms median per puzzle on an RTX 4070 SUPER, versus 99.4 percent at 6.07 ms for the baseline. Third, across five reasoning tasks, tolerance to parallel decoding tracks how tightly the output tokens are coupled, from 14 percent single-pass solve on Countdown-4 to 98 percent on path planning.

## Installation

One command sets up everything: the upstream model code, a Python 3.11 environment, the dependencies and the data.

```bash
git clone https://github.com/xerneas3318/diffusion-sudoku-remasking.git
cd diffusion-sudoku-remasking
./setup.sh          # or: make setup
./run.sh check      # verify Python, GPU, upstream code and data
./run.sh demo       # interactive demos at http://localhost:8000, no GPU needed
```

`setup.sh` clones [HKUNLP/diffusion-vs-ar](https://github.com/HKUNLP/diffusion-vs-ar) (pinned commit) into `third_party/`, creates `.venv` with Python 3.11 (using [uv](https://docs.astral.sh/uv/) if installed, otherwise `python3.11`), installs `requirements.txt`, and downloads the upstream data bundle. It is safe to re-run. Pass `--no-data` to skip the download, or set `DIFFVSAR_ROOT` to reuse an existing upstream clone.

To install the dependencies by hand instead:

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

`requirements.txt` points pip at the CUDA 12.1 PyTorch wheels. Upstream pins torch 1.13, which has no kernels for Ada GPUs; the verified stack is Python 3.11, torch 2.4.1 and CUDA 12.1. Training and benchmarks need a CUDA GPU (12 GB is enough); the demos run anywhere.

## Method

### Model

A masked diffusion model (MDM): GPT-2 with its causal mask removed, so every token attends to every other token. It reads a partially masked board and predicts a digit for every masked cell in one forward pass.

| | |
|---|---|
| Backbone | GPT-2, bidirectional |
| Layers / width / heads | 3 / 384 / 12 |
| Parameters | 5,532,672 ("6M") |
| Vocabulary | 31 tokens (character tokenizer) |
| Sequence | 164 tokens: 81 givens, `[SEP]`, 81 solution cells, `[EOS]` |

```
givens (81) + [SEP] --> fixed source, never masked
solution cells (81) + [EOS] --> start as [MASK], denoised
           |
   bidirectional GPT-2 (3 blocks)
           |
   per cell: predicted digit + confidence (max log-prob)
```

Diagrams of the full pipeline, forward pass and timing harness are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

### Training

The upstream absorbing-state objective, unchanged: each example draws a step t from {0, ..., 19}, masks each solution cell with probability (t + 1) / 20, and is scored by cross-entropy on the masked cells, with token reweighting (alpha = 0.25, gamma = 1) and linear time reweighting. Because the model is trained at every noise level, it can be decoded with any number of steps, so the number of forward passes is a pure decoding choice.

| setting | value |
|---|---|
| data | `sudoku_train`, 100k puzzles |
| effective batch | 1024 (256 x 4 accumulation) |
| optimizer | AdamW, 1e-3, cosine, 1 percent warmup |
| schedule | ~298 epochs / 29,100 steps, fp16 |
| final loss | 0.0031 |
| wall-clock | 5.9 h on one RTX 4070 SUPER |

### Decoders

Three tracks share one decoder loop (`src/decoding.py`).

1. **Confidence schedule (baseline).** The paper's top-k decoder: each step commits the most confident cells (fraction 1 - t/T) and re-masks the rest. It always spends exactly T passes.
2. **Rule-guided clash repair (ours).** Fill every cell in the first pass, then run an exact O(81) Sudoku check. Cells that repeat a digit in a row, column or box are re-masked, keeping the most confident cell of each conflict as an anchor, and re-predicted. If the clash count stops falling for two rounds, escalate: re-mask the whole conflicted unit, anchor included. Stop as soon as the board is clash-free.
3. **ReMDM-style remasking.** Re-mask a scheduled, confidence-weighted fraction of committed cells regardless of constraints, to test whether a generic schedule matches a targeted verifier.

```
all cells [MASK] --> forward pass: fill every cell --> exact clash check
                          ^                                  |
                          |                       clashes? --+-- no --> done
                          |                                  |
                          +-- re-mask clashes (keep anchor) <-+ yes
                              or escalate: re-mask whole unit
```

### Self-correcting fine-tune

The rule checker is told the rules of Sudoku. Standard MDM training only scores masked cells, so the model never learns to judge a digit already on the board. `src/train_selfcorrect.py` fine-tunes the trained model on boards that contain mistakes: half are the model's own one-shot fill, half have up to 20 percent of cells replaced by random wrong digits, with a random fraction masked on top. The loss asks for the correct digit at every solution cell, so one forward pass learns to fill blanks, keep correct digits and overwrite wrong ones.

At decode time the model fills the board, reads it back, and rewrites any cell it predicts differently. It stops when nothing changes or when it is at least tau = 0.95 confident in every cell. The ground-truth solution is used only for scoring.

## Results

500 held-out puzzles, exact match to the unique solution. NFE is the number of model forward passes; for the corrector it is the mean number actually used, since it stops early on clash-free boards. Full tables: [`results/RESULTS.md`](results/RESULTS.md).

### Forward passes

| NFE budget | confidence | corrector (mean NFE) | corrector, no escalation | ReMDM |
|---:|---:|---:|---:|---:|
| 1 | 46.6% | 46.6% (1.00) | 46.6% (1.00) | 46.6% |
| 2 | 78.0% | 89.2% (1.53) | 89.2% (1.53) | 76.8% |
| 3 | 91.0% | 94.6% (1.64) | 94.6% (1.64) | 83.4% |
| 4 | 96.0% | 96.4% (1.70) | 95.4% (1.70) | 89.8% |
| 6 | 99.4% | 98.2% (1.76) | 95.4% (1.79) | 94.0% |
| 10 | 100.0% | 98.8% (1.81) | 95.4% (1.97) | 96.4% |

Fewest forward passes to reach a target solve rate:

| target | baseline NFE | corrector mean NFE | speedup |
|---|---:|---:|---:|
| 90% | 3 | ~1.5 | ~2.0x |
| 95% | 4 | ~1.6 | ~2.4x |
| 98.8% | 6 | ~1.8 | ~3.3x |

Without escalation the corrector plateaus at 95.4 percent: on a few boards the more confident cell of a clash is the wrong one, and keeping it as an anchor deadlocks the repair. ReMDM's untargeted remasking stays below the baseline, so the gain comes from targeting the actual violations. Residual clashes per NFE are plotted in [`results/fig_clashes.png`](results/fig_clashes.png).

### Wall-clock on the GPU

RTX 4070 SUPER, every forward pass followed by `torch.cuda.synchronize()`, other GPU jobs paused (`src/bench_compare.py`).

| | baseline (T = 6) | rule checker | self-correcting (tau = 0.95) |
|---|---:|---:|---:|
| solved exactly | 99.4% | 98.8% | **99.8%** |
| median ms / puzzle (batch 1) | 6.07 | 2.07 | **1.79** |
| p95 ms / puzzle | 6.25 | 4.18 | **2.67** |
| mean forward passes | 6 | **1.79** | 2.00 |
| all 500, batches of 100 | 1.08 s | 1.42 s | **0.35 s** |

The self-correcting model is the most accurate and the fastest. It is faster per puzzle than the rule checker despite slightly more passes because nothing runs on the CPU between passes. In batches the rule checker is slower than the baseline: a batch waits for its slowest puzzle and clash repair runs on the CPU. Part of the self-correcting model's batch advantage comes from its decoder dropping finished boards from the batch, which the rule-checker decoder does not.

### Self-correction without a checker

Training progress of the fine-tune (stop when a pass changes nothing):

| step | 1 pass | 2 | 3 | 4 | 6 | mean passes |
|---:|---:|---:|---:|---:|---:|---:|
| 0 (original model) | 46.6% | 77.8% | 86.4% | 88.8% | 90.0% | 3.04 |
| 1000 | 43.2% | 96.2% | 98.8% | 99.4% | 99.8% | 2.62 |
| 5000 | 47.2% | 96.6% | 99.4% | 99.6% | 99.8% | 2.57 |

Confidence stop at step 5000:

| tau | solved | mean passes |
|---|---:|---:|
| none | 99.8% | 2.57 |
| 0.99 | 99.8% | 2.11 |
| 0.95 | 99.8% | 2.00 |
| 0.90 | 99.6% | 1.92 |
| 0.80 | 98.0% | 1.80 |

The fine-tune reached this in 5,000 steps (~40 min on a shared GPU). A training-free alternative (`src/selfcheck.py`) hides each filled cell and lets the original model re-predict it: it flags 91.5 percent of wrong cells, including 7 of 32 that break no rule, and solves 97.2 percent at ~3.2 passes, behind the rule checker because every board pays for the check pass.

### Across puzzles

One 6M model per task from the paper, baseline decoder. Solve rate at a single forward pass:

| task | 1-pass solve | ceiling | passes to saturate |
|---|---:|---:|---:|
| Countdown-4 | 13.6% | ~56% | ~32 |
| Sudoku | 46.6% | 100% | ~10 |
| Countdown-3 | 60.8% | ~82% | ~8 |
| 3-SAT (5 variables) | 78.4% | ~87% | > 8 |
| Path planning | 98.0% | 100% | 4 |

<p align="center"><img src="results/fig_tasks.png" width="620" alt="Solve rate versus forward passes for five reasoning tasks" /></p>

Tolerance to parallel decoding tracks how tightly the output tokens are coupled. A long arithmetic chain and a dense grid break hardest when many tokens commit at once; a short SAT assignment or planning path barely feels it. The sharpest contrast is within one family: adding one number (Countdown-3 to Countdown-4) drops single-pass solve from 61 to 14 percent and the ceiling from 82 to 56 percent. Clash repair pays off exactly where coupling is tight.

### Scale

An 85M-parameter Sudoku model (14x larger, ~20 epochs, deliberately undertrained):

| NFE | 2 | 3 | 4 | 6 | 10 | 14 |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 10.2% | 31.2% | 48.0% | 72.2% | 87.0% | 97.8% |
| corrector | 36.0% | 54.2% | 61.4% | 66.2% | 76.6% | 77.2% |
| corrector, no escalation | 36.0% | 54.2% | 61.4% | 62.8% | 62.8% | 62.8% |

The low-NFE advantage and the escalation benefit both transfer to 14x scale. The undertrained model caps the corrector at ~77 percent because its re-predictions are not yet reliable: the corrector multiplies a model's competence rather than replacing it. Figure: [`results/fig_s85_pareto.png`](results/fig_s85_pareto.png).

## Demo

Static pages in `demo/`, no GPU needed: run `./run.sh demo` and open http://localhost:8000, open the files directly in a browser (data is bundled), or host the folder as a static site.

- `demo/compare.html`: races the baseline, the rule checker and the self-correcting model on timings measured on the RTX 4070 SUPER, with a scoreboard.
- `demo/speed.html`: one puzzle in slow motion with every forward pass placed at its real time, all 500 test puzzles at real speed, and a histogram of per-puzzle solve time.
- `demo/index.html`: replays recorded decoding traces on two boards side by side, cells flashing green as they commit and red when they clash, with a live NFE counter.
- `demo/path.html`: the path-planning corrector backtracking and rerouting invalid one-shot paths.

## Repository layout

| path | contents |
|---|---|
| `src/model_io.py` | load the upstream checkpoint and tokenizer; one forward pass with the training-time position shift |
| `src/data.py` | test-set loader, 164-token input construction |
| `src/sudoku_utils.py` | exact clash detection (NumPy and batched Torch), anchored re-mask, unit escalation |
| `src/decoding.py` | `decode()` (confidence, rule, ReMDM tracks) and `decode_corrector()` |
| `src/evaluate.py` | NFE sweep, solve and clash rates per track |
| `src/bench_speed.py` | wall-clock benchmark: batch-1 latency, traces, batched throughput |
| `src/train_selfcorrect.py` | self-correcting fine-tune |
| `src/bench_compare.py` | three-way GPU benchmark |
| `src/selfcheck.py` | training-free self-check |
| `src/tasks.py`, `src/generic_decode.py`, `src/evaluate_tasks.py` | cross-task study (Countdown, 3-SAT, path) |
| `src/path_corrector.py`, `src/export_path_traces.py`, `src/export_traces.py` | path corrector and demo traces |
| `src/plot_results.py`, `src/plot_tasks.py` | figures |
| `setup.sh`, `run.sh`, `Makefile` | one-command setup and a single entry point for every experiment |
| `scripts/` | training, evaluation and benchmark scripts called by `run.sh` |
| `demo/` | static HTML/JS visualizers and bundled traces |
| `results/` | sweep JSON, figures, [`RESULTS.md`](results/RESULTS.md) |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/PROJECT_LOG.md`](docs/PROJECT_LOG.md) | diagrams; what was built, in order |
| [`docs/PLAN.md`](docs/PLAN.md), [`docs/research-notes.md`](docs/research-notes.md) | plan; prior work with verified citations |

## Reproduction

After [Installation](#installation), every experiment is one `run.sh` command (or the matching `make` target):

```bash
./run.sh train         # 6M Sudoku model, ~6 h on one 12 GB GPU
./run.sh eval          # NFE sweep for all decoders, figures, demo traces
./run.sh speed         # wall-clock benchmark -> demo/speed.json
./run.sh selfcorrect   # self-correcting fine-tune, 5,000 steps, ~40 min
./run.sh compare       # three-way benchmark -> demo/compare.json
./run.sh selfcheck     # training-free self-check
./run.sh tasks         # cross-task sweeps (needs a model per task under output/<task>)
./run.sh all           # train -> eval -> speed -> selfcorrect -> compare
```

Extra arguments are passed to the underlying script, for example `./run.sh selfcorrect --steps 1000`. `./run.sh help` lists every command. `DIFFVSAR_ROOT`, `PY` and `CKPT` override the upstream clone, the Python interpreter and the checkpoint.

Run benchmarks on an otherwise idle GPU; another job sharing it inflates and skews the times. The upstream trainer calls `init_process_group('nccl')` unconditionally, so `scripts/train_sudoku.sh` sets up a one-process group.

## Limitations

- Accuracy on Sudoku is saturated; the contribution is speed at matched accuracy, not a higher ceiling.
- Rule-guided clash repair needs an exact verifier, which Sudoku has and most generation tasks do not. The self-correcting fine-tune removes this requirement but was only trained for Sudoku.
- In batches the rule checker is slower than the baseline because clash repair runs on the CPU and a batch waits for its slowest puzzle.
- The 85M model is undertrained (~20 epochs); a fully trained one needs ~56 h on one 12 GB GPU and was out of scope.
- Countdown-3 and 3-SAT were trained on 50k-example subsets, so their ceilings partly reflect undertraining. 3-SAT exact match undercounts, since a formula can have several satisfying assignments.
- All timings are from one RTX 4070 SUPER.

## Acknowledgements

Built on Ye et al., *Beyond Autoregression: Discrete Diffusion for Complex Reasoning and Planning* (arXiv [2410.14157](https://arxiv.org/abs/2410.14157)) and its code and data at [HKUNLP/diffusion-vs-ar](https://github.com/HKUNLP/diffusion-vs-ar). Correction methods draw on ReMDM (arXiv [2503.00307](https://arxiv.org/abs/2503.00307)), DDPD (arXiv [2410.06264](https://arxiv.org/abs/2410.06264)) and Fast-dLLM (arXiv [2505.22618](https://arxiv.org/abs/2505.22618)); see [`docs/research-notes.md`](docs/research-notes.md). Compute provided through GenAI @ Cornell (J.D. Krasnick).

## Authors

GenAI @ Cornell: Avinash Senthil (lead), Mihir Joshi, Dhruv Mandalik, Alexei Manuel.
