# Architecture, training and decoding

This page explains how the whole project fits together: the model, how it was trained, the two
decoders we compare, the evaluation and speed harness, and the hardware it all ran on. Diagrams are
Mermaid, so they render directly on GitHub.

## 1. The pipeline at a glance

```mermaid
flowchart LR
    subgraph upstream["HKUNLP/diffusion-vs-ar (upstream)"]
        D[("sudoku_train<br/>100k puzzles")]
        TR["train_bash.py<br/>--stage mdm"]
    end
    subgraph gpu["archy: RTX 4070 SUPER, 12 GB"]
        CK[("checkpoint<br/>output/sudoku/full<br/>5.5M params")]
    end
    subgraph ours["this repo (src/)"]
        DEC["decoding.py<br/>baseline + corrector"]
        EV["evaluate.py<br/>NFE sweep"]
        BS["bench_speed.py<br/>wall-clock timing"]
        EX["export_traces.py"]
    end
    subgraph out["outputs"]
        R["results/<br/>sweeps + figures"]
        DM["demo/<br/>index.html, speed.html"]
    end
    D --> TR --> CK
    CK --> DEC
    DEC --> EV --> R
    DEC --> BS --> DM
    DEC --> EX --> DM
```

We reuse the upstream model code and trainer unchanged, so the weights and forward pass are
identical to the paper's (Ye et al., arXiv 2410.14157). Everything after the checkpoint is ours.

## 2. The model

A masked diffusion model (MDM) for Sudoku. The backbone is a small GPT-2 with its causal mask
switched off, so every token attends to every other token. It reads a partially masked board and
predicts a digit for every masked cell at once.

| | |
|---|---|
| Backbone | GPT-2, causal mask removed (bidirectional) |
| Layers / width / heads | 3 / 384 / 12 |
| Parameters | 5,532,672 (we call it "6M") |
| Vocabulary | 31 tokens (character tokenizer) |
| Sequence length | 164 |
| Precision | fp16 training, fp32 log-softmax at decode |

### Sequence layout

```mermaid
flowchart LR
    G["81 givens<br/>(0 = blank)"] --> S["[SEP]"] --> C["81 solution cells<br/>start as [MASK]"] --> E["[EOS]"]
    style G fill:#e9edf0,stroke:#6f7c8c,color:#14191e
    style S fill:#e9edf0,stroke:#6f7c8c,color:#14191e
    style C fill:#d6efec,stroke:#0b8a80,color:#14191e
    style E fill:#d6efec,stroke:#0b8a80,color:#14191e
```

Positions 0–81 (givens + `[SEP]`) are the fixed source and never masked. Positions 82–163 (the 81
cells + `[EOS]`) are the denoised span. Digit `d` is token `d + 5`; `[MASK]` is token 2.

### Forward pass

```mermaid
flowchart TB
    X["x_t: 164 token ids<br/>(some cells = [MASK])"] --> EMB["token + position embedding<br/>384-d"]
    EMB --> B1["Transformer block 1<br/>full (non-causal) self-attention, 12 heads + MLP"]
    B1 --> B2["Transformer block 2"]
    B2 --> B3["Transformer block 3"]
    B3 --> LN["final LayerNorm"] --> H["LM head (tied to embedding)<br/>31 logits per position"]
    H --> SH["shift by one position<br/>(position i predicted from state i-1, as in training)"]
    SH --> P["per cell: predicted digit + confidence (max log-prob)"]
```

One forward pass predicts all 81 cells in parallel. The question this project asks is how few of
these passes we can get away with.

## 3. Training

Training uses the upstream absorbing-state masked diffusion objective. Each example gets a random
noise level; that fraction of the solution cells is replaced with `[MASK]`, and the model is trained
to recover the original digits at the masked positions only.

```mermaid
flowchart LR
    A["puzzle + solution<br/>(164 tokens)"] --> T["sample step t ~ U{0..19}"]
    T --> Q["q_sample: mask each solution cell<br/>with prob (t+1)/20"]
    Q --> M["model(x_t)"]
    M --> L["cross-entropy on masked cells only"]
    L --> W["token reweighting<br/>alpha(1 - e^-loss)^gamma * loss<br/>alpha=0.25, gamma=1"]
    W --> TW["time reweighting (linear)<br/>weight = 20 - t"]
    TW --> O["mean over masked tokens<br/>AdamW step"]
```

Because the model is trained across every noise level, it can be decoded with any number of steps
at inference. That is what makes "how many forward passes do we need" a pure decoding question with
no retraining.

| Setting | Value |
|---|---|
| Data | `sudoku_train`, 100k puzzles (upstream data bundle) |
| Effective batch | 1024 (256 × 4 gradient accumulation) |
| Optimizer / LR | AdamW, 1e-3, cosine schedule, 1% warmup |
| Diffusion steps | 20 |
| Epochs / steps | ~298 epochs / 29,100 steps |
| Final training loss | 0.0031 |
| Wall-clock | 5.9 h on one RTX 4070 SUPER (fp16) |
| Command | `scripts/train_sudoku.sh` |

Upstream pins torch 1.13, which does not run on Ada GPUs; the working stack is torch 2.4.1 + CUDA
12.1 (see `requirements.txt`). The trainer always calls `init_process_group('nccl')`, so the script
sets up a one-process group.

The other puzzles in the cross-task study (Countdown-3/4, 3-SAT, path planning) use the same
architecture and trainer, one model per task. The 85M scale check uses the larger upstream
`model_config`.

## 4. Decoding: the two methods we race

### Baseline: confidence schedule (upstream top-k decoder)

```mermaid
flowchart TB
    S0["all 81 cells = [MASK]"] --> F["forward pass"]
    F --> K["keep the most confident cells<br/>(fraction 1 - t/T), re-mask the rest"]
    K --> Q{"t = 0?"}
    Q -- no --> F
    Q -- yes --> OUT["board"]
```

With T = 6 it commits about 14 more cells per pass and always spends exactly 6 passes. Squeezing
more cells into each pass makes dependent cells clash (two 5s in a row), and accuracy drops: 47% at
1 pass, 78% at 2, 99.4% at 6.

### Ours: commit everything, repair the clashes

```mermaid
flowchart TB
    S0["all 81 cells = [MASK]"] --> F["forward pass:<br/>fill every masked cell"]
    F --> V["exact Sudoku check:<br/>find cells that repeat a digit<br/>in a row, column or 3x3 box"]
    V --> C{"any clashes?"}
    C -- no --> DONE["done: stop early"]
    C -- yes --> ST{"clash count stopped<br/>going down for 2 rounds?"}
    ST -- no --> AN["re-mask clashing cells,<br/>keep the most confident cell<br/>of each conflict as an anchor"]
    ST -- yes --> ES["escalate: re-mask the whole<br/>conflicted row/column/box,<br/>anchor included"]
    AN --> F
    ES --> F
```

The verifier is exact and costs nothing next to a forward pass, so the corrector can fill the whole
board in the first pass and only pay for extra passes on the cells that actually broke a rule. About
half the boards are clean after one pass; most of the rest are fixed after a second.

Escalation matters: without it, keeping the anchor alone plateaus at 95.4%, because sometimes the
more confident cell of a clash is the wrong one. Re-masking the whole unit lifts the ceiling to
98.8%.

A third track, ReMDM-style stochastic remasking (no verifier), is implemented in `decode()` as
`track="remdm"`. It does worse than the baseline here, which shows the gain comes from targeting the
actual violations.

## 5. Measuring speed

Two speed measures, both reported:

- **Forward passes (NFE).** Hardware-independent. `src/evaluate.py` sweeps the pass budget and
  records exact-solve rate; for the corrector it records the mean number of passes actually used.
- **Wall-clock on the GPU.** `src/bench_speed.py` wraps the model call so every forward pass is
  followed by `torch.cuda.synchronize()` and timestamped. It warms up first, then times every test
  puzzle alone (batch 1), records step-by-step traces for the demo, and times batched throughput.

```mermaid
sequenceDiagram
    participant P as Python (decoder loop)
    participant G as RTX 4070 SUPER
    P->>G: forward pass (164 tokens)
    G-->>P: logits
    Note over P: synchronize + timestamp
    P->>P: argmax, clash check, pick cells to re-mask (CPU)
    P->>G: next forward pass (only if clashes remain)
```

## 6. Code map

| File | Role |
|---|---|
| `src/model_io.py` | Load the upstream `DiffusionModel` + tokenizer; one forward pass with the training-time position shift |
| `src/data.py` | Read the test CSV; build the 164-token inputs |
| `src/sudoku_utils.py` | Clash detection (NumPy and batched Torch), anchored re-mask, unit escalation, solve checks |
| `src/decoding.py` | `decode()` (confidence / rule / remdm tracks) and `decode_corrector()` |
| `src/evaluate.py` | NFE sweep → `results/sweep_*.json` |
| `src/bench_speed.py` | Wall-clock benchmark → `demo/speed.json` |
| `src/export_traces.py` | Step-by-step traces for `demo/index.html` |
| `src/plot_results.py`, `src/plot_tasks.py` | Figures in `results/` |
| `src/tasks.py`, `src/generic_decode.py`, `src/evaluate_tasks.py` | Cross-task study (Countdown, 3-SAT, path) |
| `src/path_corrector.py`, `src/export_path_traces.py` | Path-planning corrector and its demo traces |

## 7. Hardware

Everything (training, sweeps, benchmarks) ran on one machine, `archy`: an RTX 4070 SUPER (12 GB),
Linux, PyTorch 2.4.1 + CUDA 12.1. Training runs were queued back to back on the single GPU with
shell scripts that wait for the previous checkpoint before starting the next run.
