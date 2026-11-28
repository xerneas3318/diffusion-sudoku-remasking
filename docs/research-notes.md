# Research notes

Prior work and how it maps onto this project. arXiv IDs below were verified against the actual
papers.

## The base model — Ye et al. 2024 (arXiv 2410.14157), HKUNLP/diffusion-vs-ar
- Masked (absorbing-state) discrete diffusion. Training noises only the answer span: each answer
  token is replaced by `[MASK]` with probability `(t+1)/T`. Loss is cross-entropy over masked
  positions with two reweightings — a focal "harder-token" term `α(1−e^{−L})^γ·L` and a time weight
  `(T−t)` (linear) — their Multi-Granularity Diffusion Modeling (MGDM) objective.
- Sudoku is 81 digit tokens (0 = blank), char-level tokenizer, `[MASK]` = absorbing token. Sequence
  = givens(81) + `[SEP]` + solution(81) + `[EOS]`; only the solution span is denoised.
- **Decoding already does confidence remasking.** Each step recomputes the whole board and re-masks
  the lowest-confidence `rate = t/T` fraction — previously-committed cells can be re-masked. So our
  contribution is a better *correction rule*, not remasking from scratch.
- **NFE = number of diffusion steps**, a pure inference knob: decode at any number of steps without
  retraining. Accuracy = exact match to the ground-truth solution (not an independent validity
  check), so we keep unique-solution puzzles.

## Remasking / correction methods
- **ReMDM** — *Remasking Discrete Diffusion Models with Inference-Time Scaling*, Wang, Schiff,
  Sahoo, Kuleshov (arXiv **2503.00307**). Adds a remasking step to the sampler: committed tokens are
  sent back to `[MASK]` with probability `σ_t` under a capped schedule, giving the model repeated
  self-correction passes. Our Track 3 is a lightweight version (confidence-weighted, decaying noise).
  Caveat: ReMDM assumes a model trained to refine full sequences; a vanilla MDM is mildly
  out-of-distribution under remasking, but in practice it still works (Fast-dLLM shows training-free
  remasking is fine).
- **DDPD** — *Think While You Generate: Discrete Diffusion with Planned Denoising*, Liu et al.
  (arXiv **2410.06264**, ICLR 2025). Splits generation into a planner that predicts which tokens are
  "noise" (wrong) and a denoiser that fixes them. A planner head trained on real solve trajectories
  can flag **wrong-but-locally-consistent** cells — exactly the blind spot our exact verifier
  misses. This is our proposed fix for the ~95% plateau.
- **Fast-dLLM** — *Training-free Acceleration of Diffusion LLM via KV Cache and Parallel Decoding*,
  Wu et al. (arXiv **2505.22618**). Commit only cells whose confidence exceeds a threshold (default
  τ = 0.9); the adaptive, many-cells-when-easy commit rule behind Track 1.

## How each maps to our tracks
- **Track 1 (confidence):** Fast-dLLM / the paper's own top-k remasking. Reliable floor, not novel.
- **Track 2 (rule-guided clash repair):** the novel contribution — use Sudoku's exact, free
  row/col/box violation count as the correction signal, keeping the higher-confidence anchor of each
  clash. Targets the precise error parallel decoding introduces; biggest safe increase in cells per
  step. Blind spot: locally-consistent wrong cells (hence the DDPD roadmap item).
- **Track 3 (ReMDM scheduled):** generic schedule, no verifier; our generalization check. Empirically
  worse than targeting on Sudoku.

## Metric design (speed)
- Cost = NFE (forward passes). Primary = NFE@target; full solve-vs-NFE Pareto is the headline figure;
  clash trajectory V(G) per step is the diagnostic and drives both Track 2 and the visual.
- Critical pre-check: confirm the baseline actually breaks at high parallelism before investing in
  correction — done (gap is at NFE 2–5 on the 6M model).

## Open citations to re-verify before anything is published
All IDs above were checked, but the fast-moving 2026 diffusion-LM literature adds remasking/parallel
papers weekly — re-run a novelty scan before a blog post or writeup claims priority for the
constraint-guided corrector.
