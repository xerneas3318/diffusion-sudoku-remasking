# Project plan

## Question
Masked diffusion LMs unmask many positions per step and sample each independently, so committing
dependent cells together produces clashes. More steps = fewer cells/step = fewer clashes = slower.
**Does a correction / remasking rule let us commit more cells per step (fewer forward passes) while
still solving?** Sudoku makes the failure exact and countable and gives a clean visual.

## Why Sudoku, why speed
The base model (Ye et al. 2024, arXiv 2410.14157) already solves Sudoku ~100%, so accuracy is
saturated — there is nothing left to win on correctness. We therefore measure **decoding speed**:
the number of model forward passes (NFE) to solve. NFE is a pure inference knob (the model trains on
continuous diffusion time, so we can decode at any number of steps without retraining).

## Speed metric
- **Cost = NFE** (one forward pass per step). Honest and hardware-independent; it charges a
  remask-then-redecode step a full pass even though it commits no net new cell, so a correction
  method only "wins" if it reaches the target accuracy in *fewer total passes*.
- **Primary:** NFE@target — the fewest forward passes to reach a target exact-solve rate (we report
  90/95/99%). Secondary: the full solve-rate-vs-NFE Pareto; mean residual clashes; for the corrector,
  the **mean NFE actually used** (it early-stops when a board is clash-free).
- **Clash count** V(G) = Σ over the 27 units (9 rows + 9 cols + 9 boxes) of C(c,2) for each repeated
  value; a cell is "clashing" if it shares its digit with another filled cell in any of its units.
  Solved = all 81 filled, zero clashes, givens preserved, and (primary metric) exact match to the
  unique ground-truth solution.

## First experiment — confirm the gap (done)
Swept the baseline's parallelism up until it breaks: solve rate 0.47 / 0.78 / 0.91 / 0.96 / 0.99 at
NFE 1/2/3/4/5. The interesting regime is NFE 2–5, where clashes appear and correction can help.
(Had the gap not opened on the 6M model we'd shrink the model or use harder puzzles.)

## Tracks
1. **Confidence** — baseline; the paper's top-k schedule (commit high-confidence, re-mask the rest).
2. **Rule-guided clash repair** (headline) — commit all cells in one pass, then each round re-mask
   only the cells in a row/col/box duplicate (keep the higher-confidence anchor per conflict) and
   re-predict them conditioned on everything else. Exact, domain-specific, zero extra pass cost.
3. **ReMDM-style scheduled remasking** — re-mask a scheduled, confidence-weighted fraction each step
   regardless of constraints; tests whether a generic schedule matches the verifier.

## Result & limitation
Rule-guided repair reaches **98.8% exact-solve at ~1.8 mean NFE** vs ~6 for the baseline (~3.3×
fewer passes). The keep-one-anchor rule alone plateaus at 95.4% (a few boards get stuck when the
higher-confidence cell of a clash is the wrong one); an **escalation** step — when a board stops
improving, re-mask the whole conflicted unit (anchor included) and re-predict it jointly — escapes
the deadlock and lifts the ceiling to 98.8%. The last ~1% are hard clashes / clash-free-but-wrong
boards a verifier can't localize.

## Roadmap
- **Close the plateau with a learned planner (DDPD, arXiv 2410.06264):** a tiny head predicting
  P(cell is wrong) from real solve trajectories can flag locally-consistent-but-wrong cells that the
  verifier misses. Shares the backbone → ~free at inference. Needs a short training run.
- **Hybrid:** rule-guided repair, then a few confidence-schedule steps to break ties the verifier
  can't — likely recovers the last few percent toward 99%.
- **Second puzzle:** the repo's Minimal Planning / path task (reuses an existing checkpoint, cheap
  "broken edge" violation, best plan-and-backtrack visual). 3-SAT is the rigor-max backup (same CSP
  structure, cleanest violation; the rule-guided code generalizes almost verbatim).
- **Scale:** rerun on the 85M model to check whether the speed gap and the corrector's advantage
  persist at larger scale.
- **Deliverable:** live visual demo on the club site + a blog post, headline figure = solve-rate vs
  NFE with the corrector pushed up-and-left of the baseline.
