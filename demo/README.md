# Demos

Static, dependency-free visualizers that replay recorded decoding traces (no model runs in the
browser). Open the HTML files directly, or host this folder as a static site.

- **`compare.html` — three-way race.** Baseline, rule checker and the self-correcting model
  (fine-tuned to fix its own mistakes, no rules) on timings measured on an RTX 4070 SUPER
  (`src/bench_compare.py`, raw numbers in `compare.json`). Scoreboard, one puzzle on a shared GPU
  clock, 500 puzzles at real speed, solve-time histogram, batch throughput.

- **`speed.html` — wall-clock race.** Baseline vs corrector on timings measured on an RTX 4070 SUPER
  (`src/bench_speed.py`, raw numbers in `speed.json`). One puzzle in slow motion on a shared GPU
  clock, all 500 test puzzles at real speed, a solve-time histogram, and the batched-throughput result.
  The numbers are embedded in the page, so it works from `file://`.

- **`index.html` — Sudoku.** Two grids side by side (baseline confidence schedule vs the rule-guided
  clash-repair corrector). Cells flash green as they commit, red when they clash; watch the corrector
  commit everything at once and then fix its own clashes in far fewer forward passes. Data: `traces.js`.

- **`path.html` — path planning.** Graph animation: the model proposes a whole path in one shot, the
  verifier flags a broken edge, and the corrector backtracks and re-routes. Data: `path_traces.js`.
  The trained path model solves 98% in one forward pass, so these traces are drawn from the ~2% of
  cases where the one-shot path starts invalid and the corrector has something to fix. Regenerate
  with `src/export_path_traces.py`.

Regenerate traces with `scripts/run_eval.sh` (Sudoku) and `src/export_path_traces.py` (path).
