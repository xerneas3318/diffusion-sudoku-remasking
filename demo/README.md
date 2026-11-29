# Demos

Static, dependency-free visualizers that replay recorded decoding traces (no model runs in the
browser). Open the HTML files directly, or host this folder as a static site.

- **`index.html` — Sudoku.** Two grids side by side (baseline confidence schedule vs the rule-guided
  clash-repair corrector). Cells flash green as they commit, red when they clash; watch the corrector
  commit everything at once and then fix its own clashes in far fewer forward passes. Data: `traces.js`.

- **`path.html` — path planning.** Graph animation: the model proposes a whole path in one shot, the
  verifier flags a broken edge, and the corrector backtracks and re-routes. Data: `path_traces.js`.
  The trained path model solves 98% in one forward pass, so these traces are drawn from the ~2% of
  cases where the one-shot path starts invalid and the corrector has something to fix. Regenerate
  with `src/export_path_traces.py`.

Regenerate traces with `scripts/run_eval.sh` (Sudoku) and `src/export_path_traces.py` (path).
