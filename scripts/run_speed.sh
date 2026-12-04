#!/usr/bin/env bash
# Wall-clock benchmark (baseline vs corrector) on the local GPU -> demo/speed.json.
# Run on an otherwise idle GPU; another job sharing it will inflate and skew the times.
# demo/speed.html embeds a copy of these numbers; regenerate it from speed.json after re-running.
set -e
: "${DIFFVSAR_ROOT:=$HOME/genai/diffusion-vs-ar}"
: "${CKPT:=$DIFFVSAR_ROOT/output/sudoku/full}"
: "${PY:=$DIFFVSAR_ROOT/.venv/bin/python}"
export DIFFVSAR_ROOT
cd "$(dirname "$0")/../src"
"$PY" bench_speed.py --ckpt "$CKPT" --n 500 --baseline_T 6 --corrector_rounds 7 --batch 100 \
    --out ../demo/speed.json
