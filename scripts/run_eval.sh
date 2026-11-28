#!/usr/bin/env bash
# Speed-metric sweep + figures + demo traces. Point DIFFVSAR_ROOT at the HKUNLP clone (for the
# tokenizer, model wrapper, and test CSV) and CKPT at a trained checkpoint dir.
set -e
: "${DIFFVSAR_ROOT:=$HOME/genai/diffusion-vs-ar}"
: "${CKPT:=$DIFFVSAR_ROOT/output/sudoku/full}"
: "${PY:=$DIFFVSAR_ROOT/.venv/bin/python}"
export DIFFVSAR_ROOT
cd "$(dirname "$0")/../src"

"$PY" evaluate.py --ckpt "$CKPT" --n 500 --batch 250 \
    --T 1,2,3,4,5,6,8,10 --tracks confidence,corrector,remdm \
    --out ../results/sweep_tiny6m.json

"$PY" plot_results.py --sweep ../results/sweep_tiny6m.json --out_prefix ../results/fig

"$PY" export_traces.py --ckpt "$CKPT" --scan 80 --keep 8 --out ../demo/traces.json
# bundle traces as a JS global so the demo works from file:// (no server needed)
printf 'window.TRACES = ' > ../demo/traces.js
cat ../demo/traces.json >> ../demo/traces.js
printf ';\n' >> ../demo/traces.js
echo "done: results/sweep_tiny6m.json, results/fig_*.png, demo/traces.js"
