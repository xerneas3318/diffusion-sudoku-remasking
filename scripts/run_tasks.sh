#!/usr/bin/env bash
# Run the cross-task speed sweeps (path / countdown / 3-SAT) + the path corrector + cross-task plot.
# Expects trained models under $DIFFVSAR_ROOT/output/<task>/.
set -e
: "${DIFFVSAR_ROOT:=$HOME/genai/diffusion-vs-ar}"
export DIFFVSAR_ROOT
PY=${PY:-$DIFFVSAR_ROOT/.venv/bin/python}
CFG=$DIFFVSAR_ROOT/model_config_tiny
O=$DIFFVSAR_ROOT/output
cd "$(dirname "$0")/../src"

run () {  # task ckpt_dir extra_args...
  local task=$1 ckpt=$2; shift 2
  if [ -f "$ckpt/pytorch_model.bin" ]; then
    "$PY" evaluate_tasks.py --task "$task" --ckpt "$ckpt" --model_cfg "$CFG" "$@"
  else
    echo "skip $task (no trained model at $ckpt)"
  fi
}

run path  "$O/path"  --n 500 --batch 200 --T 1,2,3,4,5,6,8,10,20 \
    --tracks confidence,corrector,remdm --out ../results/sweep_path.json
run cd4   "$O/cd4"   --n 500 --batch 200 --T 1,2,3,4,6,8,12,20,32 \
    --tracks confidence,remdm --out ../results/sweep_cd4.json
run 3sat5 "$O/3sat5" --n 500 --batch 100 --T 1,2,3,4,6,8,10 \
    --tracks confidence,remdm --out ../results/sweep_3sat5.json

SWEEPS=""
for t in path cd4 3sat5; do [ -f ../results/sweep_$t.json ] && SWEEPS="$SWEEPS ../results/sweep_$t.json"; done
[ -n "$SWEEPS" ] && "$PY" plot_tasks.py --sweeps $SWEEPS --out ../results/fig_tasks.png
echo "done."
