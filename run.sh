#!/usr/bin/env bash
# Single entry point for every experiment. Run ./setup.sh first.
#
#   ./run.sh <command> [extra args passed to the underlying script]
#
# Commands, in the order you would normally run them:
#   check        verify Python, GPU, upstream code, data and checkpoints
#   demo         serve the interactive demos at http://localhost:8000 (no GPU needed)
#   train        train the 6M Sudoku diffusion model           (~6 h, one 12 GB GPU)
#   eval         NFE sweep for all decoders + figures + demo traces
#   speed        wall-clock benchmark: baseline vs rule checker
#   selfcorrect  fine-tune the self-correcting model, 5,000 steps (~40 min)
#   compare      three-way benchmark: baseline vs rule checker vs self-correcting
#   selfcheck    training-free self-check
#   tasks        cross-task sweeps (needs models trained under $DIFFVSAR_ROOT/output/<task>)
#   all          train -> eval -> speed -> selfcorrect -> compare
#
# Environment overrides: DIFFVSAR_ROOT (upstream clone), PY (python), CKPT, PORT.
set -euo pipefail

REPO="$(cd "$(dirname "$0")" && pwd)"

# Locate the upstream clone: explicit env var, then ./third_party, then the original author's path.
if [ -z "${DIFFVSAR_ROOT:-}" ]; then
  for d in "$REPO/third_party/diffusion-vs-ar" "$HOME/genai/diffusion-vs-ar"; do
    [ -d "$d/src/llmtuner" ] && { DIFFVSAR_ROOT="$d"; break; }
  done
fi
DIFFVSAR_ROOT="${DIFFVSAR_ROOT:-$REPO/third_party/diffusion-vs-ar}"
if [ -z "${PY:-}" ]; then
  PY="$REPO/.venv/bin/python"
  [ -x "$PY" ] || PY="$DIFFVSAR_ROOT/.venv/bin/python"
fi
CKPT="${CKPT:-$DIFFVSAR_ROOT/output/sudoku/full}"
SELF_CKPT="$DIFFVSAR_ROOT/output/sudoku_selfcorrect"
export DIFFVSAR_ROOT PY CKPT
export PATH="$(dirname "$PY"):$PATH"   # train_sudoku.sh calls plain `python`

die() { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }
need_env()  { [ -x "$PY" ] || die "no Python environment found; run ./setup.sh"; }
need_data() { [ -f "$DIFFVSAR_ROOT/data/sudoku_test.csv" ] || die "no data in $DIFFVSAR_ROOT/data; run ./setup.sh"; }
need_ckpt() { [ -f "$1/pytorch_model.bin" ] || die "no trained model at $1; run ./run.sh $2 first"; }
help() { sed -n '2,/^set -euo/{/^set -euo/d;s/^# \{0,1\}//;p}' "$0"; }

cmd="${1:-help}"; shift || true
case "$cmd" in
  check)
    need_env
    echo "upstream: $DIFFVSAR_ROOT"; echo "python:   $PY"
    cd "$REPO/src"
    "$PY" - <<'EOF'
import os, torch
root = os.environ["DIFFVSAR_ROOT"]
ok = lambda b: "ok" if b else "MISSING"
print(f"torch:    {torch.__version__}")
print(f"GPU:      {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (demo only)'}")
try:
    import model_io  # noqa: F401  (puts upstream src on sys.path)
    from llmtuner.tuner.mdm.model import DiffusionModel  # noqa: F401
    print("upstream: ok")
except Exception as e:
    print(f"upstream: FAILED ({e})")
print(f"data:     {ok(os.path.exists(os.path.join(root, 'data', 'sudoku_test.csv')))}")
for name, sub in [("model", "sudoku/full"), ("selfcorr", "sudoku_selfcorrect")]:
    p = os.path.join(root, "output", sub, "pytorch_model.bin")
    print(f"{name + ':':<10}{'ok' if os.path.exists(p) else 'not trained yet'}  ({p})")
EOF
    ;;
  demo)
    PORT="${PORT:-8000}"
    echo "Demos (Ctrl-C to stop):"
    for p in compare speed index path; do echo "  http://localhost:$PORT/$p.html"; done
    cd "$REPO/demo" && exec python3 -m http.server "$PORT" --bind 127.0.0.1
    ;;
  train)
    need_env; need_data
    bash "$REPO/scripts/train_sudoku.sh" "$@"
    ;;
  eval)
    need_env; need_data; need_ckpt "$CKPT" train
    bash "$REPO/scripts/run_eval.sh" "$@"
    ;;
  speed)
    need_env; need_data; need_ckpt "$CKPT" train
    bash "$REPO/scripts/run_speed.sh" "$@"
    ;;
  selfcorrect)
    need_env; need_data; need_ckpt "$CKPT" train
    cd "$REPO/src" && "$PY" train_selfcorrect.py --init "$CKPT" --out "$SELF_CKPT" --steps 5000 "$@"
    ;;
  compare)
    need_env; need_data; need_ckpt "$CKPT" train; need_ckpt "$SELF_CKPT" selfcorrect
    cd "$REPO/src" && "$PY" bench_compare.py --orig "$CKPT" --self_ckpt "$SELF_CKPT" --tau 0.95 \
      --out ../demo/compare.json "$@"
    ;;
  selfcheck)
    need_env; need_data; need_ckpt "$CKPT" train
    cd "$REPO/src" && "$PY" selfcheck.py --ckpt "$CKPT" "$@"
    ;;
  tasks)
    need_env; need_data
    bash "$REPO/scripts/run_tasks.sh" "$@"
    ;;
  all)
    for c in train eval speed selfcorrect compare; do "$0" "$c"; done
    ;;
  help|-h|--help) help ;;
  *) help; die "unknown command: $cmd" ;;
esac
