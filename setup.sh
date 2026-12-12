#!/usr/bin/env bash
# One-command setup: upstream code, Python 3.11 environment, dependencies and data.
#
#   ./setup.sh                 # everything, into ./third_party and ./.venv
#   ./setup.sh --no-data       # skip the ~1 GB data download
#   DIFFVSAR_ROOT=/path/to/diffusion-vs-ar ./setup.sh   # reuse an existing upstream clone
#
# Safe to re-run: finished steps are skipped.
set -euo pipefail

REPO="$(cd "$(dirname "$0")" && pwd)"
UPSTREAM_URL="https://github.com/HKUNLP/diffusion-vs-ar.git"
UPSTREAM_REV="6743981a4ba42062c95279e590f3991de3985581"   # pinned upstream commit
DATA_ID="1b0OIlYL76rVVuNYIfIb-L_Ptdg6k_y0c"                 # upstream Google Drive data bundle
ROOT="${DIFFVSAR_ROOT:-$REPO/third_party/diffusion-vs-ar}"
VENV="$REPO/.venv"
GET_DATA=1
[ "${1:-}" = "--no-data" ] && GET_DATA=0

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die() { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# 1. upstream code (model definition, tokenizer, trainer)
say "Upstream code: $ROOT"
if [ -d "$ROOT/src/llmtuner" ]; then
  echo "already present"
else
  command -v git >/dev/null || die "git is required"
  git clone --quiet "$UPSTREAM_URL" "$ROOT"
  git -C "$ROOT" checkout --quiet "$UPSTREAM_REV"
fi

# 2. Python 3.11 virtual environment (the pinned stack has no wheels for 3.12+)
say "Python environment: $VENV"
if [ -x "$VENV/bin/python" ]; then
  echo "already present ($("$VENV/bin/python" --version))"
elif command -v uv >/dev/null; then
  uv venv --quiet --python 3.11 --seed "$VENV"
elif command -v python3.11 >/dev/null; then
  python3.11 -m venv "$VENV"
else
  die "Python 3.11 not found. Install it (or install uv: https://docs.astral.sh/uv/) and re-run."
fi
PY="$VENV/bin/python"
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version' \
  || die "$VENV is not Python 3.11; delete it and re-run"

# 3. dependencies (requirements.txt points pip at the CUDA 12.1 PyTorch wheels)
say "Dependencies"
if command -v uv >/dev/null; then
  # unsafe-best-match lets uv take torch from the PyTorch index and everything else from PyPI
  uv pip install --quiet --python "$PY" --index-strategy unsafe-best-match -r "$REPO/requirements.txt"
else
  "$PY" -m pip install --quiet --upgrade pip
  "$PY" -m pip install --quiet -r "$REPO/requirements.txt"
fi
"$PY" - <<'EOF'
import torch
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (training and benchmarks need a CUDA GPU)"
print(f"torch {torch.__version__}, GPU: {gpu}")
EOF

# 4. data bundle (train/test splits for every task)
if [ "$GET_DATA" = 1 ]; then
  say "Data: $ROOT/data"
  if [ -f "$ROOT/data/sudoku_test.csv" ]; then
    echo "already present"
  else
    TMP="$(mktemp -d)"
    trap 'rm -rf "$TMP"' EXIT
    "$VENV/bin/gdown" --quiet "$DATA_ID" -O "$TMP/data.zip"
    # Extract, then copy the folder that holds sudoku_test.csv into $ROOT/data.
    "$PY" - "$TMP/data.zip" "$TMP/x" "$ROOT/data" <<'EOF'
import os, shutil, sys, zipfile
zpath, xdir, dest = sys.argv[1:]
zipfile.ZipFile(zpath).extractall(xdir)
src = next((d for d, _, fs in os.walk(xdir) if "sudoku_test.csv" in fs), None)
if src is None:
    sys.exit("sudoku_test.csv not found in the data bundle")
shutil.copytree(src, dest, dirs_exist_ok=True)
print("extracted to", dest)
EOF
  fi
fi

say "Done"
cat <<EOF
Next:
  ./run.sh check      # verify the setup
  ./run.sh demo       # open the interactive demos (no GPU needed)
  ./run.sh train      # train the Sudoku model (~6 h on one 12 GB GPU)
  ./run.sh help       # all commands
EOF
[ "$ROOT" != "$REPO/third_party/diffusion-vs-ar" ] && echo "(export DIFFVSAR_ROOT=$ROOT before using run.sh)"
exit 0
