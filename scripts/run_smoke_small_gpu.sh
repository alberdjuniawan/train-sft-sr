#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  source "$REPO_ROOT/.env"
  set +a
fi

resolve_python() {
  if [[ -n "${PYTHON_BIN:-}" && -x "${PYTHON_BIN:-}" ]]; then
    echo "$PYTHON_BIN"
  elif [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    echo "${VIRTUAL_ENV}/bin/python"
  elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    echo "$REPO_ROOT/.venv/bin/python"
  else
    command -v python3
  fi
}

PYTHON_BIN="$(resolve_python)"
PREPARED_DIR="${PREPARED_DIR:-$REPO_ROOT/data/prepared}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/smoke}"
RUN_NAME="${RUN_NAME:-smoke-small-gpu-$(date +%Y%m%d-%H%M%S)}"
MAX_LENGTH="${MAX_LENGTH:-4096}"
MAX_STEPS="${MAX_STEPS:-10}"
EVAL_STEPS="${EVAL_STEPS:-5}"
WANDB_MODE="${WANDB_MODE:-disabled}"

mkdir -p "$REPO_ROOT/logs"
LOG_FILE="$REPO_ROOT/logs/${RUN_NAME}.log"

echo "[$(date '+%F %T')] Smoke test GPU kecil ($RUN_NAME) -> log: $LOG_FILE"
"$PYTHON_BIN" -u "$REPO_ROOT/src/train.py" \
  --prepared-dir "$PREPARED_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --profile small_gpu \
  --model Qwen/Qwen3.5-0.8B \
  --run-name "$RUN_NAME" \
  --max-length "$MAX_LENGTH" \
  --max-steps "$MAX_STEPS" \
  --eval-steps "$EVAL_STEPS" \
  --smoke-test \
  --smoke-filter-overlong \
  --allow-torch-attention \
  --wandb-mode "$WANDB_MODE" \
  --log-file "$LOG_FILE" \
  "$@" 2>&1 | tee "$LOG_FILE"
