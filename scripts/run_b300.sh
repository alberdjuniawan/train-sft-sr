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
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/runs}"
RUN_NAME="${RUN_NAME:-sft-mixed-tim2-tim5-b300}"
PROFILE="${PROFILE:-b300}"
RCLONE_REMOTE_DEST="${RCLONE_REMOTE_DEST:-}"
RCLONE_BWLIMIT="${RCLONE_BWLIMIT:-}"
RCLONE_LOG_INTERVAL="${RCLONE_LOG_INTERVAL:-180}"
SKIP_PRETOKENIZE="${SKIP_PRETOKENIZE:-0}"

IS_FG=0
EXTRA_ARGS=()
while (( $# > 0 )); do
  case "$1" in
    --fg) IS_FG=1; shift ;;
    --run-name) RUN_NAME="${2:?--run-name butuh nilai}"; shift 2 ;;
    --profile) PROFILE="${2:?--profile butuh nilai}"; shift 2 ;;
    --prepared-dir) PREPARED_DIR="${2:?--prepared-dir butuh nilai}"; shift 2 ;;
    --output-dir) OUTPUT_DIR="${2:?--output-dir butuh nilai}"; shift 2 ;;
    --rclone-dest) RCLONE_REMOTE_DEST="${2:?--rclone-dest butuh nilai}"; shift 2 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done
RCLONE_REMOTE_DEST="${RCLONE_REMOTE_DEST%/}"

mkdir -p "$REPO_ROOT/logs" "$OUTPUT_DIR"
LOCK_FILE="$REPO_ROOT/logs/${RUN_NAME}.lock"
PID_FILE="$REPO_ROOT/logs/${RUN_NAME}.pid"
LOG_FILE="$REPO_ROOT/logs/${RUN_NAME}.log"

if (( IS_FG == 0 )); then
  if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE" 2>/dev/null)" 2>/dev/null; then
    echo "Run $RUN_NAME sudah berjalan (PID=$(cat "$PID_FILE")). Gunakan: tail -F $LOG_FILE"
    exit 1
  fi
  nohup env _B300_BG=1 \
    RUN_NAME="$RUN_NAME" \
    PROFILE="$PROFILE" \
    PREPARED_DIR="$PREPARED_DIR" \
    OUTPUT_DIR="$OUTPUT_DIR" \
    RCLONE_REMOTE_DEST="$RCLONE_REMOTE_DEST" \
    bash "$0" --fg ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} >> "$LOG_FILE" 2>&1 < /dev/null &
  echo "B300 training berjalan di background (PID=$!)"
  echo "Pantau log: tail -F $LOG_FILE"
  exit 0
fi

run_logged() {
  if [[ "${_B300_BG:-0}" == "1" ]]; then
    "$@"
  else
    "$@" 2>&1 | tee -a "$LOG_FILE"
  fi
}

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[$(date '+%F %T')] Gagal: lock $LOCK_FILE masih dipegang proses lain."
  exit 1
fi
echo $$ > "$PID_FILE"

flush_rclone() {
  if [[ -n "$RCLONE_REMOTE_DEST" ]] && command -v rclone >/dev/null 2>&1; then
    echo "[$(date '+%F %T')] Flush akhir metadata & log ke $RCLONE_REMOTE_DEST/$RUN_NAME ..."
    [[ -f "$LOG_FILE" ]] && rclone copyto "$LOG_FILE" "$RCLONE_REMOTE_DEST/$RUN_NAME/logs/$(basename "$LOG_FILE")" || true
    [[ -f "$OUTPUT_DIR/$RUN_NAME/wandb_run_id.txt" ]] && rclone copyto "$OUTPUT_DIR/$RUN_NAME/wandb_run_id.txt" "$RCLONE_REMOTE_DEST/$RUN_NAME/wandb_run_id.txt" || true
  fi
}

on_exit() {
  flush_rclone
  rm -f "$PID_FILE"
}
trap on_exit EXIT INT TERM

if [[ ! -f "$PREPARED_DIR/manifest.json" ]]; then
  if [[ -n "${HF_PREPARED_REPO:-}" ]]; then
    echo "[$(date '+%F %T')] Mengunduh data prepared dari HF: $HF_PREPARED_REPO"
    "$PYTHON_BIN" -u "$REPO_ROOT/src/hf_data_sync.py" download --repo "$HF_PREPARED_REPO" --output-dir "$PREPARED_DIR"
  else
    echo "ERROR: $PREPARED_DIR/manifest.json tidak ditemukan dan HF_PREPARED_REPO kosong."
    exit 1
  fi
fi

# Auto-detect resume jika sudah ada state/checkpoint lokal, rclone remote, atau HF Mirror
RESUME_FLAG=""
if [[ -d "$OUTPUT_DIR/$RUN_NAME/checkpoints" ]] && find "$OUTPUT_DIR/$RUN_NAME/checkpoints" -maxdepth 1 -name 'checkpoint-*' | grep -q .; then
  RESUME_FLAG="--resume"
elif [[ -n "$RCLONE_REMOTE_DEST" ]] && command -v rclone >/dev/null 2>&1; then
  if rclone lsd "${RCLONE_REMOTE_DEST%/}/$RUN_NAME/checkpoints" 2>/dev/null | grep -q 'checkpoint-'; then
    RESUME_FLAG="--resume"
  fi
fi
if [[ -z "$RESUME_FLAG" && -n "${HF_MIRROR_REPOS:-}" ]]; then
  if "$PYTHON_BIN" - "$REPO_ROOT" "$RUN_NAME" "$HF_MIRROR_REPOS" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / "src"))
from checkpoint_mirrors import hf_has_checkpoints
repos = [r.strip() for r in sys.argv[3].split() if r.strip()]
raise SystemExit(0 if hf_has_checkpoints(repos, sys.argv[2]) else 1)
PY
  then
    RESUME_FLAG="--resume"
  fi
fi

if [[ "$SKIP_PRETOKENIZE" != "1" ]]; then
  run_logged echo "[$(date '+%F %T')] Tahap 1: Pretokenize / verifikasi cache ($PROFILE)..."
  run_logged "$PYTHON_BIN" -u "$REPO_ROOT/src/train.py" \
    --prepared-dir "$PREPARED_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --profile "$PROFILE" \
    --run-name "$RUN_NAME" \
    --pretokenize-only \
    ${RESUME_FLAG:+$RESUME_FLAG} \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
fi

CMD=(
  "$PYTHON_BIN" -u "$REPO_ROOT/src/train.py"
  --prepared-dir "$PREPARED_DIR"
  --output-dir "$OUTPUT_DIR"
  --profile "$PROFILE"
  --run-name "$RUN_NAME"
  --rclone-log-interval "$RCLONE_LOG_INTERVAL"
  --log-file "$LOG_FILE"
)
if [[ -n "$RESUME_FLAG" ]]; then
  CMD+=("$RESUME_FLAG")
fi
if [[ -n "$RCLONE_REMOTE_DEST" ]]; then
  CMD+=(--rclone-dest "$RCLONE_REMOTE_DEST")
fi
if [[ -n "$RCLONE_BWLIMIT" ]]; then
  CMD+=(--rclone-bwlimit "$RCLONE_BWLIMIT")
fi
if [[ -n "${HF_MIRROR_REPOS:-}" ]]; then
  read -r -a _hf_repos <<< "$HF_MIRROR_REPOS"
  CMD+=(--hf-mirror-repos "${_hf_repos[@]}")
fi
if (( ${#EXTRA_ARGS[@]} > 0 )); then
  CMD+=("${EXTRA_ARGS[@]}")
fi

run_logged echo "[$(date '+%F %T')] Tahap 2: Menjalankan training (${CMD[*]})"
run_logged "${CMD[@]}"
