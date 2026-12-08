#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  source "$REPO_ROOT/.env"
  set +a
fi

MODE="${1:-push}"
RUN_NAME="${RUN_NAME:-sft-mixed-tim2-tim5-b300}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/runs}"
RCLONE_REMOTE_DEST="${RCLONE_REMOTE_DEST:-}"

if [[ -z "$RCLONE_REMOTE_DEST" ]]; then
  echo "ERROR: Set RCLONE_REMOTE_DEST di .env atau environment (contoh: gdrive:AITF_B300_SFT)."
  exit 1
fi

REMOTE_RUN="${RCLONE_REMOTE_DEST%/}/$RUN_NAME"
LOCAL_RUN="$OUTPUT_DIR/$RUN_NAME"

case "$MODE" in
  push)
    mkdir -p "$LOCAL_RUN"
    echo "Sync lokal -> $REMOTE_RUN"
    rclone copy "$LOCAL_RUN" "$REMOTE_RUN" --transfers 8 --checkers 8 --progress
    [[ -d "$REPO_ROOT/logs" ]] && rclone copy "$REPO_ROOT/logs" "$REMOTE_RUN/logs" --progress
    ;;
  pull)
    mkdir -p "$LOCAL_RUN"
    echo "Pull $REMOTE_RUN -> $LOCAL_RUN"
    rclone copy "$REMOTE_RUN" "$LOCAL_RUN" --transfers 8 --checkers 8 --progress
    ;;
  status)
    echo "=== Remote checkpoints di $REMOTE_RUN/checkpoints ==="
    rclone lsd "$REMOTE_RUN/checkpoints" || true
    rclone cat "$REMOTE_RUN/checkpoints/MANIFEST.json" 2>/dev/null || true
    ;;
  *)
    echo "Pemakaian: $0 [push|pull|status]"
    exit 1
    ;;
esac
