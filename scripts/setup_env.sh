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
echo "=== Preflight Environment ($PYTHON_BIN) ==="
"$PYTHON_BIN" - <<'PY'
import os, shutil, sys

print("Python:", sys.version.split()[0])
for pkg in ("torch", "unsloth", "transformers", "trl", "peft", "datasets", "huggingface_hub", "wandb", "fla"):
    try:
        mod = __import__(pkg)
        print(f"  [OK] {pkg} == {getattr(mod, '__version__', 'installed')}")
    except Exception as exc:
        print(f"  [WARN/MISSING] {pkg}: {exc}")

try:
    import torch
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        cap = torch.cuda.get_device_capability(0)
        print(f"GPU[0]: {props.name} | VRAM: {props.total_memory / 1024**3:.1f} GB | SM: {cap[0]}.{cap[1]} | BF16: {torch.cuda.is_bf16_supported()}")
except Exception as exc:
    print("GPU check error:", exc)

print("rclone:", shutil.which("rclone") or "NOT INSTALLED")
print("RCLONE_REMOTE_DEST:", os.environ.get("RCLONE_REMOTE_DEST") or "(belum diset)")
print("HF_TOKEN:", "SET" if os.environ.get("HF_TOKEN") else "NOT SET")
print("WANDB_API_KEY:", "SET" if os.environ.get("WANDB_API_KEY") else "NOT SET")
PY

if [[ -n "${RCLONE_REMOTE_DEST:-}" ]] && command -v rclone >/dev/null 2>&1; then
  echo "=== Cek rclone remote: $RCLONE_REMOTE_DEST ==="
  rclone lsd "$RCLONE_REMOTE_DEST" || echo "[WARN] Folder remote belum ada atau perlu cek auth rclone."
fi
