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
from pathlib import Path

sys.path.insert(0, str(Path("src").resolve()))
from config import HARDWARE_PROFILES, _netrc_wandb_hosts, has_wandb_auth, resolve_hf_token

print("Python:", sys.version.split()[0])
for pkg in ("torch", "unsloth", "unsloth_zoo", "transformers", "trl", "peft", "datasets", "huggingface_hub", "wandb", "fla"):
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "installed")
        print(f"  [OK] {pkg} == {ver}")
        if pkg == "unsloth" and isinstance(ver, str) and ver[:4].isdigit() and int(ver[:4]) < 2026:
            print("  [HINT] Unsloth versi lama terdeteksi; upgrade dengan: .venv/bin/python -m pip install --no-deps --upgrade 'unsloth>=2026.12.5'")
    except Exception as exc:
        print(f"  [WARN/MISSING] {pkg}: {exc}")
        if pkg == "unsloth" and "auto_docstring" in str(exc):
            print("  [HINT] Kemungkinan unsloth ter-downgrade ke 2025.x; jalankan: .venv/bin/python -m pip install --no-deps --upgrade 'unsloth>=2026.12.5' 'unsloth-zoo>=2026.12.4'")

try:
    import torch
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        cap = torch.cuda.get_device_capability(0)
        print(f"GPU[0]: {props.name} | VRAM: {props.total_memory / 1024**3:.1f} GB | SM: {cap[0]}.{cap[1]} | BF16: {torch.cuda.is_bf16_supported()}")
except Exception as exc:
    print("GPU check error:", exc)

hf_token = resolve_hf_token()
hf_ok = bool(hf_token)
hf_src = "env HF_TOKEN" if os.environ.get("HF_TOKEN") else ("hf login cache" if hf_ok else "NOT SET")
wb_hosts = sorted(_netrc_wandb_hosts())
wb_env_key = os.environ.get("WANDB_API_KEY", "").strip()
wb_ok = has_wandb_auth()
wb_src = (
    f"env WANDB_API_KEY (len={len(wb_env_key)})"
    if wb_env_key
    else (f"~/.netrc ({', '.join(wb_hosts)})" if wb_hosts else "NOT SET")
)
print("rclone:", shutil.which("rclone") or "NOT INSTALLED")
print("RCLONE_REMOTE_DEST:", os.environ.get("RCLONE_REMOTE_DEST") or "(belum diset)")
print("HF auth:", f"OK ({hf_src})" if hf_ok else "NOT SET (jalankan `hf auth login` atau isi HF_TOKEN)")
if hf_ok:
    base_model_id = HARDWARE_PROFILES["b300"]["model_id"]
    try:
        from huggingface_hub import HfApi

        HfApi(token=hf_token).model_info(base_model_id)
        print(f"HF base model access: OK ({base_model_id})")
    except Exception as exc:
        print(
            f"  [WARN] Token HF aktif belum bisa membaca repo private {base_model_id} ({type(exc).__name__}). "
            "Jika memakai fine-grained HF_TOKEN, aktifkan permission Read ke org/repo aitf-ub-b2-2026/ub-sr-all-cpt."
        )
print("W&B auth:", f"OK ({wb_src})" if wb_ok else "NOT SET (jalankan `wandb login` atau isi WANDB_API_KEY)")
if wb_env_key and len(wb_env_key) < 40:
    print(f"  [WARN] WANDB_API_KEY hanya {len(wb_env_key)} karakter (minimal 40 karakter); cek .env atau env container.")
PY

if [[ -n "${RCLONE_REMOTE_DEST:-}" ]] && command -v rclone >/dev/null 2>&1; then
  echo "=== Cek rclone remote: $RCLONE_REMOTE_DEST ==="
  rclone lsd "$RCLONE_REMOTE_DEST" || echo "[WARN] Folder remote belum ada atau perlu cek auth rclone."
fi
