#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"
KERNEL_NAME="${KERNEL_NAME:-b300-sft}"
DISPLAY_NAME="${DISPLAY_NAME:-Python (B300 SFT)}"
USE_SYSTEM_TORCH="${USE_SYSTEM_TORCH:-0}"
INSTALL_KERNEL="${INSTALL_KERNEL:-1}"

resolve_base_python() {
  if [[ -n "${PYTHON_BIN:-}" && -x "${PYTHON_BIN:-}" ]]; then
    echo "$PYTHON_BIN"
    return 0
  fi
  if command -v uv >/dev/null 2>&1; then
    for ver in 3.12 3.11 3.10 3.13; do
      local found
      if found="$(uv python find --no-project "$ver" 2>/dev/null)" && [[ -x "$found" ]] && [[ "$found" != "$VENV_DIR"/* ]]; then
        echo "$found"
        return 0
      fi
    done
  fi
  for cand in python3.12 python3.11 python3.10 python3.13 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      local cand_path
      cand_path="$(command -v "$cand")"
      if [[ "$cand_path" != "$VENV_DIR"/* ]] && "$cand_path" -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" 2>/dev/null; then
        echo "$cand_path"
        return 0
      fi
    fi
  done
  command -v python3
}

for arg in "$@"; do
  case "$arg" in
    --system-torch) USE_SYSTEM_TORCH=1 ;;
    --no-kernel) INSTALL_KERNEL=0 ;;
    --help|-h)
      echo "Pemakaian: $0 [--system-torch] [--no-kernel]"
      echo "  --system-torch : warisi torch/CUDA bawaan container HPC (--system-site-packages)"
      echo "  --no-kernel    : hanya buat .venv tanpa mendaftarkan kernel JupyterLab"
      exit 0
      ;;
  esac
done

BASE_PYTHON="$(resolve_base_python)"
if [[ -x "$VENV_DIR/bin/python" ]]; then
  echo "[1/4] Menggunakan virtualenv yang sudah ada di $VENV_DIR..."
else
  echo "[1/4] Membuat virtualenv di $VENV_DIR memakai $BASE_PYTHON (USE_SYSTEM_TORCH=$USE_SYSTEM_TORCH)..."
  if [[ "$USE_SYSTEM_TORCH" == "1" ]]; then
    "$BASE_PYTHON" -m venv --system-site-packages "$VENV_DIR"
  elif command -v uv >/dev/null 2>&1; then
    uv venv --clear --seed --python "$BASE_PYTHON" "$VENV_DIR"
  else
    "$BASE_PYTHON" -m venv "$VENV_DIR"
  fi
fi

pip_install() {
  if command -v uv >/dev/null 2>&1 && [[ "$USE_SYSTEM_TORCH" != "1" ]]; then
    uv pip install --python "$VENV_DIR/bin/python" "$@"
  else
    "$VENV_DIR/bin/python" -m pip install "$@"
  fi
}

if [[ "$USE_SYSTEM_TORCH" == "1" ]] || ! command -v uv >/dev/null 2>&1; then
  "$VENV_DIR/bin/python" -m pip install --upgrade pip setuptools wheel
fi

echo "[2/4] Cek PyTorch di environment..."
if ! "$VENV_DIR/bin/python" -c "import torch; print('Torch:', torch.__version__, 'CUDA:', torch.cuda.is_available())" 2>/dev/null; then
  echo "PyTorch belum ada di $VENV_DIR. Menginstall PyTorch CUDA..."
  echo "Catatan: Jika HPC menyediakan wheel index khusus CUDA, set TORCH_INDEX_URL sebelum menjalankan skrip ini."
  if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
    pip_install torch torchvision --index-url "$TORCH_INDEX_URL"
  else
    pip_install torch torchvision
  fi
fi

echo "[3/4] Menginstall dependencies dari requirements.txt..."
pip_install -r "$REPO_ROOT/requirements.txt"
pip_install --upgrade --no-deps "unsloth>=2026.12.5"

if [[ "$INSTALL_KERNEL" == "1" ]]; then
  echo "[4/4] Mendaftarkan kernel JupyterLab: $KERNEL_NAME ($DISPLAY_NAME)..."
  pip_install ipykernel
  "$VENV_DIR/bin/python" -m ipykernel install --user --name "$KERNEL_NAME" --display-name "$DISPLAY_NAME"
else
  echo "[4/4] Melewati instalasi kernel Jupyter (--no-kernel)."
fi

echo ""
echo "Selesai! Aktifkan dengan: source $VENV_DIR/bin/activate"
echo "Lalu verifikasi environment: bash scripts/setup_env.sh"
