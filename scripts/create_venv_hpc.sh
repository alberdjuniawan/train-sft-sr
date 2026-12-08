#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"
KERNEL_NAME="${KERNEL_NAME:-b300-sft}"
DISPLAY_NAME="${DISPLAY_NAME:-Python (B300 SFT)}"
USE_SYSTEM_TORCH="${USE_SYSTEM_TORCH:-0}"
INSTALL_KERNEL="${INSTALL_KERNEL:-1}"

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

echo "[1/4] Membuat virtualenv di $VENV_DIR (USE_SYSTEM_TORCH=$USE_SYSTEM_TORCH)..."
if [[ "$USE_SYSTEM_TORCH" == "1" ]]; then
  python3 -m venv --system-site-packages "$VENV_DIR"
else
  python3 -m venv "$VENV_DIR"
fi

"$VENV_DIR/bin/python" -m pip install --upgrade pip setuptools wheel

echo "[2/4] Cek PyTorch di environment..."
if ! "$VENV_DIR/bin/python" -c "import torch; print('Torch:', torch.__version__, 'CUDA:', torch.cuda.is_available())" 2>/dev/null; then
  echo "PyTorch belum ada di $VENV_DIR. Menginstall PyTorch CUDA (cu128/cu130 fallback default PyPI)..."
  echo "Catatan: Jika HPC menyediakan wheel index khusus CUDA, set TORCH_INDEX_URL sebelum menjalankan skrip ini."
  if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
    "$VENV_DIR/bin/pip" install torch torchvision --index-url "$TORCH_INDEX_URL"
  else
    "$VENV_DIR/bin/pip" install torch torchvision
  fi
fi

echo "[3/4] Menginstall dependencies dari requirements.txt..."
"$VENV_DIR/bin/pip" install -r "$REPO_ROOT/requirements.txt"

if [[ "$INSTALL_KERNEL" == "1" ]]; then
  echo "[4/4] Mendaftarkan kernel JupyterLab: $KERNEL_NAME ($DISPLAY_NAME)..."
  "$VENV_DIR/bin/pip" install ipykernel
  "$VENV_DIR/bin/python" -m ipykernel install --user --name "$KERNEL_NAME" --display-name "$DISPLAY_NAME"
else
  echo "[4/4] Melewati instalasi kernel Jupyter (--no-kernel)."
fi

echo ""
echo "Selesai! Aktifkan dengan: source $VENV_DIR/bin/activate"
echo "Lalu verifikasi environment: bash scripts/setup_env.sh"
