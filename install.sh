#!/usr/bin/env bash
# One-click installer for SpinGNN V1-SpinAware + ase_spin_tool (Linux / macOS / WSL)
# Usage:
#   conda create -n SpinGNN_V1 python=3.10 -y && conda activate SpinGNN_V1
#   bash install.sh
# Optional CUDA wheel index override (if PyTorch is not yet installed):
#   TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 bash install.sh

set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

EXTRA_ARGS=()
if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
    EXTRA_ARGS+=("--torch-index-url" "${TORCH_INDEX_URL}")
fi

"${PYTHON_BIN}" "${REPO_DIR}/scripts/install_all.py" "${EXTRA_ARGS[@]}" "$@"
