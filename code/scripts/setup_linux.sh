#!/usr/bin/env bash
# One-time setup on Linux / WSL2. Run from the repo's code/ folder:  bash scripts/setup_linux.sh
set -euo pipefail
python3 --version
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
if command -v nvidia-smi >/dev/null 2>&1; then
  ./.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
else
  echo "No NVIDIA GPU found: installing the CPU build of PyTorch"
  ./.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python scripts/check_env.py
echo; echo "Done. Activate later with:  source .venv/bin/activate"
