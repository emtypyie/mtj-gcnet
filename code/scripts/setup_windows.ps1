# One-time setup on Windows (PowerShell). Run from the repo's code\ folder:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
# Needs Python 3.10-3.13 from python.org (tick "Add python.exe to PATH") and an
# up-to-date NVIDIA driver. The CUDA toolkit itself is NOT needed: the PyTorch
# wheel brings its own CUDA runtime.
$ErrorActionPreference = "Stop"
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
# CUDA 12.x build of PyTorch (works on RTX 40-series laptops). If this fails,
# pick the command for your setup at https://pytorch.org/get-started/locally/
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\check_env.py
Write-Host "`nDone. Activate later with:  .\.venv\Scripts\Activate.ps1"
