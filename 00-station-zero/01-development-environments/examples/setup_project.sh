#!/usr/bin/env bash
# Reference bootstrap script for creating a clean Python virtual environment.
# Usage: bash setup_project.sh [target_dir]

set -euo pipefail

TARGET_DIR="${1:-.}"
cd "$TARGET_DIR"

echo "[1/4] Creating isolated virtual environment in .venv/"
python3 -m venv .venv

echo "[2/4] Activating .venv/"
# shellcheck disable=SC1091
source .venv/bin/activate

echo "[3/4] Upgrading pip inside .venv/"
python -m pip install --upgrade pip

if [ -f "requirements.txt" ]; then
  echo "[4/4] Installing dependencies from requirements.txt"
  pip install -r requirements.txt
else
  echo "[4/4] No requirements.txt found — environment is ready for packages."
fi

echo "Done! Active Python: $(which python)"
