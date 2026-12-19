#!/usr/bin/env bash
# Reference bootstrap script for creating a reproducible Python environment with uv (2026 default).
# Falls back to stdlib `python3 -m venv` + `pip` only when `uv` is unavailable on the host.
#
# Usage: bash setup_project.sh [target_dir] [python_version]
# Example: bash setup_project.sh /tmp/sdc-env-lab 3.12

set -euo pipefail

TARGET_DIR="${1:-.}"
PYTHON_VERSION="${2:-3.12}"

mkdir -p "$TARGET_DIR"
cd "$TARGET_DIR"

echo "=== SDC Project Environment Bootstrap ==="
echo "Target directory : $(pwd)"
echo "Requested Python : ${PYTHON_VERSION}"

if command -v uv >/dev/null 2>&1; then
  echo "[1/4] Detected uv: $(uv --version)"

  if [ ! -f "pyproject.toml" ] && [ ! -f "requirements.txt" ]; then
    echo "[2/4] Initializing pyproject.toml via uv init (no VCS mutation)"
    uv init --bare --no-workspace --vcs none --python "$PYTHON_VERSION"
  else
    echo "[2/4] Existing dependency manifest detected; skipping uv init"
  fi

  echo "[3/4] Creating isolated virtual environment in .venv/"
  uv venv .venv --python "$PYTHON_VERSION"

  if [ -f "pyproject.toml" ]; then
    if [ -f "uv.lock" ]; then
      echo "[4/4] Syncing exact pinned versions from uv.lock"
      uv sync --frozen
    else
      echo "[4/4] Generating uv.lock and syncing dependencies from pyproject.toml"
      uv lock
      uv sync
    fi
  elif [ -f "requirements.txt" ]; then
    echo "[4/4] Installing legacy requirements.txt via uv pip"
    uv pip install --python .venv/bin/python -r requirements.txt
  fi

  echo "Done! Run commands inside the isolated environment with: uv run python ..."
else
  echo "[FALLBACK] 'uv' was not found on PATH."
  echo "           Recommended install: curl -LsSf https://astral.sh/uv/install.sh | sh"
  echo "[1/3] Falling back to stdlib python3 -m venv .venv"
  python3 -m venv .venv

  echo "[2/3] Activating .venv/"
  # shellcheck disable=SC1091
  source .venv/bin/activate

  if [ -f "requirements.txt" ]; then
    echo "[3/3] Installing requirements.txt via pip"
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
  else
    echo "[3/3] Environment ready (.venv active); add pyproject.toml or requirements.txt."
  fi

  echo "Done! Active Python: $(command -v python)"
fi
