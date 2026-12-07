#!/usr/bin/env python3
"""Diagnostic script for Module 01: verify Python version, virtualenv isolation, and tooling."""

from __future__ import annotations

import importlib.util
import platform
import shutil
import sys
from pathlib import Path


def in_virtualenv() -> bool:
    """Return True when running inside a venv or conda/virtualenv environment."""
    return sys.prefix != getattr(sys, "base_prefix", sys.prefix)


def check_packages(names: tuple[str, ...]) -> dict[str, bool]:
    """Check whether standard/common third-party packages are importable."""
    return {name: importlib.util.find_spec(name) is not None for name in names}


def main() -> int:
    cwd = Path.cwd()
    venv_active = in_virtualenv()
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

    print("=== SDC Environment Health Check ===")
    print(f"OS / Platform     : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Working Directory : {cwd}")
    print(f"Python Version    : {py_ver}")
    print(f"Python Executable : {sys.executable}")
    print(f"Isolated Env      : {'YES (virtualenv active)' if venv_active else 'NO (system/global Python)'}")

    tools = {tool: shutil.which(tool) for tool in ("git", "pip", "uv")}
    print("\nCLI Tools:")
    for tool, path in tools.items():
        print(f"  - {tool:<5}: {path or 'not found'}")

    pkgs = check_packages(("yaml", "numpy", "pandas", "matplotlib", "pytest"))
    print("\nCommon AI/Data Packages:")
    for pkg, installed in pkgs.items():
        status = "installed" if installed else "not installed"
        print(f"  - {pkg:<12}: {status}")

    if sys.version_info < (3, 10):
        print("\nWARNING: Python 3.10+ is recommended for modern type hints and AI libraries.")
        return 1

    print("\nSTATUS: Environment inspection completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
