"""Collision-free module loader for Station Zero / Module 11 (Linear Algebra for AI)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

MODULE_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = MODULE_DIR / "examples"


def _load_unique_module(module_name: str, file_path: Path) -> Any:
    """Load an example script under a globally unique sys.modules key."""
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module {module_name!r} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def linalg_mod() -> Any:
    """Loaded examples/linalg_lab.py under collision-free key 'sdc_sz_11_linalg_lab'."""
    return _load_unique_module("sdc_sz_11_linalg_lab", EXAMPLES_DIR / "linalg_lab.py")


@pytest.fixture(scope="session")
def linalg_script_path() -> Path:
    """Absolute path to examples/linalg_lab.py for CLI subprocess verification."""
    return EXAMPLES_DIR / "linalg_lab.py"
