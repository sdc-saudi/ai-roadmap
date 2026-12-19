"""Collision-free module loader for Station Zero / Module 04."""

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
def repro_mod() -> Any:
    """Loaded examples/reproducibility_check.py under collision-free key 'sdc_sz_04_reproducibility'."""
    return _load_unique_module("sdc_sz_04_reproducibility", EXAMPLES_DIR / "reproducibility_check.py")


@pytest.fixture(scope="session")
def module_dir() -> Path:
    """Absolute path to Module 04 root directory."""
    return MODULE_DIR


@pytest.fixture(scope="session")
def examples_dir() -> Path:
    """Absolute path to Module 04 examples/ directory."""
    return EXAMPLES_DIR
