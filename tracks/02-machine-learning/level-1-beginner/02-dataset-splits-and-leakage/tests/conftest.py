"""Collision-free module loader for Track 02 / Station 02 (Dataset Splits & Leakage)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

STATION_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = STATION_DIR / "examples"


def _load_unique_module(module_name: str, file_path: Path) -> Any:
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
def sdc_t02_s02_splitter_mod() -> Any:
    """Loaded examples/leakage_safe_splitter.py under collision-free key 'sdc_t02_s02_splitter'."""
    return _load_unique_module("sdc_t02_s02_splitter", EXAMPLES_DIR / "leakage_safe_splitter.py")


@pytest.fixture(scope="session")
def sdc_t02_s02_script_path() -> Path:
    """Absolute path to examples/leakage_safe_splitter.py for CLI verification."""
    return EXAMPLES_DIR / "leakage_safe_splitter.py"
