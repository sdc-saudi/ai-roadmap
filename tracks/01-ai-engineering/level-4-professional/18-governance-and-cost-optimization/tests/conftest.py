"""Collision-free module loader and shared fixtures for Track 01 / Station 18."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

STATION_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = STATION_DIR / "examples"


def _load_unique_module(module_name: str, file_path: Path) -> Any:
    """Load a station module under a globally unique sys.modules key (zero sys.path collisions)."""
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
def sdc_t01_s18_mod() -> Any:
    """Loaded examples/finops_cost_model.py under collision-free prefix 'sdc_t01_s18_*'."""
    return _load_unique_module("sdc_t01_s18_finops_cost_model", EXAMPLES_DIR / "finops_cost_model.py")


@pytest.fixture(scope="session")
def sdc_t01_s18_station_dir() -> Path:
    """Station 18 root directory path."""
    return STATION_DIR
