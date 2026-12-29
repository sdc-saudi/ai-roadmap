"""Collision-free module loader for Track 08 / Station 04 (Docker Fundamentals Lab)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

STATION_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = STATION_DIR / "examples"


def _load_unique_module(module_name: str, file_path: Path) -> Any:
    """Load a station module under a globally unique sys.modules key with zero sys.path collisions."""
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
def sdc_t08_s04_linter() -> Any:
    """Loaded examples/dockerfile_linter.py under collision-free key 'sdc_t08_s04_linter'."""
    return _load_unique_module(
        "sdc_t08_s04_linter",
        EXAMPLES_DIR / "dockerfile_linter.py",
    )


@pytest.fixture(scope="session")
def sdc_t08_s04_app_mod() -> Any:
    """Loaded examples/app.py under collision-free key 'sdc_t08_s04_app'."""
    return _load_unique_module(
        "sdc_t08_s04_app",
        EXAMPLES_DIR / "app.py",
    )


@pytest.fixture(scope="session")
def sdc_t08_s04_examples_dir() -> Path:
    """Absolute path to Station 04 examples/ directory."""
    return EXAMPLES_DIR
