"""Collision-free module loader for Track 02 / Station 06b (Modern Tabular ML: GBDTs & Foundation Models)."""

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
def sdc_t02_s06b_tabular_mod() -> Any:
    """Loaded examples/modern_tabular_playbook.py under collision-free key."""
    return _load_unique_module("sdc_t02_s06b_tabular", EXAMPLES_DIR / "modern_tabular_playbook.py")


@pytest.fixture(scope="session")
def sdc_t02_s06b_script_path() -> Path:
    """Absolute path to examples/modern_tabular_playbook.py for CLI verification."""
    return EXAMPLES_DIR / "modern_tabular_playbook.py"


@pytest.fixture(scope="session")
def sdc_t02_s06b_playbook(sdc_t02_s06b_tabular_mod: Any) -> dict[str, Any]:
    """Cached deterministic playbook benchmark for Station 06b tests."""
    return sdc_t02_s06b_tabular_mod.run_modern_tabular_playbook(seed=42)
