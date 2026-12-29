"""Collision-free module loader for Track 02 / Station 06 (Tree Ensembles & Boosting)."""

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
def sdc_t02_s06_ensembles_mod() -> Any:
    """Loaded examples/tree_ensembles_boosting.py under collision-free key."""
    return _load_unique_module("sdc_t02_s06_ensembles", EXAMPLES_DIR / "tree_ensembles_boosting.py")


@pytest.fixture(scope="session")
def sdc_t02_s06_script_path() -> Path:
    """Absolute path to examples/tree_ensembles_boosting.py for CLI verification."""
    return EXAMPLES_DIR / "tree_ensembles_boosting.py"


@pytest.fixture(scope="session")
def sdc_t02_s06_benchmark(sdc_t02_s06_ensembles_mod: Any) -> dict[str, Any]:
    """Cached deterministic benchmark result for Station 06 tests."""
    return sdc_t02_s06_ensembles_mod.run_tree_ensembles_benchmark(seed=42)
