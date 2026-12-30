"""Collision-free module loader for Track 02 / Station 10 (Explainability & Error Analysis)."""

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
def sdc_t02_s10_mod() -> Any:
    """Loaded examples/explainability_error_analysis.py under collision-free key."""
    return _load_unique_module("sdc_t02_s10_explainability", EXAMPLES_DIR / "explainability_error_analysis.py")


@pytest.fixture(scope="session")
def sdc_t02_s10_script_path() -> Path:
    """Absolute path to examples/explainability_error_analysis.py for CLI verification."""
    return EXAMPLES_DIR / "explainability_error_analysis.py"


@pytest.fixture(scope="session")
def sdc_t02_s10_suite(sdc_t02_s10_mod: Any) -> dict[str, Any]:
    """Cached deterministic LightGBM + TreeSHAP + PDP/ICE + Error Slicing result for Station 10 tests."""
    cfg = sdc_t02_s10_mod.ExplainabilityConfig(
        n_samples=1800, collinearity_noise=0.22, n_perm_repeats=10, seed=42
    )
    return sdc_t02_s10_mod.run_explainability_suite(config=cfg)
