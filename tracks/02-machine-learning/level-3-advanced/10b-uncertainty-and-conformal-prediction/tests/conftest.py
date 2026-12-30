"""Collision-free module loader for Track 02 / Station 10b (Uncertainty & Conformal Prediction)."""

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
def sdc_t02_s10b_mod() -> Any:
    """Loaded examples/conformal_prediction_lab.py under collision-free key."""
    return _load_unique_module("sdc_t02_s10b_conformal", EXAMPLES_DIR / "conformal_prediction_lab.py")


@pytest.fixture(scope="session")
def sdc_t02_s10b_script_path() -> Path:
    """Absolute path to examples/conformal_prediction_lab.py for CLI verification."""
    return EXAMPLES_DIR / "conformal_prediction_lab.py"


@pytest.fixture(scope="session")
def sdc_t02_s10b_benchmark(sdc_t02_s10b_mod: Any) -> dict[str, Any]:
    """Cached deterministic conformal prediction benchmark result for Station 10b tests."""
    cfg = sdc_t02_s10b_mod.ConformalLabConfig(n_reg=3800, n_clf=3600, alpha=0.10, n_classes=4, seed=42)
    return sdc_t02_s10b_mod.run_conformal_prediction_benchmark(config=cfg)
