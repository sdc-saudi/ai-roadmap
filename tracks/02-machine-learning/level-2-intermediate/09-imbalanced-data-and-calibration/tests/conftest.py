"""Collision-free module loader for Track 02 / Station 09 (Imbalanced Data & Calibration)."""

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
def sdc_t02_s09_mod() -> Any:
    """Loaded examples/imbalanced_calibration.py under collision-free key."""
    return _load_unique_module("sdc_t02_s09_calibration", EXAMPLES_DIR / "imbalanced_calibration.py")


@pytest.fixture(scope="session")
def sdc_t02_s09_script_path() -> Path:
    """Absolute path to examples/imbalanced_calibration.py for CLI verification."""
    return EXAMPLES_DIR / "imbalanced_calibration.py"


@pytest.fixture(scope="session")
def sdc_t02_s09_benchmark(sdc_t02_s09_mod: Any) -> dict[str, Any]:
    """Cached deterministic ~2% imbalanced calibration benchmark result for Station 09 tests."""
    cfg = sdc_t02_s09_mod.ImbalancedCalibrationConfig(
        n_samples=4000, target_prevalence=0.02, cost_fp=1.0, cost_fn=25.0, n_bins=10, seed=42
    )
    return sdc_t02_s09_mod.run_imbalanced_calibration_benchmark(config=cfg)
