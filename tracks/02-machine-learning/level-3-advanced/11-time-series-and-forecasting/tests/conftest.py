"""Collision-free module loader for Track 02 / Station 11 (Time Series & Forecasting)."""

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
def sdc_t02_s11_mod() -> Any:
    """Loaded examples/timeseries_forecasting.py under collision-free key."""
    return _load_unique_module("sdc_t02_s11_forecasting", EXAMPLES_DIR / "timeseries_forecasting.py")


@pytest.fixture(scope="session")
def sdc_t02_s11_script_path() -> Path:
    """Absolute path to examples/timeseries_forecasting.py for CLI verification."""
    return EXAMPLES_DIR / "timeseries_forecasting.py"


@pytest.fixture(scope="session")
def sdc_t02_s11_benchmark(sdc_t02_s11_mod: Any) -> dict[str, Any]:
    """Cached deterministic multi-series forecasting benchmark result for Station 11 tests."""
    cfg = sdc_t02_s11_mod.ForecastConfig(
        n_series=12, n_days=240, horizon=14, season_length=7, n_splits=4, seed=42
    )
    return sdc_t02_s11_mod.run_global_forecasting_benchmark(config=cfg)
