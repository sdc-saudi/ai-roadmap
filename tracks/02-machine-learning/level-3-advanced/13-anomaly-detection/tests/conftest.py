"""Collision-free module loader for Track 02 / Station 13 (Anomaly Detection)."""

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
def sdc_t02_s13_mod() -> Any:
    """Loaded examples/anomaly_detectors.py under collision-free module key."""
    return _load_unique_module("sdc_t02_s13_anomaly", EXAMPLES_DIR / "anomaly_detectors.py")


@pytest.fixture(scope="session")
def sdc_t02_s13_script_path() -> Path:
    """Absolute path to examples/anomaly_detectors.py for CLI verification."""
    return EXAMPLES_DIR / "anomaly_detectors.py"


@pytest.fixture(scope="session")
def sdc_t02_s13_benchmark(sdc_t02_s13_mod: Any) -> dict[str, Any]:
    """Cached deterministic anomaly detection benchmark for Station 13 tests."""
    cfg = sdc_t02_s13_mod.AnomalyLabConfig(
        n_normal_train=1300,
        n_val=450,
        n_test=450,
        eval_anomaly_rate=0.08,
        fpr_budget=0.02,
        top_k=25,
        seed=42,
    )
    return sdc_t02_s13_mod.run_anomaly_benchmark(config=cfg)
