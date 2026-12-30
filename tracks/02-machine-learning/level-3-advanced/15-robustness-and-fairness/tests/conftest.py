"""Collision-free module loader for Track 02 / Station 15 (Robustness & Fairness)."""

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
def sdc_t02_s15_mod() -> Any:
    """Loaded examples/robustness_and_fairness.py under collision-free module key."""
    return _load_unique_module("sdc_t02_s15_fairness", EXAMPLES_DIR / "robustness_and_fairness.py")


@pytest.fixture(scope="session")
def sdc_t02_s15_script_path() -> Path:
    """Absolute path to examples/robustness_and_fairness.py for CLI verification."""
    return EXAMPLES_DIR / "robustness_and_fairness.py"


@pytest.fixture(scope="session")
def sdc_t02_s15_benchmark(sdc_t02_s15_mod: Any) -> dict[str, Any]:
    """Cached deterministic Fairlearn + Robustness benchmark for Station 15 tests."""
    cfg = sdc_t02_s15_mod.FairnessRobustnessConfig(
        n_samples=3000,
        train_frac=0.50,
        cal_frac=0.25,
        noise_levels=(0.0, 0.15, 0.30, 0.50),
        missing_rates=(0.0, 0.15, 0.30),
        seed=42,
    )
    return sdc_t02_s15_mod.run_fairness_robustness_benchmark(config=cfg)
