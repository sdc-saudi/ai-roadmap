"""Collision-free module loader for Track 02 / Station 14 (Causal ML & Uplift)."""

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
def sdc_t02_s14_mod() -> Any:
    """Loaded examples/causal_ml_dml_uplift.py under collision-free module key."""
    return _load_unique_module("sdc_t02_s14_causal_ml", EXAMPLES_DIR / "causal_ml_dml_uplift.py")


@pytest.fixture(scope="session")
def sdc_t02_s14_script_path() -> Path:
    """Absolute path to examples/causal_ml_dml_uplift.py for CLI verification."""
    return EXAMPLES_DIR / "causal_ml_dml_uplift.py"


@pytest.fixture(scope="session")
def sdc_t02_s14_benchmark(sdc_t02_s14_mod: Any) -> dict[str, Any]:
    """Cached deterministic Causal ML benchmark result for Station 14 tests."""
    cfg = sdc_t02_s14_mod.CausalMLLabConfig(
        n_samples=2400,
        n_folds=5,
        n_bootstrap=250,
        propensity_clip=0.05,
        test_size=0.30,
        seed=42,
    )
    return sdc_t02_s14_mod.run_causal_ml_benchmark(config=cfg)
