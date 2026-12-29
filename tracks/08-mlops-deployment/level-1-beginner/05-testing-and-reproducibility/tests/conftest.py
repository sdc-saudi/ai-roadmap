"""Collision-free module loader for Track 08 / Station 05 (Testing & Reproducibility)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

STATION_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = STATION_DIR / "examples"


def _load_unique_module(module_name: str, file_path: Path) -> Any:
    """Load a station module under a globally unique sys.modules key without sys.path mutation."""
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
def sdc_t08_s05_mod() -> Any:
    """Loaded examples/ml_test_pyramid.py under collision-free key 'sdc_t08_s05_pyramid'."""
    return _load_unique_module(
        "sdc_t08_s05_pyramid",
        EXAMPLES_DIR / "ml_test_pyramid.py",
    )


@pytest.fixture(scope="session")
def sdc_t08_s05_datasets(sdc_t08_s05_mod: Any) -> tuple[Any, Any]:
    """Deterministic training (spurious region bias) and clean evaluation DataFrames."""
    train_df = sdc_t08_s05_mod.generate_credit_risk_dataframe(
        n_samples=600, seed=42, spurious_region_bias=1.65
    )
    eval_df = sdc_t08_s05_mod.generate_credit_risk_dataframe(
        n_samples=300, seed=2026, spurious_region_bias=0.0
    )
    return train_df, eval_df
