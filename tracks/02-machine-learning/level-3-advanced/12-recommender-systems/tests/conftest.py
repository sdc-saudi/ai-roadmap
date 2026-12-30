"""Collision-free module loader for Track 02 / Station 12 (Recommender Systems)."""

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
def sdc_t02_s12_mod() -> Any:
    """Loaded examples/recommender_cf_mf.py under collision-free key."""
    return _load_unique_module("sdc_t02_s12_recommender", EXAMPLES_DIR / "recommender_cf_mf.py")


@pytest.fixture(scope="session")
def sdc_t02_s12_script_path() -> Path:
    """Absolute path to examples/recommender_cf_mf.py for CLI verification."""
    return EXAMPLES_DIR / "recommender_cf_mf.py"


@pytest.fixture(scope="session")
def sdc_t02_s12_benchmark(sdc_t02_s12_mod: Any) -> dict[str, Any]:
    """Cached deterministic two-stage recommender benchmark result for Station 12 tests."""
    cfg = sdc_t02_s12_mod.RecommenderConfig(
        n_users=250, n_items=120, n_categories=6, top_k=10, stage1_candidates=35, seed=42
    )
    return sdc_t02_s12_mod.run_two_stage_recommender_benchmark(config=cfg)
