"""Isolated fixtures for Track 02 / Station 20 (End-to-End B2B/FinTech Case Study & Shadow Validation)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

STATION_DIR = Path(__file__).resolve().parent.parent
MOD_UNIQUE_NAME = "sdc_t02_s20_e2e_churn_case_study"


def _load_station_module() -> Any:
    if MOD_UNIQUE_NAME in sys.modules:
        return sys.modules[MOD_UNIQUE_NAME]
    mod_path = STATION_DIR / "examples" / "e2e_churn_case_study.py"
    spec = importlib.util.spec_from_file_location(MOD_UNIQUE_NAME, mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load Station 20 module from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[MOD_UNIQUE_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def sdc_t02_s20_mod() -> Any:
    """Loaded Station 20 module under collision-free name 'sdc_t02_s20_e2e_churn_case_study'."""
    return _load_station_module()


@pytest.fixture(scope="session")
def sdc_t02_s20_station_dir() -> Path:
    """Absolute path to Station 20 directory."""
    return STATION_DIR


@pytest.fixture(scope="session")
def sdc_t02_s20_results(sdc_t02_s20_mod: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Cached end-to-end Station 20 case-study results with isolated SQLite MLflow store."""
    work_dir = tmp_path_factory.mktemp("sdc_t02_s20_mlflow")
    return sdc_t02_s20_mod.run_end_to_end_case_study(work_dir=work_dir)
