"""Isolated fixtures for Track 02 / Station 17 (Efficient Training, Provenance & Polars -> ONNX Pipelines)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

STATION_DIR = Path(__file__).resolve().parent.parent
MOD_UNIQUE_NAME = "sdc_t02_s17_modular_ml_pipeline"


def _load_station_module() -> Any:
    if MOD_UNIQUE_NAME in sys.modules:
        return sys.modules[MOD_UNIQUE_NAME]
    mod_path = STATION_DIR / "examples" / "modular_ml_pipeline.py"
    spec = importlib.util.spec_from_file_location(MOD_UNIQUE_NAME, mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load Station 17 module from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[MOD_UNIQUE_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def sdc_t02_s17_mod() -> Any:
    """Loaded Station 17 module under collision-free name 'sdc_t02_s17_modular_ml_pipeline'."""
    return _load_station_module()


@pytest.fixture(scope="session")
def sdc_t02_s17_station_dir() -> Path:
    """Absolute path to Station 17 directory."""
    return STATION_DIR


@pytest.fixture(scope="session")
def sdc_t02_s17_results(sdc_t02_s17_mod: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Cached end-to-end Station 17 benchmark results with MLflow SQLite isolated in tmp_path."""
    work_dir = tmp_path_factory.mktemp("sdc_t02_s17_mlflow")
    return sdc_t02_s17_mod.run_efficient_pipeline_benchmark(work_dir=work_dir)
