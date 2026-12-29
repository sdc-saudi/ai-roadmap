"""Collision-free module loader and isolated SQLite MLflow fixtures for Track 08 / Station 06."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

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
def sdc_t08_s06_mod() -> Any:
    """Loaded examples/experiment_tracker.py under collision-free key 'sdc_t08_s06_tracker'."""
    return _load_unique_module(
        "sdc_t08_s06_tracker",
        EXAMPLES_DIR / "experiment_tracker.py",
    )


@pytest.fixture(scope="module")
def sdc_t08_s06_sweep(
    sdc_t08_s06_mod: Any, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Any, str, str, list[Any]]:
    """Run a 5-run MLflow sweep completely isolated inside a per-worker tmp_path_factory dir."""
    store_dir = tmp_path_factory.mktemp("sdc_t08_s06_mlflow_store")
    return sdc_t08_s06_mod.run_hyperparameter_sweep(store_dir)
