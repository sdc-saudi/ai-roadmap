"""Collision-free module loader for Track 08 / Station 03 (REST Serving & FastAPI + ONNX)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

STATION_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = STATION_DIR / "examples"


def _load_unique_module(module_name: str, file_path: Path) -> Any:
    """Load a station module under a globally unique sys.modules key with zero sys.path collisions."""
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
def sdc_t08_s03_mod() -> Any:
    """Loaded examples/onnx_serving_api.py under collision-free key 'sdc_t08_s03_onnx_api'."""
    return _load_unique_module(
        "sdc_t08_s03_onnx_api",
        EXAMPLES_DIR / "onnx_serving_api.py",
    )


@pytest.fixture
def sdc_t08_s03_artifact(sdc_t08_s03_mod: Any, tmp_path: Path) -> tuple[Any, Path, Any]:
    """Export a fresh deterministic ONNX artifact + manifest into an isolated tmp_path."""
    return sdc_t08_s03_mod.train_and_export_onnx_artifact(tmp_path / "artifacts")
