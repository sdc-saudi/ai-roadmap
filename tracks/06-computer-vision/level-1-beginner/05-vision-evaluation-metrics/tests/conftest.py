"""Collision-free module loader and fixtures for Track 06 / Station 05 (Vision Evaluation Metrics)."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import pytest
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)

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
def sdc_t06_s05_mod() -> Any:
    """Loaded examples/vision_metrics_suite.py under collision-free module key."""
    return _load_unique_module("sdc_t06_s05_vision_metrics", EXAMPLES_DIR / "vision_metrics_suite.py")


@pytest.fixture(scope="session")
def sdc_t06_s05_script_path() -> Path:
    """Path to examples/vision_metrics_suite.py for CLI verification."""
    return EXAMPLES_DIR / "vision_metrics_suite.py"


@pytest.fixture(scope="session")
def sdc_t06_s05_report(sdc_t06_s05_mod: Any) -> dict[str, Any]:
    """Cached deterministic benchmark output for Track 06 / Station 05 tests."""
    cfg = sdc_t06_s05_mod.VisionMetricsConfig(seed=42)
    return sdc_t06_s05_mod.run_vision_metrics_suite(config=cfg)
