"""Collision-free module loader and fixtures for Track 06 / Station 02 (OpenCV & Image Processing)."""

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

cv2.setNumThreads(1)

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
def sdc_t06_s02_mod() -> Any:
    """Loaded examples/opencv_filters_and_morph.py under collision-free module key."""
    return _load_unique_module("sdc_t06_s02_opencv_processing", EXAMPLES_DIR / "opencv_filters_and_morph.py")


@pytest.fixture(scope="session")
def sdc_t06_s02_script_path() -> Path:
    """Path to examples/opencv_filters_and_morph.py for CLI verification."""
    return EXAMPLES_DIR / "opencv_filters_and_morph.py"


@pytest.fixture(scope="session")
def sdc_t06_s02_report(sdc_t06_s02_mod: Any) -> dict[str, Any]:
    """Cached deterministic benchmark output for Track 06 / Station 02 tests."""
    cfg = sdc_t06_s02_mod.OpenCVProcessingConfig(seed=42, separable_ksize=15, separable_sigma=3.0)
    return sdc_t06_s02_mod.run_opencv_processing_lab(config=cfg)
