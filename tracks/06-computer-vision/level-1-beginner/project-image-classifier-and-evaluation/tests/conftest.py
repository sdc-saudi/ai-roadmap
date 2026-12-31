"""Collision-free package path wiring and cached fixtures for Track 06 Level 1 Capstone."""

from __future__ import annotations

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

CAPSTONE_DIR = Path(__file__).resolve().parent.parent
STARTER_DIR = CAPSTONE_DIR / "starter"
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))


@pytest.fixture(scope="session")
def sdc_t06_p1_pkg() -> Any:
    """Imported modular package sdc_t06_p1_vision_qc from starter/."""
    import sdc_t06_p1_vision_qc as pkg

    return pkg


@pytest.fixture(scope="session")
def sdc_t06_p1_report(sdc_t06_p1_pkg: Any, tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Cached end-to-end deterministic VisionQCReport for Track 06 Level 1 Capstone tests."""
    out_dir = tmp_path_factory.mktemp("sdc_t06_p1_artifacts")
    cfg = sdc_t06_p1_pkg.VisionQCConfig(seed=42, epochs=15)
    return sdc_t06_p1_pkg.evaluate_vision_qc_pipeline(config=cfg, output_dir=out_dir)
