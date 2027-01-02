"""Collision-free package loader and session fixtures for Track 06 Level 3 Capstone."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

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
def sdc_t06_p3_pkg() -> Any:
    """Loaded sdc_t06_p3_vlm_pose package."""
    import sdc_t06_p3_vlm_pose

    return sdc_t06_p3_vlm_pose


@pytest.fixture(scope="session")
def sdc_t06_p3_report(sdc_t06_p3_pkg: Any, tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Cached deterministic capstone report for acceptance tests."""
    out_dir = tmp_path_factory.mktemp("sdc_t06_p3_artifacts")
    cfg = sdc_t06_p3_pkg.CapstoneConfig(seed=42)
    return sdc_t06_p3_pkg.run_capstone_evaluation(cfg, output_dir=out_dir)
