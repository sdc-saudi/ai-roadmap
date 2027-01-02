"""Session-scoped collision-free package loader for Track 06 Level 4 Graduation Capstone."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")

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
def sdc_t06_p4_pkg() -> Any:
    import sdc_t06_p4_vision_platform

    return sdc_t06_p4_vision_platform


@pytest.fixture(scope="session")
def sdc_t06_p4_bundle(sdc_t06_p4_pkg: Any, tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Any]:
    art_dir = tmp_path_factory.mktemp("sdc_t06_p4_artifacts")
    cfg = sdc_t06_p4_pkg.PlatformEvalConfig(seed=42, train_steps=18)
    return sdc_t06_p4_pkg.run_platform_release_evaluation(cfg, artifact_dir=art_dir)
