"""Collision-free package loader and isolated fixtures for Track 03 / Level 2 Capstone."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

torch.set_num_threads(1)

PROJECT_DIR = Path(__file__).resolve().parent.parent
STARTER_DIR = PROJECT_DIR / "starter"
PKG_DIR = STARTER_DIR / "dl_transfer_pkg"
PKG_UNIQUE_NAME = "sdc_t03_p2_dl_transfer_pkg"


def _load_unique_package() -> Any:
    """Load starter/dl_transfer_pkg under unique sys.modules prefix with zero sys.path mutation."""
    if PKG_UNIQUE_NAME in sys.modules:
        return sys.modules[PKG_UNIQUE_NAME]

    init_file = PKG_DIR / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        PKG_UNIQUE_NAME,
        init_file,
        submodule_search_locations=[str(PKG_DIR)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load capstone package from {init_file}")

    pkg = importlib.util.module_from_spec(spec)
    pkg.__path__ = [str(PKG_DIR)]
    sys.modules[PKG_UNIQUE_NAME] = pkg
    spec.loader.exec_module(pkg)
    return pkg


@pytest.fixture(scope="session")
def sdc_t03_p2_pkg() -> Any:
    """Loaded starter/dl_transfer_pkg under collision-free namespace."""
    return _load_unique_package()


@pytest.fixture(scope="session")
def sdc_t03_p2_starter_dir() -> Path:
    """Path to the Level 2 capstone starter/ directory."""
    return STARTER_DIR


@pytest.fixture(scope="session")
def sdc_t03_p2_artifacts_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Isolated temporary directory for SafeTensors and ONNX artifacts."""
    return tmp_path_factory.mktemp("sdc_t03_p2_artifacts")


@pytest.fixture(scope="session")
def sdc_t03_p2_report(sdc_t03_p2_pkg: Any, sdc_t03_p2_artifacts_dir: Path) -> Any:
    """Cached deterministic TransferBenchmarkReport executed once on CPU (< 3.5s)."""
    cfg = sdc_t03_p2_pkg.TransferBenchmarkConfig(
        source_train=120,
        target_train=15,
        target_val=60,
        batch_size=8,
        pretrain_epochs=10,
        adapt_epochs=14,
        warmup_epochs=5,
        lr_backbone=2e-4,
        lr_head=2e-3,
        max_grad_norm=1.5,
        seed=42,
    )
    return sdc_t03_p2_pkg.run_transfer_benchmark(
        config=cfg,
        artifacts_dir=sdc_t03_p2_artifacts_dir,
        device=torch.device("cpu"),
    )
