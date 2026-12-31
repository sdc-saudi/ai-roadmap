"""Collision-free package loader and fixtures for Track 03 / Level 4 Capstone."""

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
PKG_DIR = STARTER_DIR / "scalable_dl_pkg"
PKG_UNIQUE_NAME = "sdc_t03_p4_scalable_dl_pkg"


def _load_unique_package() -> Any:
    """Load starter/scalable_dl_pkg under unique sys.modules prefix with zero sys.path mutation."""
    if PKG_UNIQUE_NAME in sys.modules:
        return sys.modules[PKG_UNIQUE_NAME]

    init_file = PKG_DIR / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        PKG_UNIQUE_NAME,
        init_file,
        submodule_search_locations=[str(PKG_DIR)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load L4 capstone package from {init_file}")

    pkg = importlib.util.module_from_spec(spec)
    pkg.__path__ = [str(PKG_DIR)]
    sys.modules[PKG_UNIQUE_NAME] = pkg
    spec.loader.exec_module(pkg)
    return pkg


@pytest.fixture(scope="session")
def sdc_t03_p4_pkg() -> Any:
    """Loaded starter/scalable_dl_pkg under collision-free namespace."""
    return _load_unique_package()


@pytest.fixture(scope="session")
def sdc_t03_p4_starter_dir() -> Path:
    """Path to the Level 4 capstone starter/ directory."""
    return STARTER_DIR


@pytest.fixture(scope="session")
def sdc_t03_p4_clean_run(
    sdc_t03_p4_pkg: Any,
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Any]:
    """Cached clean promotion run (exit 0) for inspecting training, LoRA, INT8, SafeTensors & ONNX."""
    work_dir = tmp_path_factory.mktemp("sdc_t03_p4_clean")
    report = sdc_t03_p4_pkg.run_release_pipeline(
        work_dir=work_dir,
        device=torch.device("cpu"),
    )
    return work_dir, report
