"""Collision-free package loader and isolated fixtures for Track 08 / Level 1 Capstone."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
STARTER_DIR = PROJECT_DIR / "starter"
PKG_DIR = STARTER_DIR / "model_api_pkg"
PKG_UNIQUE_NAME = "sdc_t08_p1_model_api_pkg"


def _load_unique_package() -> Any:
    """Load starter/model_api_pkg under unique sys.modules prefix 'sdc_t08_p1_*' with zero sys.path mutation."""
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
def sdc_t08_p1_pkg() -> Any:
    """Loaded starter/model_api_pkg under collision-free namespace 'sdc_t08_p1_model_api_pkg'."""
    return _load_unique_package()


@pytest.fixture(scope="session")
def sdc_t08_p1_starter_dir() -> Path:
    """Path to the Level 1 capstone starter/ directory."""
    return STARTER_DIR


@pytest.fixture
def sdc_t08_p1_artifact(sdc_t08_p1_pkg: Any, tmp_path: Path) -> tuple[Any, Path, Any, Any]:
    """Train and export a fresh deterministic ONNX artifact + manifest into tmp_path."""
    return sdc_t08_p1_pkg.train_and_export_onnx(tmp_path / "artifacts")
