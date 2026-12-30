"""Collision-free package loader and isolated fixtures for Track 02 / Level 4 Graduation Capstone."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
STARTER_DIR = PROJECT_DIR / "starter"
PKG_DIR = STARTER_DIR / "model_validation_pkg"
PKG_UNIQUE_NAME = "sdc_t02_p4_model_validation_pkg"


def _load_unique_package() -> Any:
    """Load starter/model_validation_pkg under unique namespace 'sdc_t02_p4_*' with zero sys.path mutation."""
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
def sdc_t02_p4_pkg() -> Any:
    """Loaded starter/model_validation_pkg under collision-free namespace 'sdc_t02_p4_model_validation_pkg'."""
    return _load_unique_package()


@pytest.fixture(scope="session")
def sdc_t02_p4_starter_dir() -> Path:
    """Absolute path to the Level 4 capstone starter/ directory."""
    return STARTER_DIR


@pytest.fixture(scope="session")
def sdc_t02_p4_clean_report(sdc_t02_p4_pkg: Any, tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Cached clean end-to-end SignedValidationReport for read-only assertions."""
    wd = tmp_path_factory.mktemp("sdc_t02_p4_clean")
    return sdc_t02_p4_pkg.run_validation_pipeline(scenario="clean", work_dir=wd)
