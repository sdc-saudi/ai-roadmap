"""Collision-free package loader and isolated fixtures for Track 02 / Level 1 Capstone."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
STARTER_DIR = PROJECT_DIR / "starter"
PKG_DIR = STARTER_DIR / "leakage_safe_pkg"
PKG_UNIQUE_NAME = "sdc_t02_p1_leakage_safe_pkg"


def _load_unique_package() -> Any:
    """Load starter/leakage_safe_pkg under unique sys.modules prefix 'sdc_t02_p1_*' with zero sys.path mutation."""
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
def sdc_t02_p1_pkg() -> Any:
    """Loaded starter/leakage_safe_pkg under collision-free namespace 'sdc_t02_p1_leakage_safe_pkg'."""
    return _load_unique_package()


@pytest.fixture(scope="session")
def sdc_t02_p1_starter_dir() -> Path:
    """Absolute path to the Level 1 capstone starter/ directory."""
    return STARTER_DIR


@pytest.fixture(scope="session")
def sdc_t02_p1_dataset(sdc_t02_p1_pkg: Any) -> Any:
    """Deterministic multi-entity temporal dataset (~1,200 rows, 150 entities) shared across read-only tests."""
    return sdc_t02_p1_pkg.generate_temporal_entity_dataset(n_entities=150, periods_per_entity=8, seed=42)


@pytest.fixture(scope="session")
def sdc_t02_p1_benchmark(sdc_t02_p1_pkg: Any) -> dict[str, Any]:
    """End-to-end capstone benchmark output cached for read-only assertions."""
    return sdc_t02_p1_pkg.run_capstone_benchmark(seed=42)
