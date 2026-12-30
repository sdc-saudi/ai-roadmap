"""Collision-free package loader and isolated fixtures for Track 02 / Level 3 Capstone."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
STARTER_DIR = PROJECT_DIR / "starter"
PKG_DIR = STARTER_DIR / "l3_benchmark_pkg"
PKG_UNIQUE_NAME = "sdc_t02_p3_l3_benchmark_pkg"


def _load_unique_package() -> Any:
    """Load starter/l3_benchmark_pkg under unique sys.modules prefix 'sdc_t02_p3_*' with zero sys.path mutation."""
    if PKG_UNIQUE_NAME in sys.modules:
        return sys.modules[PKG_UNIQUE_NAME]

    init_file = PKG_DIR / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        PKG_UNIQUE_NAME,
        init_file,
        submodule_search_locations=[str(PKG_DIR)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load L3 capstone package from {init_file}")

    pkg = importlib.util.module_from_spec(spec)
    pkg.__path__ = [str(PKG_DIR)]
    sys.modules[PKG_UNIQUE_NAME] = pkg
    spec.loader.exec_module(pkg)
    return pkg


@pytest.fixture(scope="session")
def sdc_t02_p3_pkg() -> Any:
    """Loaded starter/l3_benchmark_pkg under collision-free namespace 'sdc_t02_p3_l3_benchmark_pkg'."""
    return _load_unique_package()


@pytest.fixture(scope="session")
def sdc_t02_p3_starter_dir() -> Path:
    """Absolute path to the Level 3 capstone starter/ directory."""
    return STARTER_DIR


@pytest.fixture(scope="session")
def sdc_t02_p3_report(sdc_t02_p3_pkg: Any) -> Any:
    """Cached end-to-end L3BenchmarkReport for read-only verification across tests."""
    return sdc_t02_p3_pkg.run_l3_benchmark(seed=42)
