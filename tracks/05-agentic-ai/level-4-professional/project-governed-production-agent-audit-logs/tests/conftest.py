"""Collision-free package loader and shared fixtures for Track 05 / Level 4 Graduation Capstone."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
STARTER_DIR = PROJECT_DIR / "starter"
PKG_DIR = STARTER_DIR / "governed_agent_pkg"
FIXTURES_DIR = STARTER_DIR / "fixtures"
PKG_UNIQUE_NAME = "sdc_t05_p4_governed_agent_pkg"


def _load_unique_package() -> Any:
    """Load starter/governed_agent_pkg under collision-free prefix 'sdc_t05_p4_*'."""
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
def sdc_t05_p4_pkg() -> Any:
    """Loaded starter/governed_agent_pkg under unique namespace 'sdc_t05_p4_governed_agent_pkg'."""
    return _load_unique_package()


@pytest.fixture(scope="session")
def sdc_t05_p4_starter_dir() -> Path:
    """Path to starter/ directory for Dockerfile, .dockerignore & CI YAML contract verification."""
    return STARTER_DIR


@pytest.fixture(scope="session")
def sdc_t05_p4_fixtures_dir() -> Path:
    """Path to starter/fixtures directory."""
    return FIXTURES_DIR
