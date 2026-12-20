"""Collision-free package loader and shared offline fixtures for Track 05 / Level 1 Capstone."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
STARTER_DIR = PROJECT_DIR / "starter"
PKG_DIR = STARTER_DIR / "safe_agent_pkg"
FIXTURES_DIR = STARTER_DIR / "fixtures"
PKG_UNIQUE_NAME = "sdc_t05_p1_safe_agent_pkg"


def _load_unique_package() -> Any:
    """Load starter/safe_agent_pkg under unique sys.modules prefix 'sdc_t05_p1_*' with zero sys.path mutation."""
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
def safe_agent_pkg() -> Any:
    """Loaded starter/safe_agent_pkg under collision-free namespace 'sdc_t05_p1_safe_agent_pkg'."""
    return _load_unique_package()


@pytest.fixture(scope="session")
def golden_cases_path() -> Path:
    """Path to the 14-case bilingual golden evaluation JSONL file."""
    return FIXTURES_DIR / "golden_agent_cases.jsonl"


@pytest.fixture(scope="session")
def capstone_cassette_path() -> Path:
    """Path to the recorded OpenAI Responses HTTP VCR cassette JSON file."""
    return FIXTURES_DIR / "recorded_agent_cassette.json"
