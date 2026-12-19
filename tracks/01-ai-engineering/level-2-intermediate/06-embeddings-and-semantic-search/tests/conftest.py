"""Collision-free module loader and fixtures for Track 01 / Station 06 (Embeddings & Semantic Search)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

STATION_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = STATION_DIR / "examples"
FIXTURES_DIR = EXAMPLES_DIR / "fixtures"


def _load_unique_module(module_name: str, file_path: Path) -> Any:
    """Load station module under a globally unique `sys.modules` key (zero cross-station collisions)."""
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module {module_name!r} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def sdc_t01_s06_search_mod() -> Any:
    """Loaded examples/semantic_search_engine.py under unique key 'sdc_t01_s06_semantic_search_engine'."""
    return _load_unique_module("sdc_t01_s06_semantic_search_engine", EXAMPLES_DIR / "semantic_search_engine.py")


@pytest.fixture(scope="session")
def sdc_t01_s06_fixture_path() -> Path:
    """Path to the deterministic 256-dim Matryoshka multilingual embedding fixture JSON."""
    return FIXTURES_DIR / "multilingual_embeddings_fixture.json"
