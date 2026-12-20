"""Collision-free module loader and shared VCR fixtures for Track 01 / Station 01."""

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
    """Load a station module under a globally unique sys.modules key (zero sys.path mutation)."""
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
def lifecycle_mod() -> Any:
    """Loaded examples/ai_lifecycle_simulator.py under unique key 'sdc_t01_s01_lifecycle'."""
    return _load_unique_module("sdc_t01_s01_lifecycle", EXAMPLES_DIR / "ai_lifecycle_simulator.py")


@pytest.fixture(scope="session")
def cassette_path() -> Path:
    """Path to the recorded OpenAI/Anthropic JSON VCR HTTP cassette fixture."""
    return FIXTURES_DIR / "recorded_provider_cassette.json"
