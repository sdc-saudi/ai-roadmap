"""Collision-free module loader and fixtures for Track 01 / Station 05b (Provider Gateways & Tool Calling)."""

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
def sdc_t01_s05b_gateway_mod() -> Any:
    """Loaded examples/provider_gateway.py under unique key 'sdc_t01_s05b_provider_gateway'."""
    return _load_unique_module("sdc_t01_s05b_provider_gateway", EXAMPLES_DIR / "provider_gateway.py")


@pytest.fixture()
def sdc_t01_s05b_cassette_path() -> Path:
    """Path to the explicit offline dual-provider VCR cassette fixture."""
    return FIXTURES_DIR / "recorded_gateway_cassette.json"
