"""Collision-free module loader and shared offline SSE fixtures for Track 01 / Station 04."""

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
    """Load a station module under a globally unique sys.modules key (zero sys.path collisions)."""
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
def ux_mod() -> Any:
    """Loaded examples/resilient_ai_ux.py under collision-free key 'sdc_t01_s04_resilient_ai_ux'."""
    return _load_unique_module("sdc_t01_s04_resilient_ai_ux", EXAMPLES_DIR / "resilient_ai_ux.py")


@pytest.fixture()
def sse_scenarios(ux_mod: Any) -> dict[str, Any]:
    """Recorded bilingual SSE token streams and fault scenarios."""
    return ux_mod.load_sse_scenarios(FIXTURES_DIR / "sse_scenarios.json")
