"""Collision-free module loader and shared VCR fixtures for Track 05 / Station 06."""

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
def dag_mod() -> Any:
    """Loaded examples/dag_planner_orchestrator.py under collision-free key 'sdc_t05_s06_dag_planner_orchestrator'."""
    return _load_unique_module(
        "sdc_t05_s06_dag_planner_orchestrator",
        EXAMPLES_DIR / "dag_planner_orchestrator.py",
    )


@pytest.fixture(scope="session")
def replan_cassette_path() -> Path:
    """Absolute path to recorded OpenAI Responses API replanning VCR cassette."""
    return FIXTURES_DIR / "recorded_replan_cassette.json"
