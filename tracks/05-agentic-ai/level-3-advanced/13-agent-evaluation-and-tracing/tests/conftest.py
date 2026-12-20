"""Collision-free module loader for Track 05 / Station 13 (Agent Evaluation and Tracing)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

STATION_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = STATION_DIR / "examples"


def _load_unique_module(module_name: str, file_path: Path) -> Any:
    """Load a station module under a globally unique sys.modules key with zero sys.path collisions."""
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
def sdc_t05_s13_mod() -> Any:
    """Loaded examples/agent_tracer_evaluator.py under collision-free key 'sdc_t05_s13_agent_tracer'."""
    return _load_unique_module(
        "sdc_t05_s13_agent_tracer",
        EXAMPLES_DIR / "agent_tracer_evaluator.py",
    )


@pytest.fixture()
def sdc_t05_s13_clock(sdc_t05_s13_mod: Any) -> Any:
    """Fresh deterministic clock for zero-sleep OpenTelemetry span instrumentation."""
    return sdc_t05_s13_mod.DeterministicClock()
