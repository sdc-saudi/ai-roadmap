"""Collision-free module loader for Track 05 / Station 09 (Human-in-the-Loop Approvals)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

STATION_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = STATION_DIR / "examples"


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
def hitl_mod() -> Any:
    """Loaded examples/hitl_approval_gate.py under collision-free key 'sdc_t05_s09_hitl_approval_gate'."""
    return _load_unique_module(
        "sdc_t05_s09_hitl_approval_gate",
        EXAMPLES_DIR / "hitl_approval_gate.py",
    )
