"""Collision-free module loader and shared offline fixtures for Track 01 / Station 17."""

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
def sdc_t01_s17_mod() -> Any:
    """Loaded examples/load_and_slo_tester.py under collision-free prefix 'sdc_t01_s17_*'."""
    return _load_unique_module("sdc_t01_s17_load_and_slo_tester", EXAMPLES_DIR / "load_and_slo_tester.py")


@pytest.fixture(scope="session")
def sdc_t01_s17_locust_mod() -> Any:
    """Loaded examples/locustfile.reference.py under collision-free prefix 'sdc_t01_s17_*'."""
    return _load_unique_module("sdc_t01_s17_locustfile_ref", EXAMPLES_DIR / "locustfile.reference.py")
