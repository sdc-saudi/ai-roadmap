"""Collision-free module loader for Track 05 / Station 20 (End-to-End Agent Product)."""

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
def sdc_t05_s20_mod() -> Any:
    """Loaded examples/end_to_end_agent_product.py under collision-free key 'sdc_t05_s20_e2e'."""
    return _load_unique_module(
        "sdc_t05_s20_e2e",
        EXAMPLES_DIR / "end_to_end_agent_product.py",
    )


@pytest.fixture(scope="session")
def sdc_t05_s20_mcp_mod() -> Any:
    """Loaded examples/mcp_ops_server.py under collision-free key 'sdc_t05_s20_mcp_srv'."""
    return _load_unique_module(
        "sdc_t05_s20_mcp_srv",
        EXAMPLES_DIR / "mcp_ops_server.py",
    )


@pytest.fixture(scope="session")
def sdc_t05_s20_fixtures_dir() -> Path:
    """Path to examples/fixtures directory for Station 20."""
    return FIXTURES_DIR
