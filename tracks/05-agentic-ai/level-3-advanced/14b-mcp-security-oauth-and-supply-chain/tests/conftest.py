"""Collision-free module loader for Track 05 / Station 14b (MCP Security, OAuth 2.1 & Supply Chain)."""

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
def sdc_t05_s14b_mod() -> Any:
    """Loaded examples/mcp_security_oauth_lab.py under collision-free key 'sdc_t05_s14b_lab'."""
    return _load_unique_module(
        "sdc_t05_s14b_lab",
        EXAMPLES_DIR / "mcp_security_oauth_lab.py",
    )


@pytest.fixture(scope="session")
def sdc_t05_s14b_cassette_path() -> Path:
    """Path to the recorded OAuth 2.1 + RFC 9728 + MCP VCR cassette."""
    return EXAMPLES_DIR / "fixtures" / "recorded_oauth_mcp_cassette.json"
