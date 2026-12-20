"""Collision-free module loader and shared offline fixtures for Track 01 / Station 11."""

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
def multimodal_mod() -> Any:
    """Loaded examples/multimodal_payload_router.py under collision-free key 'sdc_t01_s11_multimodal_payload_router'."""
    return _load_unique_module(
        "sdc_t01_s11_multimodal_payload_router",
        EXAMPLES_DIR / "multimodal_payload_router.py",
    )


@pytest.fixture()
def offline_gateway(multimodal_mod: Any) -> Any:
    """Offline MultimodalGatewayClient backed by respx VCR cassette."""
    return multimodal_mod.MultimodalGatewayClient(
        cassette_path=FIXTURES_DIR / "recorded_multimodal_cassette.json",
        force_offline=True,
    )


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    """Path to bundled real binary fixtures (PNG, Digital PDF, Scanned PDF, WAV, JSON cassette)."""
    return FIXTURES_DIR
