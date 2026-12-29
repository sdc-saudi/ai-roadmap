"""Collision-free module loader and isolated on-disk DVC/safetensors fixtures for Track 08 / Station 07."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

STATION_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = STATION_DIR / "examples"


def _load_unique_module(module_name: str, file_path: Path) -> Any:
    """Load a station module under a globally unique sys.modules key without sys.path mutation."""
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
def sdc_t08_s07_mod() -> Any:
    """Loaded examples/content_version_store.py under collision-free key 'sdc_t08_s07_version_store'."""
    return _load_unique_module(
        "sdc_t08_s07_version_store",
        EXAMPLES_DIR / "content_version_store.py",
    )


@pytest.fixture()
def sdc_t08_s07_store(sdc_t08_s07_mod: Any, tmp_path: Path) -> Any:
    """Isolated on-disk DiskContentVersionStore rooted inside pytest tmp_path."""
    return sdc_t08_s07_mod.DiskContentVersionStore(tmp_path / "version_repo")
