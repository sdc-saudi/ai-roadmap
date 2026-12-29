"""Collision-free module loader and K8s/OpenTofu fixtures for Track 08 / Station 10b."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

STATION_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = STATION_DIR / "examples"


def _load_unique_module(module_name: str, file_path: Path) -> Any:
    """Load a station module under a globally unique sys.modules key without mutating sys.path."""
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
def sdc_t08_s10b_mod() -> Any:
    """Loaded examples/k8s_iac_policy_audit.py under collision-free key 'sdc_t08_s10b_audit'."""
    return _load_unique_module(
        "sdc_t08_s10b_audit",
        EXAMPLES_DIR / "k8s_iac_policy_audit.py",
    )


@pytest.fixture(scope="session")
def sdc_t08_s10b_examples_dir() -> Path:
    """Absolute path to Station 10b examples/ directory."""
    return EXAMPLES_DIR
