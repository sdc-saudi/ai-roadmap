"""Collision-free package loader and isolated tmp_path fixtures for Track 08 / Level 3 Capstone."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

CAPSTONE_DIR = Path(__file__).resolve().parent.parent
STARTER_DIR = CAPSTONE_DIR / "starter"


def _load_capstone_pkg() -> Any:
    """Load starter/drift_ops_pkg under collision-free namespace without leaking into global sys.path."""
    pkg_key = "sdc_t08_p3_drift_ops_pkg"
    if pkg_key in sys.modules:
        return sys.modules[pkg_key]

    pkg_dir = STARTER_DIR / "drift_ops_pkg"
    spec = importlib.util.spec_from_file_location(
        pkg_key,
        pkg_dir / "__init__.py",
        submodule_search_locations=[str(pkg_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load L3 capstone package from {pkg_dir}")
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[pkg_key] = pkg
    spec.loader.exec_module(pkg)
    return pkg


@pytest.fixture(scope="session")
def sdc_t08_p3_pkg() -> Any:
    """Loaded starter/drift_ops_pkg under collision-free key 'sdc_t08_p3_drift_ops_pkg'."""
    return _load_capstone_pkg()


@pytest.fixture(scope="session")
def sdc_t08_p3_starter_dir() -> Path:
    """Absolute path to Level 3 Capstone starter/ directory."""
    return STARTER_DIR


@pytest.fixture(scope="session")
def sdc_t08_p3_score_windows() -> dict[str, list[float]]:
    """Deterministic reference, healthy, moderate, and severe drifted score windows."""
    rng = np.random.default_rng(42)
    return {
        "reference": rng.normal(0.30, 0.10, size=400).tolist(),
        "healthy": rng.normal(0.305, 0.10, size=400).tolist(),
        "warning": rng.normal(0.365, 0.10, size=400).tolist(),
        "critical": rng.normal(0.68, 0.14, size=400).tolist(),
    }
