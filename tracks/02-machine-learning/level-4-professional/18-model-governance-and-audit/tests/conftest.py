"""Isolated fixtures for Track 02 / Station 18 (ML Model Governance & Saudi PDPL Release Auditor)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

STATION_DIR = Path(__file__).resolve().parent.parent
MOD_UNIQUE_NAME = "sdc_t02_s18_governance_auditor"


def _load_station_module() -> Any:
    if MOD_UNIQUE_NAME in sys.modules:
        return sys.modules[MOD_UNIQUE_NAME]
    mod_path = STATION_DIR / "examples" / "governance_audit_scorer.py"
    spec = importlib.util.spec_from_file_location(MOD_UNIQUE_NAME, mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load Station 18 module from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[MOD_UNIQUE_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def sdc_t02_s18_mod() -> Any:
    """Loaded Station 18 module under collision-free name 'sdc_t02_s18_governance_auditor'."""
    return _load_station_module()


@pytest.fixture(scope="session")
def sdc_t02_s18_station_dir() -> Path:
    """Absolute path to Station 18 directory."""
    return STATION_DIR


@pytest.fixture(scope="session")
def sdc_t02_s18_artifacts_dir() -> Path:
    """Absolute path to bundled Station 18 JSON audit artifacts."""
    return STATION_DIR / "examples" / "artifacts"
