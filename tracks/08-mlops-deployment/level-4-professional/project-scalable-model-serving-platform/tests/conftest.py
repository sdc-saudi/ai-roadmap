"""Collision-free package loader and isolated fixtures for Track 08 / Level 4 Graduation Capstone."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

CAPSTONE_DIR = Path(__file__).resolve().parent.parent
STARTER_DIR = CAPSTONE_DIR / "starter"
PKG_DIR = STARTER_DIR / "platform_pkg"
PKG_ALIAS = "sdc_t08_p4_platform_pkg"


def _load_capstone_pkg() -> types.ModuleType:
    """Load starter/platform_pkg under a globally unique package name without polluting sys.path."""
    if PKG_ALIAS in sys.modules:
        return sys.modules[PKG_ALIAS]

    pkg = types.ModuleType(PKG_ALIAS)
    pkg.__path__ = [str(PKG_DIR)]
    pkg.__package__ = PKG_ALIAS
    sys.modules[PKG_ALIAS] = pkg

    for sub in ("models", "registry", "router", "telemetry", "drift_and_gate", "app"):
        full_name = f"{PKG_ALIAS}.{sub}"
        spec = importlib.util.spec_from_file_location(full_name, PKG_DIR / f"{sub}.py")
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load {full_name}")
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = PKG_ALIAS
        sys.modules[full_name] = mod
        spec.loader.exec_module(mod)
        setattr(pkg, sub, mod)

    return pkg


@pytest.fixture(scope="session")
def sdc_t08_p4_pkg() -> types.ModuleType:
    """Collision-free handle to starter/platform_pkg modules."""
    return _load_capstone_pkg()


@pytest.fixture(scope="module")
def sdc_t08_p4_shared_app(
    sdc_t08_p4_pkg: types.ModuleType, tmp_path_factory: pytest.TempPathFactory
) -> Any:
    """Module-scoped isolated FastAPI L4 platform instance for non-destructive endpoint checks."""
    work_dir = tmp_path_factory.mktemp("l4_shared_state")
    app = sdc_t08_p4_pkg.app.create_platform_app(
        work_dir=work_dir, canary_pct=30, shutdown_telemetry_on_exit=False
    )
    yield app
    app.state.telemetry.shutdown()


@pytest.fixture()
def sdc_t08_p4_app(sdc_t08_p4_pkg: types.ModuleType, tmp_path: Path) -> Any:
    """Fresh tmp_path-isolated FastAPI L4 platform instance for mutating rollback/promotion/tamper tests."""
    return sdc_t08_p4_pkg.app.create_platform_app(work_dir=tmp_path / "l4_state", canary_pct=30)
