"""Collision-free module loader and fixtures for Track 03 / Station 04 (Backpropagation Implementation)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

torch.set_num_threads(1)

STATION_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = STATION_DIR / "examples"


def _load_unique_module(module_name: str, file_path: Path) -> Any:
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
def sdc_t03_s04_mod() -> Any:
    """Loaded examples/manual_backprop_gradcheck.py under collision-free module key."""
    return _load_unique_module("sdc_t03_s04_backprop", EXAMPLES_DIR / "manual_backprop_gradcheck.py")


@pytest.fixture(scope="session")
def sdc_t03_s04_script_path() -> Path:
    """Path to examples/manual_backprop_gradcheck.py for CLI verification."""
    return EXAMPLES_DIR / "manual_backprop_gradcheck.py"


@pytest.fixture(scope="session")
def sdc_t03_s04_report(sdc_t03_s04_mod: Any) -> dict[str, Any]:
    """Cached deterministic batched backprop & gradcheck report for Station 04 (< 1s on CPU)."""
    cfg = sdc_t03_s04_mod.BackpropLabConfig(
        batch_size=16,
        in_dim=6,
        hidden_dim=12,
        num_classes=4,
        activation="silu",
        seed=42,
    )
    return sdc_t03_s04_mod.run_backprop_benchmark(config=cfg)
