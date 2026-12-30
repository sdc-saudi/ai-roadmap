"""Collision-free module loader and fixtures for Track 03 / Station 01 (Tensors & Autodiff)."""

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
def sdc_t03_s01_mod() -> Any:
    """Loaded examples/tensor_autodiff_engine.py under collision-free module key."""
    return _load_unique_module("sdc_t03_s01_tensors_autodiff", EXAMPLES_DIR / "tensor_autodiff_engine.py")


@pytest.fixture(scope="session")
def sdc_t03_s01_script_path() -> Path:
    """Path to examples/tensor_autodiff_engine.py for CLI verification."""
    return EXAMPLES_DIR / "tensor_autodiff_engine.py"


@pytest.fixture(scope="session")
def sdc_t03_s01_report(sdc_t03_s01_mod: Any) -> dict[str, Any]:
    """Cached deterministic benchmark output for Station 01 tests."""
    cfg = sdc_t03_s01_mod.TensorAutodiffConfig(batch_size=32, seq_len=8, in_dim=12, out_dim=6, seed=42)
    return sdc_t03_s01_mod.run_tensor_autodiff_benchmark(config=cfg)
