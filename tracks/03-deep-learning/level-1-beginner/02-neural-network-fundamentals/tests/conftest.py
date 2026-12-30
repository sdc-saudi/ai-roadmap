"""Collision-free module loader and fixtures for Track 03 / Station 02 (Neural Network Fundamentals)."""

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
def sdc_t03_s02_mod() -> Any:
    """Loaded examples/mlp_forward_activations.py under collision-free module key."""
    return _load_unique_module("sdc_t03_s02_nn_fundamentals", EXAMPLES_DIR / "mlp_forward_activations.py")


@pytest.fixture(scope="session")
def sdc_t03_s02_script_path() -> Path:
    """Path to examples/mlp_forward_activations.py for CLI verification."""
    return EXAMPLES_DIR / "mlp_forward_activations.py"


@pytest.fixture(scope="session")
def sdc_t03_s02_report(sdc_t03_s02_mod: Any) -> dict[str, Any]:
    """Cached compact deterministic benchmark output for Station 02 tests (< 2s on CPU)."""
    cfg = sdc_t03_s02_mod.NNFundamentalsConfig(
        depth=12,
        width=64,
        probe_batch=96,
        n_train=256,
        n_val=128,
        epochs=45,
        seed=42,
    )
    return sdc_t03_s02_mod.run_nn_fundamentals_benchmark(config=cfg)
