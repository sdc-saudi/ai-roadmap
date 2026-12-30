"""Collision-free module loader and fixtures for Track 03 / Station 03 (Losses and Optimizers)."""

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
def sdc_t03_s03_mod() -> Any:
    """Loaded examples/losses_and_optimizers.py under collision-free module key."""
    return _load_unique_module("sdc_t03_s03_losses_optimizers", EXAMPLES_DIR / "losses_and_optimizers.py")


@pytest.fixture(scope="session")
def sdc_t03_s03_script_path() -> Path:
    """Path to examples/losses_and_optimizers.py for CLI verification."""
    return EXAMPLES_DIR / "losses_and_optimizers.py"


@pytest.fixture(scope="session")
def sdc_t03_s03_report(sdc_t03_s03_mod: Any) -> dict[str, Any]:
    """Cached compact deterministic benchmark output for Station 03 tests (< 2s on CPU)."""
    cfg = sdc_t03_s03_mod.LossesOptimizersConfig(
        extreme_logit_scale=100.0,
        n_train=240,
        n_val=120,
        hidden_dim=48,
        epochs=36,
        warmup_epochs=6,
        batch_size=32,
        max_grad_norm=1.0,
        weight_decay=2e-2,
        seed=42,
    )
    return sdc_t03_s03_mod.run_losses_optimizers_benchmark(config=cfg, device=torch.device("cpu"))
