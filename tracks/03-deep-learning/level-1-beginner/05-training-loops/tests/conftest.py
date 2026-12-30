"""Collision-free module loader and fixtures for Track 03 / Station 05 (Training Loops)."""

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
def sdc_t03_s05_mod() -> Any:
    """Loaded examples/pytorch_style_training_loop.py under collision-free module key."""
    return _load_unique_module("sdc_t03_s05_training_loops", EXAMPLES_DIR / "pytorch_style_training_loop.py")


@pytest.fixture(scope="session")
def sdc_t03_s05_script_path() -> Path:
    """Path to examples/pytorch_style_training_loop.py for CLI verification."""
    return EXAMPLES_DIR / "pytorch_style_training_loop.py"


@pytest.fixture(scope="session")
def sdc_t03_s05_report(sdc_t03_s05_mod: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Cached deterministic training-loop lab report using an isolated tmp checkpoint dir (< 2s on CPU)."""
    ckpt_dir = tmp_path_factory.mktemp("sdc_t03_s05_ckpts")
    cfg = sdc_t03_s05_mod.TrainingLoopConfig(
        n_per_class=120,
        noise_std=0.18,
        hidden_dim=48,
        batch_size=36,
        epochs=55,
        patience=10,
        min_delta=1e-4,
        base_lr=1.2e-2,
        max_grad_norm=1.5,
        dropout_p=0.20,
        weight_decay=4e-2,
        seed=42,
    )
    return sdc_t03_s05_mod.run_training_loops_lab(config=cfg, checkpoint_dir=ckpt_dir, device=torch.device("cpu"))
