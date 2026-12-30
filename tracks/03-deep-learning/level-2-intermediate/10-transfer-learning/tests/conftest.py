"""Collision-free module loader and fixtures for Track 03 / Station 10 (Transfer Learning)."""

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
def sdc_t03_s10_mod() -> Any:
    """Loaded examples/transfer_learning_stages.py under collision-free module key."""
    return _load_unique_module(
        "sdc_t03_s10_transfer_learning",
        EXAMPLES_DIR / "transfer_learning_stages.py",
    )


@pytest.fixture(scope="session")
def sdc_t03_s10_report(sdc_t03_s10_mod: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Cached deterministic Station 10 lab report on CPU (< 3s)."""
    work_dir = tmp_path_factory.mktemp("sdc_t03_s10_artifacts")
    cfg = sdc_t03_s10_mod.TransferLabConfig(pretrain_epochs=15, adapt_epochs=24, warmup_epochs=8, seed=42)
    return sdc_t03_s10_mod.run_transfer_learning_lab(config=cfg, work_dir=work_dir, device=torch.device("cpu"))
