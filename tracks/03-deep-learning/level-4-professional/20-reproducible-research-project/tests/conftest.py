"""Collision-free module loader and fixtures for Track 03 / Station 20 (Reproducible Research)."""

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
def sdc_t03_s20_mod() -> Any:
    """Loaded examples/reproducible_ablation_harness.py under a unique sys.modules key."""
    return _load_unique_module(
        "sdc_t03_s20_reproducible_ablation",
        EXAMPLES_DIR / "reproducible_ablation_harness.py",
    )


@pytest.fixture(scope="session")
def sdc_t03_s20_report(sdc_t03_s20_mod: Any) -> Any:
    """Cached deterministic 5-seed PyTorch ablation report executed once on CPU."""
    return sdc_t03_s20_mod.run_reproducible_ablation_lab(
        seeds=(11, 22, 33, 44, 55),
        device=torch.device("cpu"),
    )
