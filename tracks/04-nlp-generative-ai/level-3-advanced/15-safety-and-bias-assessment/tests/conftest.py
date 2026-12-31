"""Collision-free module loader and fixtures for Track 04 / Station 15."""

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
def sdc_t04_s15_mod() -> Any:
    """Loaded examples/safety_and_bias_evaluator.py under a unique module key."""
    return _load_unique_module(
        "sdc_t04_s15_safety_guardrail",
        EXAMPLES_DIR / "safety_and_bias_evaluator.py",
    )


@pytest.fixture(scope="session")
def sdc_t04_s15_bundle(sdc_t04_s15_mod: Any) -> tuple[Any, dict[str, Any]]:
    """Cached deterministic Station 15 report and artifacts (< 2.5s on CPU)."""
    cfg = sdc_t04_s15_mod.SafetyLabConfig(seed=42, train_steps=90, learning_rate=4e-3)
    return sdc_t04_s15_mod.run_safety_and_bias_lab(config=cfg)
