"""Collision-free module loader and fixtures for Track 04 / Station 16b (GRPO & Test-Time Compute)."""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=FutureWarning, module="peft")

import pytest  # noqa: E402
import torch  # noqa: E402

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
def sdc_t04_s16b_mod() -> Any:
    """Loaded examples/grpo_and_test_time_compute.py under a unique module key."""
    return _load_unique_module(
        "sdc_t04_s16b_grpo_ttc",
        EXAMPLES_DIR / "grpo_and_test_time_compute.py",
    )


@pytest.fixture(scope="session")
def sdc_t04_s16b_bundle(sdc_t04_s16b_mod: Any) -> tuple[Any, dict[str, Any]]:
    """Cached deterministic Station 16b report and artifacts (< 3.0s on CPU)."""
    cfg = sdc_t04_s16b_mod.GRPOLabConfig(seed=42)
    return sdc_t04_s16b_mod.run_grpo_reasoning_lab(config=cfg)
