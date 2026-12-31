"""Collision-free module loader and fixtures for Track 04 / Station 18 (Benchmarking & Red Teaming)."""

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
def sdc_t04_s18_mod() -> Any:
    """Loaded examples/red_team_benchmark_runner.py under a unique module key."""
    return _load_unique_module(
        "sdc_t04_s18_red_team_slo",
        EXAMPLES_DIR / "red_team_benchmark_runner.py",
    )


@pytest.fixture(scope="session")
def sdc_t04_s18_bundle(sdc_t04_s18_mod: Any) -> tuple[Any, dict[str, Any]]:
    """Cached deterministic Station 18 report and artifacts (< 3.0s on CPU)."""
    cfg = sdc_t04_s18_mod.RedTeamLabConfig(seed=42)
    return sdc_t04_s18_mod.run_red_team_and_slo_lab(config=cfg)
