"""Collision-free module loader and fixtures for Track 03 / Station 16 (Architecture Selection & Profiling)."""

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
def sdc_t03_s16_mod() -> Any:
    """Loaded examples/arch_pareto_benchmark.py under collision-free module key."""
    return _load_unique_module(
        "sdc_t03_s16_arch_pareto",
        EXAMPLES_DIR / "arch_pareto_benchmark.py",
    )


@pytest.fixture(scope="session")
def sdc_t03_s16_report(sdc_t03_s16_mod: Any) -> Any:
    """Cached deterministic Station 16 MoE, Roofline, profiler & dynamo report on CPU."""
    cfg = sdc_t03_s16_mod.ArchBenchmarkConfig(seed=42)
    return sdc_t03_s16_mod.run_arch_benchmark_lab(config=cfg, device=torch.device("cpu"))
