"""Collision-free package loader and isolated fixtures for Track 03 / Level 1 Capstone."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

torch.set_num_threads(1)

PROJECT_DIR = Path(__file__).resolve().parent.parent
STARTER_DIR = PROJECT_DIR / "starter"
PKG_DIR = STARTER_DIR / "neural_bench_pkg"
PKG_UNIQUE_NAME = "sdc_t03_p1_neural_bench_pkg"


def _load_unique_package() -> Any:
    """Load starter/neural_bench_pkg under unique sys.modules prefix with zero sys.path mutation."""
    if PKG_UNIQUE_NAME in sys.modules:
        return sys.modules[PKG_UNIQUE_NAME]

    init_file = PKG_DIR / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        PKG_UNIQUE_NAME,
        init_file,
        submodule_search_locations=[str(PKG_DIR)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load capstone package from {init_file}")

    pkg = importlib.util.module_from_spec(spec)
    pkg.__path__ = [str(PKG_DIR)]
    sys.modules[PKG_UNIQUE_NAME] = pkg
    spec.loader.exec_module(pkg)
    return pkg


@pytest.fixture(scope="session")
def sdc_t03_p1_pkg() -> Any:
    """Loaded starter/neural_bench_pkg under collision-free namespace."""
    return _load_unique_package()


@pytest.fixture(scope="session")
def sdc_t03_p1_starter_dir() -> Path:
    """Path to the Level 1 capstone starter/ directory."""
    return STARTER_DIR


@pytest.fixture(scope="session")
def sdc_t03_p1_ckpt_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Isolated temporary directory for SafeTensors checkpoints during session tests."""
    return tmp_path_factory.mktemp("sdc_t03_p1_ckpts")


@pytest.fixture(scope="session")
def sdc_t03_p1_report(sdc_t03_p1_pkg: Any, sdc_t03_p1_ckpt_dir: Path) -> Any:
    """Cached deterministic NeuralBenchmarkReport executed once on CPU (< 2.5s)."""
    cfg = sdc_t03_p1_pkg.BenchmarkConfig(
        n_per_class=140,
        batch_size=32,
        epochs=50,
        warmup_epochs=6,
        patience=12,
        min_delta=1e-4,
        base_lr=1.2e-2,
        weight_decay=1e-2,
        dropout_p=0.10,
        max_grad_norm=1.5,
        seed=42,
    )
    return sdc_t03_p1_pkg.run_neural_benchmark(
        config=cfg,
        checkpoint_dir=sdc_t03_p1_ckpt_dir,
        device=torch.device("cpu"),
    )
