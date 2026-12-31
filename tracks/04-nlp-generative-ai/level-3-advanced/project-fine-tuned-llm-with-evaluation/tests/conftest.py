"""Collision-free package loader and isolated fixtures for Track 04 / Level 3 Capstone."""

from __future__ import annotations

import importlib.util
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
warnings.filterwarnings("ignore", category=FutureWarning, module="peft")

torch.set_num_threads(1)

PROJECT_DIR = Path(__file__).resolve().parent.parent
STARTER_DIR = PROJECT_DIR / "starter"
PKG_DIR = STARTER_DIR / "sdc_t04_p3_llm_eval"
PKG_UNIQUE_NAME = "sdc_t04_p3_llm_eval_pkg"


def _load_unique_package() -> Any:
    """Load starter/sdc_t04_p3_llm_eval under a unique namespace with zero sys.path collision."""
    if PKG_UNIQUE_NAME in sys.modules:
        return sys.modules[PKG_UNIQUE_NAME]

    init_file = PKG_DIR / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        PKG_UNIQUE_NAME,
        init_file,
        submodule_search_locations=[str(PKG_DIR)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load L3 capstone package from {init_file}")

    pkg = importlib.util.module_from_spec(spec)
    pkg.__path__ = [str(PKG_DIR)]
    sys.modules[PKG_UNIQUE_NAME] = pkg
    spec.loader.exec_module(pkg)
    return pkg


@pytest.fixture(scope="session")
def sdc_t04_p3_pkg() -> Any:
    """Loaded starter/sdc_t04_p3_llm_eval package."""
    return _load_unique_package()


@pytest.fixture(scope="session")
def sdc_t04_p3_cli_mod(sdc_t04_p3_pkg: Any) -> Any:
    """Loaded cli submodule of starter/sdc_t04_p3_llm_eval."""
    return importlib.import_module(f"{PKG_UNIQUE_NAME}.cli")


@pytest.fixture(scope="session")
def sdc_t04_p3_data_dir() -> Path:
    """Path to starter/data JSONL fixtures."""
    return STARTER_DIR / "data"


@pytest.fixture(scope="session")
def sdc_t04_p3_artifact_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Isolated temp directory for SafeTensors adapter checkpoints."""
    return tmp_path_factory.mktemp("sdc_t04_p3_artifacts")


@pytest.fixture(scope="session")
def sdc_t04_p3_report(
    sdc_t04_p3_pkg: Any,
    sdc_t04_p3_cli_mod: Any,
    sdc_t04_p3_data_dir: Path,
    sdc_t04_p3_artifact_dir: Path,
) -> Any:
    """Cached end-to-end L3ReleaseGateReport executed once on CPU (< 3.5s)."""
    cfg = sdc_t04_p3_pkg.LoRATrainingConfig(seed=42, train_steps=56)
    return sdc_t04_p3_cli_mod.run_capstone_pipeline(
        data_dir=sdc_t04_p3_data_dir,
        artifact_dir=sdc_t04_p3_artifact_dir,
        config=cfg,
    )
