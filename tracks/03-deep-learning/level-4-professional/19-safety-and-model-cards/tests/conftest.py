"""Collision-free module loader and fixtures for Track 03 / Station 19 (Safety & Model Cards)."""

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
ARTIFACTS_DIR = EXAMPLES_DIR / "artifacts"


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
def sdc_t03_s19_station_dir() -> Path:
    """Path to Track 03 / Station 19 root directory."""
    return STATION_DIR


@pytest.fixture(scope="session")
def sdc_t03_s19_artifacts_dir() -> Path:
    """Path to Station 19 sample YAML/JSON ModelCard artifacts."""
    return ARTIFACTS_DIR


@pytest.fixture(scope="session")
def sdc_t03_s19_mod() -> Any:
    """Loaded examples/model_card_auditor.py under a collision-free sys.modules key."""
    return _load_unique_module(
        "sdc_t03_s19_model_card_auditor",
        EXAMPLES_DIR / "model_card_auditor.py",
    )


@pytest.fixture(scope="session")
def sdc_t03_s19_eval_report(sdc_t03_s19_mod: Any) -> Any:
    """Cached deterministic PyTorch FGSM/PGD/Gaussian/OOD/ECE + SafeTensors evaluation report."""
    cfg = sdc_t03_s19_mod.SafetyEvalConfig(seed=42)
    return sdc_t03_s19_mod.run_pytorch_safety_evaluation(config=cfg, device=torch.device("cpu"))
