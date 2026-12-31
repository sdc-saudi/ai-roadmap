"""Collision-free package loader and isolated fixtures for Track 04 / Level 1 Capstone."""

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
PKG_DIR = STARTER_DIR / "nlp_triage_pkg"
PKG_UNIQUE_NAME = "sdc_t04_p1_nlp_triage_pkg"


def _load_unique_package() -> Any:
    """Load starter/nlp_triage_pkg under unique sys.modules prefix with zero sys.path mutation."""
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
def sdc_t04_p1_pkg() -> Any:
    """Loaded starter/nlp_triage_pkg under collision-free namespace."""
    return _load_unique_package()


@pytest.fixture(scope="session")
def sdc_t04_p1_starter_dir() -> Path:
    """Path to the Track 04 Level 1 capstone starter/ directory."""
    return STARTER_DIR


@pytest.fixture(scope="session")
def sdc_t04_p1_ckpt_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Isolated temporary directory for SafeTensors checkpoints during session tests."""
    return tmp_path_factory.mktemp("sdc_t04_p1_ckpts")


@pytest.fixture(scope="session")
def sdc_t04_p1_report(sdc_t04_p1_pkg: Any, sdc_t04_p1_ckpt_dir: Path) -> Any:
    """Cached deterministic NLPTriageReport executed once on CPU (< 3.5s)."""
    cfg = sdc_t04_p1_pkg.TriageBenchmarkConfig(
        seed=42,
        leakage_threshold=85.0,
        bpe_vocab_size=384,
        bert_max_len=28,
        bert_epochs=22,
        bert_batch_size=16,
        bert_lr=8e-4,
    )
    return sdc_t04_p1_pkg.run_triage_evaluation(config=cfg, checkpoint_dir=sdc_t04_p1_ckpt_dir)
