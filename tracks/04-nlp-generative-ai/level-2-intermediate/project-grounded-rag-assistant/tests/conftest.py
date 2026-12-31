"""Collision-free package loader and isolated fixtures for Track 04 / Level 2 Capstone."""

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
PKG_DIR = STARTER_DIR / "nlp_seq_gen_pkg"
PKG_UNIQUE_NAME = "sdc_t04_p2_nlp_seq_gen_pkg"


def _load_unique_package() -> Any:
    """Load starter/nlp_seq_gen_pkg under unique sys.modules prefix with zero sys.path mutation."""
    if PKG_UNIQUE_NAME in sys.modules:
        return sys.modules[PKG_UNIQUE_NAME]

    init_file = PKG_DIR / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        PKG_UNIQUE_NAME,
        init_file,
        submodule_search_locations=[str(PKG_DIR)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load L2 capstone package from {init_file}")

    pkg = importlib.util.module_from_spec(spec)
    pkg.__path__ = [str(PKG_DIR)]
    sys.modules[PKG_UNIQUE_NAME] = pkg
    spec.loader.exec_module(pkg)
    return pkg


@pytest.fixture(scope="session")
def sdc_t04_p2_pkg() -> Any:
    """Loaded starter/nlp_seq_gen_pkg under collision-free namespace."""
    return _load_unique_package()


@pytest.fixture(scope="session")
def sdc_t04_p2_starter_dir() -> Path:
    """Path to the Track 04 Level 2 capstone starter/ directory."""
    return STARTER_DIR


@pytest.fixture(scope="session")
def sdc_t04_p2_ckpt_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Isolated temporary directory for SafeTensors checkpoints during session tests."""
    return tmp_path_factory.mktemp("sdc_t04_p2_ckpts")


@pytest.fixture(scope="session")
def sdc_t04_p2_report(sdc_t04_p2_pkg: Any, sdc_t04_p2_ckpt_dir: Path) -> Any:
    """Cached deterministic L2NLPBenchmarkReport executed once on CPU (< 5s)."""
    cfg = sdc_t04_p2_pkg.L2CapstoneConfig(
        seed=42,
        ner_vocab_size=176,
        ner_train_steps=45,
        ner_lr=1.5e-2,
        gen_num_runs=6,
    )
    return sdc_t04_p2_pkg.run_l2_capstone_pipeline(config=cfg, checkpoint_dir=sdc_t04_p2_ckpt_dir)
