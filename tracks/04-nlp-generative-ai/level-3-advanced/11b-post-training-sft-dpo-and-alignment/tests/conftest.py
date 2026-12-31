"""Collision-free module loader and fixtures for Track 04 / Station 11b (Post-Training & DPO)."""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest

warnings.filterwarnings("ignore", category=FutureWarning, module="peft")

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
def sdc_t04_s11b_mod() -> Any:
    """Loaded examples/post_training_dpo_lab.py under a unique module key."""
    return _load_unique_module(
        "sdc_t04_s11b_post_training_dpo",
        EXAMPLES_DIR / "post_training_dpo_lab.py",
    )


@pytest.fixture(scope="session")
def sdc_t04_s11b_lab_bundle(sdc_t04_s11b_mod: Any) -> tuple[Any, dict[str, Any]]:
    """Cached deterministic Station 11b report and artifacts (< 2.5s on CPU)."""
    cfg = sdc_t04_s11b_mod.PostTrainingLabConfig(seed=42, steps=8)
    return sdc_t04_s11b_mod.run_post_training_lab(config=cfg)
