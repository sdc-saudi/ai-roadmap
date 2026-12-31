"""Collision-free module loader and fixtures for Track 04 / Station 10 (Generation Evaluation)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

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
def sdc_t04_s10_mod() -> Any:
    """Loaded examples/generation_eval_harness.py under a unique module key."""
    return _load_unique_module(
        "sdc_t04_s10_generation_eval",
        EXAMPLES_DIR / "generation_eval_harness.py",
    )


@pytest.fixture(scope="session")
def sdc_t04_s10_lab_bundle(sdc_t04_s10_mod: Any) -> tuple[Any, dict[str, Any]]:
    """Cached deterministic Station 10 report and diagnostic artifacts (< 1.5s on CPU)."""
    cfg = sdc_t04_s10_mod.GenerationEvalLabConfig(
        seed=42,
        battles_per_pair=40,
        bootstrap_resamples=160,
    )
    return sdc_t04_s10_mod.run_generation_eval_lab(config=cfg)
