"""Collision-free module loader and fixtures for Track 04 / Station 01b (Arabic Dialectal Fertility Lab)."""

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
def sdc_t04_s01b_mod() -> Any:
    """Loaded examples/arabic_dialect_fertility_lab.py under a unique module key."""
    return _load_unique_module(
        "sdc_t04_s01b_arabic_dialect_fertility_lab",
        EXAMPLES_DIR / "arabic_dialect_fertility_lab.py",
    )


@pytest.fixture(scope="session")
def sdc_t04_s01b_report(sdc_t04_s01b_mod: Any) -> Any:
    """Cached deterministic Station 01b fertility report (< 1.5s offline)."""
    cfg = sdc_t04_s01b_mod.ArabicFertilityLabConfig(
        adapted_vocab_size=960,
        context_window_tokens=8192,
        usd_per_million_tokens=3.0,
    )
    return sdc_t04_s01b_mod.run_arabic_fertility_lab(config=cfg)
