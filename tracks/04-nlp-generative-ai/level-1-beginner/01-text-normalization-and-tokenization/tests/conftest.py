"""Collision-free module loader and fixtures for Track 04 / Station 01 (Normalization & Tokenization)."""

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
def sdc_t04_s01_mod() -> Any:
    """Loaded examples/arabic_bpe_tokenizer.py under a unique module key."""
    return _load_unique_module(
        "sdc_t04_s01_arabic_bpe_tokenizer",
        EXAMPLES_DIR / "arabic_bpe_tokenizer.py",
    )


@pytest.fixture(scope="session")
def sdc_t04_s01_report(sdc_t04_s01_mod: Any) -> Any:
    """Cached deterministic Station 01 report (< 1.5s offline)."""
    cfg = sdc_t04_s01_mod.TokenizationLabConfig(vocab_size=640, min_frequency=2, seed=42)
    return sdc_t04_s01_mod.run_tokenization_lab(config=cfg)
