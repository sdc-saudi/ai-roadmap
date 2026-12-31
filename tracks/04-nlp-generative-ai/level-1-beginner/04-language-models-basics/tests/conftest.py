"""Collision-free module loader and fixtures for Track 04 / Station 04 (Language Models Basics)."""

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
def sdc_t04_s04_mod() -> Any:
    """Loaded examples/ngram_lm_sampling.py under a unique module key."""
    return _load_unique_module(
        "sdc_t04_s04_causal_lm_decoding",
        EXAMPLES_DIR / "ngram_lm_sampling.py",
    )


@pytest.fixture(scope="session")
def sdc_t04_s04_report(sdc_t04_s04_mod: Any) -> Any:
    """Cached deterministic Station 04 report on CPU (compact offline Qwen2Config, < 2.5s)."""
    cfg = sdc_t04_s04_mod.CausalLMLabConfig(
        seed=42,
        hidden_size=48,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_small=160,
        vocab_large=420,
        train_steps=18,
        learning_rate=1.4e-2,
    )
    return sdc_t04_s04_mod.run_causal_lm_lab(config=cfg)
