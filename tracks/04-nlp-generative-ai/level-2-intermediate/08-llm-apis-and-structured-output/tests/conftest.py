"""Collision-free module loader and fixtures for Track 04 / Station 08 (FSM Constrained Decoding)."""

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
def sdc_t04_s08_mod() -> Any:
    """Loaded examples/structured_llm_adapter.py under a unique module key."""
    return _load_unique_module(
        "sdc_t04_s08_constrained_decoding",
        EXAMPLES_DIR / "structured_llm_adapter.py",
    )


@pytest.fixture(scope="session")
def sdc_t04_s08_lab_bundle(sdc_t04_s08_mod: Any) -> tuple[Any, dict[str, Any]]:
    """Cached deterministic Station 08 report and diagnostic arrays on CPU (< 2.5s)."""
    cfg = sdc_t04_s08_mod.ConstrainedDecodingLabConfig(
        seed=42,
        hidden_size=48,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_eval_runs=10,
        min_p=0.08,
        temperature=0.9,
    )
    return sdc_t04_s08_mod.run_constrained_decoding_lab(config=cfg)
