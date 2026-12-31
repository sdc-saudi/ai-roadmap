"""Collision-free module loader and fixtures for Track 04 / Station 06 (Transformer NLP Pipelines)."""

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
def sdc_t04_s06_mod() -> Any:
    """Loaded examples/transformer_pipeline_sim.py under a unique module key."""
    return _load_unique_module(
        "sdc_t04_s06_transformer_pipelines",
        EXAMPLES_DIR / "transformer_pipeline_sim.py",
    )


@pytest.fixture(scope="session")
def sdc_t04_s06_lab_bundle(sdc_t04_s06_mod: Any) -> tuple[Any, dict[str, Any]]:
    """Cached deterministic Station 06 report and diagnostic arrays on CPU (< 2.5s)."""
    cfg = sdc_t04_s06_mod.TransformerPipelineLabConfig(
        seed=42,
        vocab_size=256,
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=128,
        batch_size=4,
        max_answer_len=8,
    )
    return sdc_t04_s06_mod.run_transformer_pipeline_lab(config=cfg)
