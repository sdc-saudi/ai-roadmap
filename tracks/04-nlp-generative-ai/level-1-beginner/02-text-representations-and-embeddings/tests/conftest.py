"""Collision-free module loader and fixtures for Track 04 / Station 02 (Text Representations & Embeddings)."""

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
def sdc_t04_s02_mod() -> Any:
    """Loaded examples/tfidf_and_embeddings_search.py under a unique module key."""
    return _load_unique_module(
        "sdc_t04_s02_tfidf_and_embeddings",
        EXAMPLES_DIR / "tfidf_and_embeddings_search.py",
    )


@pytest.fixture(scope="session")
def sdc_t04_s02_report(sdc_t04_s02_mod: Any) -> Any:
    """Cached deterministic Station 02 report on CPU (compact offline BertConfig, < 2s)."""
    cfg = sdc_t04_s02_mod.RepresentationsLabConfig(
        seed=42,
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=320,
        pad_tokens_to_append=12,
    )
    return sdc_t04_s02_mod.run_representations_lab(config=cfg)
