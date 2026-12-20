"""Collision-free module loader and shared offline fixtures for Track 01 / Station 03b."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

STATION_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = STATION_DIR / "examples"
FIXTURES_DIR = EXAMPLES_DIR / "fixtures"


def _load_unique_module(module_name: str, file_path: Path) -> Any:
    """Load a station module under a globally unique sys.modules key (zero sys.path collisions)."""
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
def eval_mod() -> Any:
    """Loaded examples/rag_eval_harness.py under collision-free key 'sdc_t01_s03b_rag_eval_harness'."""
    return _load_unique_module(
        "sdc_t01_s03b_rag_eval_harness",
        EXAMPLES_DIR / "rag_eval_harness.py",
    )


@pytest.fixture(scope="session")
def golden_dataset_path() -> Path:
    """Path to the 12-record bilingual JSONL golden evaluation dataset."""
    return FIXTURES_DIR / "bilingual_golden_dataset.jsonl"


@pytest.fixture(scope="session")
def judge_cassette_path() -> Path:
    """Path to the recorded OpenAI Responses API LLM-as-a-Judge VCR cassette."""
    return FIXTURES_DIR / "recorded_judge_cassette.json"
