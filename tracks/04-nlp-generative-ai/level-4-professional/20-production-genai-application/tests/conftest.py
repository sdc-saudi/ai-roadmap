"""Collision-free module loader and fixtures for Track 04 / Station 20 (Production GenAI Application)."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
warnings.filterwarnings("ignore", category=FutureWarning, module="peft")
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
def sdc_t04_s20_mod() -> Any:
    """Loaded examples/production_genai_app.py under a unique module key."""
    return _load_unique_module(
        "sdc_t04_s20_production_genai",
        EXAMPLES_DIR / "production_genai_app.py",
    )


@pytest.fixture(scope="session")
def sdc_t04_s20_bundle(sdc_t04_s20_mod: Any) -> dict[str, Any]:
    """Cached end-to-end FastAPI + PEFT + FSM + OpenTelemetry benchmark bundle (< 3.5s on CPU)."""
    return asyncio.run(sdc_t04_s20_mod.run_production_service_benchmark(seed=42))
