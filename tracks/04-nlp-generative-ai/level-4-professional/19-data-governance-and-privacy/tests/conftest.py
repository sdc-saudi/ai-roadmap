"""Collision-free module loader and fixtures for Track 04 / Station 19 (Data Governance & Privacy)."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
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
def sdc_t04_s19_mod() -> Any:
    """Loaded examples/privacy_governance_auditor.py under a unique module key."""
    return _load_unique_module(
        "sdc_t04_s19_privacy_governance",
        EXAMPLES_DIR / "privacy_governance_auditor.py",
    )


@pytest.fixture(scope="session")
def sdc_t04_s19_suite(sdc_t04_s19_mod: Any) -> dict[str, Any]:
    """Cached deterministic Station 19 governance + Qwen2 canary exposure suite (< 2.5s on CPU)."""
    return sdc_t04_s19_mod.run_governance_audit_suite(seed=42)
