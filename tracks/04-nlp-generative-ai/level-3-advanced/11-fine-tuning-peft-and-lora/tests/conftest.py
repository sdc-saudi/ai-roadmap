"""Collision-free module loader and fixtures for Track 04 / Station 11 (PEFT & LoRA)."""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest

warnings.filterwarnings("ignore", category=FutureWarning, module="peft")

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
def sdc_t04_s11_mod() -> Any:
    """Loaded examples/lora_peft_simulator.py under a unique module key."""
    return _load_unique_module(
        "sdc_t04_s11_peft_lora",
        EXAMPLES_DIR / "lora_peft_simulator.py",
    )


@pytest.fixture(scope="session")
def sdc_t04_s11_lab_bundle(sdc_t04_s11_mod: Any) -> tuple[Any, dict[str, Any]]:
    """Cached deterministic Station 11 report and artifacts (< 2.5s on CPU)."""
    cfg = sdc_t04_s11_mod.PeftLoraLabConfig(seed=42, train_steps=12)
    return sdc_t04_s11_mod.run_peft_lora_lab(config=cfg)
