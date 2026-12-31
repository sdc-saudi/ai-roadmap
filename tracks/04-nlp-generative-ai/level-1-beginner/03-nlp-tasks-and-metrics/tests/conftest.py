"""Collision-free module loader and fixtures for Track 04 / Station 03 (NLP Tasks & Metrics)."""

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
def sdc_t04_s03_mod() -> Any:
    """Loaded examples/nlp_evaluation_metrics.py under a unique module key."""
    return _load_unique_module(
        "sdc_t04_s03_nlp_evaluation_metrics",
        EXAMPLES_DIR / "nlp_evaluation_metrics.py",
    )


@pytest.fixture(scope="session")
def sdc_t04_s03_report(sdc_t04_s03_mod: Any) -> Any:
    """Cached deterministic Station 03 evaluation audit report (< 1s on CPU)."""
    cfg = sdc_t04_s03_mod.MetricsLabConfig(seed=42, near_dup_threshold=85.0, test_fraction=0.25)
    return sdc_t04_s03_mod.run_metrics_lab(config=cfg)
