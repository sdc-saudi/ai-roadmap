"""Collision-free module loader and fixtures for Track 08 / Station 18."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

STATION_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = STATION_DIR / "examples"


def _load_unique_module(module_name: str, file_path: Path) -> Any:
    """Load a station module under a globally unique sys.modules key without sys.path mutation."""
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
def sdc_t08_s18_mod() -> Any:
    """Loaded examples/finops_inference_optimizer.py under collision-free key 'sdc_t08_s18_finops'."""
    return _load_unique_module(
        "sdc_t08_s18_finops",
        EXAMPLES_DIR / "finops_inference_optimizer.py",
    )


@pytest.fixture(scope="module")
def sdc_t08_s18_lab_result(sdc_t08_s18_mod: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Run the Station 18 ONNX quantization & Roofline FinOps lab once per module inside isolated tmp_path."""
    work_dir = tmp_path_factory.mktemp("sdc_t08_s18_onnx")
    return sdc_t08_s18_mod.run_cost_perf_lab(work_dir=work_dir)
