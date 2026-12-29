"""Collision-free module loader and isolated ONNX/CI fixtures for Track 08 / Station 08."""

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
def sdc_t08_s08_mod() -> Any:
    """Loaded examples/ml_ci_runner.py under collision-free key 'sdc_t08_s08_ci_runner'."""
    return _load_unique_module(
        "sdc_t08_s08_ci_runner",
        EXAMPLES_DIR / "ml_ci_runner.py",
    )


@pytest.fixture(scope="session")
def sdc_t08_s08_workflow_text() -> str:
    """Contents of examples/ml_ci_workflow.reference.yml."""
    return (EXAMPLES_DIR / "ml_ci_workflow.reference.yml").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def sdc_t08_s08_artifacts(
    sdc_t08_s08_mod: Any, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    """Train and export Champion, good Challenger, and degraded Challenger ONNX artifacts in tmp_path."""
    work_dir = tmp_path_factory.mktemp("sdc_t08_s08_onnx")
    x_train, y_train, x_golden, y_golden = sdc_t08_s08_mod.generate_golden_dataset()
    champ = sdc_t08_s08_mod.train_and_export_onnx(x_train, y_train, work_dir / "champion.onnx", c_reg=0.8)
    good = sdc_t08_s08_mod.train_and_export_onnx(x_train, y_train, work_dir / "good.onnx", c_reg=1.5)
    bad = sdc_t08_s08_mod.train_and_export_onnx(
        x_train, y_train, work_dir / "bad.onnx", c_reg=1.0, corrupt_labels=True
    )
    return {
        "work_dir": work_dir,
        "x_golden": x_golden,
        "y_golden": y_golden,
        "champion": champ,
        "good": good,
        "bad": bad,
    }
