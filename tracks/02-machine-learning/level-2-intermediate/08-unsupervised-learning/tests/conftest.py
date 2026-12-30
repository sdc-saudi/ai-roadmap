"""Collision-free module loader for Track 02 / Station 08 (Unsupervised Learning)."""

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
def sdc_t02_s08_mod() -> Any:
    """Loaded examples/kmeans_pca_clustering.py under collision-free key."""
    return _load_unique_module("sdc_t02_s08_unsupervised", EXAMPLES_DIR / "kmeans_pca_clustering.py")


@pytest.fixture(scope="session")
def sdc_t02_s08_script_path() -> Path:
    """Absolute path to examples/kmeans_pca_clustering.py for CLI verification."""
    return EXAMPLES_DIR / "kmeans_pca_clustering.py"


@pytest.fixture(scope="session")
def sdc_t02_s08_suite(sdc_t02_s08_mod: Any) -> dict[str, Any]:
    """Cached deterministic unsupervised suite results for Station 08 tests."""
    cfg = sdc_t02_s08_mod.UnsupervisedConfig(
        n_customers_per_cluster=140, k_min=2, k_max=6, hdbscan_min_cluster_size=15, seed=42
    )
    return sdc_t02_s08_mod.run_unsupervised_suite(config=cfg)
