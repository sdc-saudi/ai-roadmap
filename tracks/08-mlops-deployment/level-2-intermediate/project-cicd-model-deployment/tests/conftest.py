"""Collision-free package loader and isolated MLflow fixtures for Track 08 / Level 2 Capstone."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

CAPSTONE_DIR = Path(__file__).resolve().parent.parent
STARTER_DIR = CAPSTONE_DIR / "starter"


def _load_capstone_pkg() -> Any:
    """Load starter/ml_cd_pkg under collision-free namespace without leaking into global sys.path."""
    pkg_key = "sdc_t08_p2_ml_cd_pkg"
    if pkg_key in sys.modules:
        return sys.modules[pkg_key]

    pkg_dir = STARTER_DIR / "ml_cd_pkg"
    spec = importlib.util.spec_from_file_location(
        pkg_key,
        pkg_dir / "__init__.py",
        submodule_search_locations=[str(pkg_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load capstone package from {pkg_dir}")
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[pkg_key] = pkg
    spec.loader.exec_module(pkg)
    return pkg


@pytest.fixture(scope="session")
def sdc_t08_p2_pkg() -> Any:
    """Loaded starter/ml_cd_pkg under collision-free key 'sdc_t08_p2_ml_cd_pkg'."""
    return _load_capstone_pkg()


@pytest.fixture(scope="session")
def sdc_t08_p2_starter_dir() -> Path:
    """Absolute path to Level 2 Capstone starter/ directory."""
    return STARTER_DIR


@pytest.fixture(scope="module")
def sdc_t08_p2_registry_bundle(
    sdc_t08_p2_pkg: Any, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    """Train & register v1 (@champion) and v2 (@challenger) in a module-isolated SQLite MLflow store."""
    store_dir = tmp_path_factory.mktemp("sdc_t08_p2_mlflow")
    model_name = "credit-risk-cd"
    client, tracking_uri, artifacts_dir = sdc_t08_p2_pkg.create_isolated_mlflow_client(store_dir)
    train_v1, golden_df = sdc_t08_p2_pkg.build_credit_risk_datasets(seed=42, label_noise=0.05)
    train_v2, _ = sdc_t08_p2_pkg.build_credit_risk_datasets(seed=43, label_noise=0.0)

    v1_prov = sdc_t08_p2_pkg.train_export_and_register_challenger(
        client, artifacts_dir, model_name, train_v1, golden_df, git_sha="sha-v1", c_reg=0.8
    )
    v1_gate = sdc_t08_p2_pkg.evaluate_and_promote_challenger(client, model_name, golden_df)

    v2_prov = sdc_t08_p2_pkg.train_export_and_register_challenger(
        client, artifacts_dir, model_name, train_v2, golden_df, git_sha="sha-v2", c_reg=1.5
    )

    return {
        "store_dir": store_dir,
        "tracking_uri": tracking_uri,
        "artifacts_dir": artifacts_dir,
        "client": client,
        "model_name": model_name,
        "golden_df": golden_df,
        "v1_prov": v1_prov,
        "v1_gate": v1_gate,
        "v2_prov": v2_prov,
    }
