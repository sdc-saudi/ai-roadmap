#!/usr/bin/env python3
"""End-to-end Level 2 Capstone runner & production FastAPI factory for uvicorn."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from fastapi import FastAPI
from ml_cd_pkg import (
    FEATURE_NAMES,
    audit_capstone_infra,
    build_credit_risk_datasets,
    create_canary_router_app,
    create_isolated_mlflow_client,
    evaluate_and_promote_challenger,
    inspect_mlflow_sqlite_backend,
    instant_rollback_to_previous,
    run_progressive_canary_rollout,
    train_export_and_register_challenger,
)


def create_production_app() -> FastAPI:
    """Factory used by Dockerfile uvicorn CMD to serve the active MLflow @champion ONNX artifact."""
    store_dir = Path(os.environ.get("ML_CD_STORE_DIR", "/app/artifacts"))
    model_name = os.environ.get("ML_CD_MODEL_NAME", "credit-risk-cd")
    client, _, artifacts_dir = create_isolated_mlflow_client(store_dir)
    try:
        champ_mv = client.get_model_version_by_alias(model_name, "champion")
    except Exception:
        train_df, golden_df = build_credit_risk_datasets(seed=42)
        train_export_and_register_challenger(
            client,
            artifacts_dir,
            model_name,
            train_df,
            golden_df,
            git_sha="container-init",
        )
        evaluate_and_promote_challenger(client, model_name, golden_df)
        champ_mv = client.get_model_version_by_alias(model_name, "champion")

    app, _, _ = create_canary_router_app(
        champion_onnx_path=Path(champ_mv.source),
        champion_version=str(champ_mv.version),
    )
    return app


def run_end_to_end_capstone(store_dir: Path, starter_dir: Path | None = None) -> dict[str, Any]:
    """Execute the full ML CI/CD capstone lifecycle in an isolated directory (0 stray mlruns/)."""
    model_name = "credit-risk-cd"
    client, tracking_uri, artifacts_dir = create_isolated_mlflow_client(store_dir)
    train_v1, golden_df = build_credit_risk_datasets(seed=42, label_noise=0.04)
    train_v2, _ = build_credit_risk_datasets(seed=43, label_noise=0.0)
    train_bad, _ = build_credit_risk_datasets(seed=99, label_noise=0.45)

    # 1. Register & promote v1 as initial @champion
    v1_prov = train_export_and_register_challenger(
        client, artifacts_dir, model_name, train_v1, golden_df, git_sha="commit-v1", c_reg=0.8
    )
    v1_gate = evaluate_and_promote_challenger(client, model_name, golden_df)
    backend_info = inspect_mlflow_sqlite_backend(tracking_uri)

    # 2. Register degraded v2_bad -> promotion gate MUST reject without touching @champion
    bad_prov = train_export_and_register_challenger(
        client, artifacts_dir, model_name, train_bad, golden_df, git_sha="commit-v2-bad", c_reg=0.5
    )
    bad_gate = evaluate_and_promote_challenger(client, model_name, golden_df)

    # 3. Register stronger v3 -> passes promotion gate -> @champion=v3 & @rollback=v1
    v3_prov = train_export_and_register_challenger(
        client, artifacts_dir, model_name, train_v2, golden_df, git_sha="commit-v3", c_reg=1.5
    )
    v3_gate = evaluate_and_promote_challenger(client, model_name, golden_df)

    sample_records = golden_df[list(FEATURE_NAMES)].head(30).to_dict(orient="records")

    # 4. Live FastAPI Canary + Shadow rollout (healthy path)
    app_ok, state_ok, _ = create_canary_router_app(
        Path(v1_prov.onnx_path),
        v1_prov.version,
        Path(v3_prov.onnx_path),
        v3_prov.version,
    )
    canary_pass = asyncio.run(
        run_progressive_canary_rollout(app_ok, state_ok, sample_records, weights=(10, 50, 100), max_p95_ms=50.0)
    )

    # 5. Live FastAPI Canary SLO breach -> automatic router rollback + instant MLflow @rollback
    app_err, state_err, _ = create_canary_router_app(
        Path(v1_prov.onnx_path),
        v1_prov.version,
        Path(v3_prov.onnx_path),
        v3_prov.version,
        canary_fail_every_n=2,
    )
    canary_breach = asyncio.run(
        run_progressive_canary_rollout(
            app_err, state_err, sample_records, weights=(10, 50, 100), max_error_rate=0.05, max_p95_ms=50.0
        )
    )
    mlflow_rollback = instant_rollback_to_previous(client, model_name, incident_id="INC-CANARY-500")

    base_dir = starter_dir if starter_dir is not None else Path(__file__).resolve().parent
    infra_audit = audit_capstone_infra(base_dir)

    return {
        "backend": backend_info,
        "v1_provenance": v1_prov.model_dump(),
        "v1_gate": v1_gate.model_dump(),
        "bad_provenance": bad_prov.model_dump(),
        "bad_gate": bad_gate.model_dump(),
        "v3_provenance": v3_prov.model_dump(),
        "v3_gate": v3_gate.model_dump(),
        "canary_pass": canary_pass.model_dump(),
        "canary_breach": canary_breach.model_dump(),
        "mlflow_rollback": mlflow_rollback,
        "infra_audit": infra_audit.model_dump(),
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sdc_t08_p2_e2e_") as tmp:
        report = run_end_to_end_capstone(Path(tmp))
    print(
        json.dumps(
            {
                "registry_tables_present": report["backend"]["registry_tables_present"],
                "v1_promoted": report["v1_gate"]["promoted"],
                "bad_blocked": not report["bad_gate"]["promoted"],
                "v3_promoted": report["v3_gate"]["promoted"],
                "rollback_alias_saved": report["v3_gate"]["rollback_version"],
                "canary_pass_active": report["canary_pass"]["active_version"],
                "canary_breach_rolled_back": report["canary_breach"]["rolled_back"],
                "mlflow_restored_to": report["mlflow_rollback"]["to_version"],
                "infra_audit_issues": report["infra_audit"]["issues"],
            },
            indent=2,
        )
    )
    assert report["v1_gate"]["promoted"] is True
    assert report["bad_gate"]["promoted"] is False
    assert report["v3_gate"]["promoted"] is True
    assert report["canary_pass"]["rolled_back"] is False
    assert report["canary_breach"]["rolled_back"] is True
    assert report["infra_audit"]["issues"] == []
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
