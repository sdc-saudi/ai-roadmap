"""Proof-of-Build tests for Track 08 / Level 2 Capstone: CI/CD Model Deployment."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pandera.errors
import pytest


def test_sdc_t08_p2_sqlite_backend_and_alembic_revision(
    sdc_t08_p2_pkg: Any, sdc_t08_p2_registry_bundle: dict[str, Any]
) -> None:
    """Isolated SQLite MLflow backend contains registry tables and a valid Alembic revision."""
    info = sdc_t08_p2_pkg.inspect_mlflow_sqlite_backend(sdc_t08_p2_registry_bundle["tracking_uri"])
    assert info["registry_tables_present"] is True
    assert info["alembic_revision"] is not None
    assert info["table_count"] >= 5


def test_sdc_t08_p2_pandera_rejects_corrupted_inference_frame(sdc_t08_p2_pkg: Any) -> None:
    """Pandera strict inference schema rejects out-of-range values and extra columns."""
    bad_df = pd.DataFrame(
        [
            {
                "debt_ratio": -0.5,
                "late_payments": 1.0,
                "income_norm": 2.0,
                "credit_utilization": 0.4,
                "unexpected_col": 99,
            }
        ]
    )
    with pytest.raises(pandera.errors.SchemaErrors):
        sdc_t08_p2_pkg.validate_inference_frame(bad_df)


def test_sdc_t08_p2_train_register_provenance_and_onnx_parity(
    sdc_t08_p2_registry_bundle: dict[str, Any],
) -> None:
    """Registered versions carry SHA-256 provenance, infer_signature inputs, and <= 1e-5 ONNX parity."""
    v1 = sdc_t08_p2_registry_bundle["v1_prov"]
    v2 = sdc_t08_p2_registry_bundle["v2_prov"]
    assert v1.parity_max_diff <= 1e-5
    assert v2.parity_max_diff <= 1e-5
    assert len(v1.onnx_sha256) == 64
    assert len(v1.dataset_sha256) == 64
    assert v1.signature_inputs == ["debt_ratio", "late_payments", "income_norm", "credit_utilization"]
    assert Path(v1.onnx_path).is_file()
    assert Path(v2.onnx_path).is_file()


def test_sdc_t08_p2_promotion_gate_promotes_and_saves_rollback(
    sdc_t08_p2_pkg: Any, tmp_path: Path
) -> None:
    """Passing @challenger flips @champion and preserves previous @champion under @rollback."""
    client, _, artifacts_dir = sdc_t08_p2_pkg.create_isolated_mlflow_client(tmp_path / "promo_ok")
    model_name = "credit-risk-promo"
    t1, golden = sdc_t08_p2_pkg.build_credit_risk_datasets(seed=10, label_noise=0.04)
    t2, _ = sdc_t08_p2_pkg.build_credit_risk_datasets(seed=11, label_noise=0.0)

    v1 = sdc_t08_p2_pkg.train_export_and_register_challenger(
        client, artifacts_dir, model_name, t1, golden, git_sha="g1"
    )
    d1 = sdc_t08_p2_pkg.evaluate_and_promote_challenger(client, model_name, golden)
    assert d1.promoted is True
    assert d1.active_champion_version == v1.version

    v2 = sdc_t08_p2_pkg.train_export_and_register_challenger(
        client, artifacts_dir, model_name, t2, golden, git_sha="g2"
    )
    d2 = sdc_t08_p2_pkg.evaluate_and_promote_challenger(client, model_name, golden)
    assert d2.promoted is True
    assert d2.active_champion_version == v2.version
    assert d2.rollback_version == v1.version
    assert str(client.get_model_version_by_alias(model_name, "champion").version) == v2.version
    assert str(client.get_model_version_by_alias(model_name, "rollback").version) == v1.version


def test_sdc_t08_p2_promotion_gate_rejects_degraded_challenger(
    sdc_t08_p2_pkg: Any, tmp_path: Path
) -> None:
    """Degraded @challenger is rejected while leaving @champion completely untouched."""
    client, _, artifacts_dir = sdc_t08_p2_pkg.create_isolated_mlflow_client(tmp_path / "promo_rej")
    model_name = "credit-risk-rej"
    t1, golden = sdc_t08_p2_pkg.build_credit_risk_datasets(seed=20, label_noise=0.0)
    t_bad, _ = sdc_t08_p2_pkg.build_credit_risk_datasets(seed=21, label_noise=0.45)

    v1 = sdc_t08_p2_pkg.train_export_and_register_challenger(
        client, artifacts_dir, model_name, t1, golden, git_sha="g-good"
    )
    d1 = sdc_t08_p2_pkg.evaluate_and_promote_challenger(client, model_name, golden)
    assert d1.promoted is True

    v_bad = sdc_t08_p2_pkg.train_export_and_register_challenger(
        client, artifacts_dir, model_name, t_bad, golden, git_sha="g-bad"
    )
    d_bad = sdc_t08_p2_pkg.evaluate_and_promote_challenger(client, model_name, golden)
    assert d_bad.promoted is False
    assert d_bad.active_champion_version == v1.version
    assert str(client.get_model_version_by_alias(model_name, "champion").version) == v1.version
    mv_bad = client.get_model_version(model_name, v_bad.version)
    assert mv_bad.tags.get("gate_status") == "rejected"


def test_sdc_t08_p2_promotion_gate_rejects_signature_mismatch(
    sdc_t08_p2_pkg: Any, tmp_path: Path
) -> None:
    """Tampered signature_inputs tag is blocked immediately before scoring."""
    client, _, artifacts_dir = sdc_t08_p2_pkg.create_isolated_mlflow_client(tmp_path / "promo_sig")
    model_name = "credit-risk-sig"
    t1, golden = sdc_t08_p2_pkg.build_credit_risk_datasets(seed=30)
    v1 = sdc_t08_p2_pkg.train_export_and_register_challenger(
        client, artifacts_dir, model_name, t1, golden, git_sha="g-sig"
    )
    client.set_model_version_tag(model_name, v1.version, "signature_inputs", '["wrong_col"]')
    decision = sdc_t08_p2_pkg.evaluate_and_promote_challenger(client, model_name, golden)
    assert decision.promoted is False
    assert decision.schema_valid is False
    assert decision.reason == "signature_schema_mismatch"


def test_sdc_t08_p2_instant_rollback_restores_previous_champion(
    sdc_t08_p2_pkg: Any, tmp_path: Path
) -> None:
    """instant_rollback_to_previous repoints @champion back to @rollback in SQLite MLflow."""
    client, _, artifacts_dir = sdc_t08_p2_pkg.create_isolated_mlflow_client(tmp_path / "rb_test")
    model_name = "credit-risk-rb"
    t1, golden = sdc_t08_p2_pkg.build_credit_risk_datasets(seed=40, label_noise=0.02)
    t2, _ = sdc_t08_p2_pkg.build_credit_risk_datasets(seed=41, label_noise=0.0)

    v1 = sdc_t08_p2_pkg.train_export_and_register_challenger(client, artifacts_dir, model_name, t1, golden, git_sha="r1")
    sdc_t08_p2_pkg.evaluate_and_promote_challenger(client, model_name, golden)
    v2 = sdc_t08_p2_pkg.train_export_and_register_challenger(client, artifacts_dir, model_name, t2, golden, git_sha="r2")
    sdc_t08_p2_pkg.evaluate_and_promote_challenger(client, model_name, golden)

    rb = sdc_t08_p2_pkg.instant_rollback_to_previous(client, model_name, incident_id="INC-42")
    assert rb["from_version"] == v2.version
    assert rb["to_version"] == v1.version
    assert str(client.get_model_version_by_alias(model_name, "champion").version) == v1.version


def test_sdc_t08_p2_router_health_ready_predict_and_metrics(
    sdc_t08_p2_pkg: Any, sdc_t08_p2_registry_bundle: dict[str, Any]
) -> None:
    """FastAPI ONNX router serves /healthz, /readyz, /v1/predict, and isolated Prometheus /metrics."""
    v1 = sdc_t08_p2_registry_bundle["v1_prov"]
    v2 = sdc_t08_p2_registry_bundle["v2_prov"]
    app, state, _ = sdc_t08_p2_pkg.create_canary_router_app(
        Path(v1.onnx_path), v1.version, Path(v2.onnx_path), v2.version, shadow_enabled=True
    )

    async def _run() -> tuple[int, int, dict[str, Any], str]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://router.test"
        ) as client:
            h = await client.get("/healthz")
            r = await client.get("/readyz")
            p = await client.post(
                "/v1/predict",
                json={
                    "request_id": "req-1",
                    "record": {
                        "debt_ratio": 0.45,
                        "late_payments": 1.0,
                        "income_norm": 2.4,
                        "credit_utilization": 0.35,
                    },
                },
            )
            m = await client.get("/metrics")
            return h.status_code, r.status_code, p.json(), m.text

    h_code, r_code, body, metrics_text = asyncio.run(_run())
    assert (h_code, r_code) == (200, 200)
    assert body["served_by_alias"] == "champion"
    assert body["shadow_dispatched"] is True
    assert 0.0 <= body["risk_probability"] <= 1.0
    assert len(state.shadow_divergences) == 1
    assert "ml_cd_router_requests_total" in metrics_text


def test_sdc_t08_p2_router_returns_503_when_unready_and_422_on_bad_input(
    sdc_t08_p2_pkg: Any, sdc_t08_p2_registry_bundle: dict[str, Any]
) -> None:
    """Router returns 422 on invalid Pydantic payload and 503 when marked unready."""
    v1 = sdc_t08_p2_registry_bundle["v1_prov"]
    app, state, _ = sdc_t08_p2_pkg.create_canary_router_app(Path(v1.onnx_path), v1.version)

    async def _run() -> tuple[int, int, int]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://router.test"
        ) as client:
            bad = await client.post(
                "/v1/predict",
                json={"request_id": "bad", "record": {"debt_ratio": -5.0, "late_payments": 0, "income_norm": 1, "credit_utilization": 0.2}},
            )
            state.ready = False
            unready_probe = await client.get("/readyz")
            unready_pred = await client.post(
                "/v1/predict",
                json={"request_id": "ok", "record": {"debt_ratio": 0.5, "late_payments": 0, "income_norm": 2, "credit_utilization": 0.2}},
            )
            return bad.status_code, unready_probe.status_code, unready_pred.status_code

    assert asyncio.run(_run()) == (422, 503, 503)


def test_sdc_t08_p2_progressive_canary_and_shadow_pass(
    sdc_t08_p2_pkg: Any, sdc_t08_p2_registry_bundle: dict[str, Any]
) -> None:
    """Healthy @challenger completes Shadow -> 10% -> 50% -> 100% Canary with 0 dropped requests."""
    v1 = sdc_t08_p2_registry_bundle["v1_prov"]
    v2 = sdc_t08_p2_registry_bundle["v2_prov"]
    golden_df = sdc_t08_p2_registry_bundle["golden_df"]
    samples = golden_df[list(sdc_t08_p2_pkg.FEATURE_NAMES)].head(20).to_dict(orient="records")

    app, state, _ = sdc_t08_p2_pkg.create_canary_router_app(
        Path(v1.onnx_path), v1.version, Path(v2.onnx_path), v2.version
    )
    report = asyncio.run(
        sdc_t08_p2_pkg.run_progressive_canary_rollout(app, state, samples, weights=(10, 50, 100), max_p95_ms=500.0)
    )
    assert report.rolled_back is False
    assert report.active_version == v2.version
    assert report.dropped_requests == 0
    assert [s.stage_name for s in report.stages] == ["shadow", "canary_10pct", "canary_50pct", "canary_100pct"]


def test_sdc_t08_p2_progressive_canary_auto_rollback_on_slo_breach(
    sdc_t08_p2_pkg: Any, sdc_t08_p2_registry_bundle: dict[str, Any]
) -> None:
    """Failing @challenger breaches error SLO at 10% and auto-rolls back router traffic to 0% canary."""
    v1 = sdc_t08_p2_registry_bundle["v1_prov"]
    v2 = sdc_t08_p2_registry_bundle["v2_prov"]
    golden_df = sdc_t08_p2_registry_bundle["golden_df"]
    samples = golden_df[list(sdc_t08_p2_pkg.FEATURE_NAMES)].head(20).to_dict(orient="records")

    app, state, _ = sdc_t08_p2_pkg.create_canary_router_app(
        Path(v1.onnx_path), v1.version, Path(v2.onnx_path), v2.version, canary_fail_every_n=2
    )
    report = asyncio.run(
        sdc_t08_p2_pkg.run_progressive_canary_rollout(
            app, state, samples, weights=(10, 50, 100), max_error_rate=0.05, max_p95_ms=500.0
        )
    )
    assert report.rolled_back is True
    assert report.active_alias == "champion"
    assert report.active_version == v1.version
    assert state.canary_weight_pct == 0
    assert report.rollback_reason is not None and "canary_error_rate_breach" in report.rollback_reason


def test_sdc_t08_p2_infra_audit_dockerfile_dockerignore_workflow_k8s(
    sdc_t08_p2_pkg: Any, sdc_t08_p2_starter_dir: Path
) -> None:
    """All starter infra artifacts (Dockerfile, .dockerignore, ml-cd.reference.yml, k8s-canary.yaml) pass structural checks."""
    summary = sdc_t08_p2_pkg.audit_capstone_infra(sdc_t08_p2_starter_dir)
    assert summary.passed is True, f"Infra audit issues: {summary.issues}"
    assert summary.dockerfile_ok is True
    assert summary.dockerignore_ok is True
    assert summary.github_workflow_ok is True
    assert summary.k8s_manifest_ok is True


def test_sdc_t08_p2_pyproject_has_pep735_dependency_groups(sdc_t08_p2_starter_dir: Path) -> None:
    """starter/pyproject.toml uses PEP 735 [dependency-groups] and declares ml_cd_pkg."""
    text = (sdc_t08_p2_starter_dir / "pyproject.toml").read_text(encoding="utf-8")
    assert "[dependency-groups]" in text
    assert "ml_cd_pkg*" in text
    assert "mlflow-skinny" in text


def test_sdc_t08_p2_no_deprecated_mlflow_stages_api(sdc_t08_p2_starter_dir: Path) -> None:
    """Zero deprecated MLflow Stages API calls appear anywhere in starter Python code."""
    for py_file in sorted(sdc_t08_p2_starter_dir.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        assert "transition_model_version_stage" not in src
        assert 'stage="Production"' not in src
        assert 'stage="Staging"' not in src


def test_sdc_t08_p2_no_stray_mlruns_in_capstone_dir(sdc_t08_p2_starter_dir: Path) -> None:
    """Running tests leaves zero stray mlruns/ or mlflow.db files inside the capstone tree."""
    capstone_dir = sdc_t08_p2_starter_dir.parent
    assert not (capstone_dir / "mlruns").exists()
    assert not (capstone_dir / "mlflow.db").exists()
    assert not (sdc_t08_p2_starter_dir / "mlruns").exists()
    assert not (sdc_t08_p2_starter_dir / "mlflow.db").exists()


def test_sdc_t08_p2_readme_contains_required_certification_name(sdc_t08_p2_starter_dir: Path) -> None:
    """Capstone README includes exact required AWS Certified Cloud Practitioner certification name and zero banned calques."""
    readme = (sdc_t08_p2_starter_dir.parent / "README.md").read_text(encoding="utf-8")
    starter_readme = (sdc_t08_p2_starter_dir / "README.md").read_text(encoding="utf-8")
    assert "AWS Certified Cloud Practitioner (Cloud Fundamentals)" in readme
    assert "النموذج البطل" not in readme
    assert "النموذج البطل" not in starter_readme
