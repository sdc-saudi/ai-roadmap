"""Proof-of-Build acceptance tests for Track 08 / Level 3 Capstone (Monitoring, Drift Alerts & Retraining)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest


def test_compose_yaml_structural_audit(
    sdc_t08_p3_pkg: Any, sdc_t08_p3_starter_dir: Path
) -> None:
    """starter/compose.yaml parses cleanly via PyYAML with pinned images, healthchecks, and internal network."""
    audit = sdc_t08_p3_pkg.audit_compose_yaml(sdc_t08_p3_starter_dir / "compose.yaml")
    assert audit["passed"] is True, f"compose.yaml violations: {audit['violations']}"
    assert "drift-monitor-api" in audit["services"]
    assert "prometheus" in audit["services"]
    assert "mlops_internal" in audit["networks"]


def test_multi_signal_drift_metrics_ks_psi_js_and_chi2(
    sdc_t08_p3_pkg: Any, sdc_t08_p3_score_windows: dict[str, list[float]]
) -> None:
    """Verifies 10-quantile PSI, tie-safe scipy KS, Jensen-Shannon distance, and Chi-squared test."""
    ref = sdc_t08_p3_score_windows["reference"]
    ok = sdc_t08_p3_score_windows["healthy"]
    crit = sdc_t08_p3_score_windows["critical"]

    psi_ok = sdc_t08_p3_pkg.compute_psi(ref, ok)
    psi_crit = sdc_t08_p3_pkg.compute_psi(ref, crit)
    assert psi_ok < 0.10
    assert psi_crit >= 0.25

    ks_ok, _ = sdc_t08_p3_pkg.compute_ks_test(ref, ok)
    ks_crit, pval_crit = sdc_t08_p3_pkg.compute_ks_test(ref, crit)
    assert ks_ok < 0.12
    assert ks_crit >= 0.50 and pval_crit < 0.001

    js_ok = sdc_t08_p3_pkg.compute_js_distance(ref, ok)
    js_crit = sdc_t08_p3_pkg.compute_js_distance(ref, crit)
    assert js_ok < js_crit <= 1.0

    # Categorical Chi-squared shift detection
    ref_cats = ["riyadh"] * 70 + ["jeddah"] * 20 + ["dammam"] * 10
    shifted_cats = ["riyadh"] * 15 + ["jeddah"] * 25 + ["dammam"] * 60
    chi2_p = sdc_t08_p3_pkg.compute_categorical_chi2_pvalue(ref_cats, shifted_cats)
    assert chi2_p < 0.001


def test_ks_handles_heavy_ties_without_error(sdc_t08_p3_pkg: Any) -> None:
    """Tie-safe KS evaluation works cleanly on quantized/discrete score arrays."""
    ref = [0.2] * 100 + [0.4] * 100
    cur = [0.2] * 20 + [0.8] * 180
    stat, pval = sdc_t08_p3_pkg.compute_ks_test(ref, cur)
    assert stat >= 0.5
    assert pval < 0.001


def test_alert_dispatcher_scrubs_secrets_and_pdpl_while_preserving_otel_trace(
    sdc_t08_p3_pkg: Any, tmp_path: Path
) -> None:
    """Alert JSONL sink scrubs secrets + Saudi PDPL PII without mangling 32-hex OTel trace IDs."""
    t = [1000.0]
    sink = tmp_path / "alerts.jsonl"
    dispatcher = sdc_t08_p3_pkg.AlertDispatcher(sink, dedup_window_seconds=300.0, clock=lambda: t[0])

    raw_note = (
        "model=/var/app/models/v1.onnx trace=4bf92f3577b34da6a3ce929d0e0e4736 "
        "key=sk-proj-99887766554433221100 phone=+966501234567 nid=1098765432 iban=SA0380000000608010167519"
    )
    rec = dispatcher.dispatch("credit-risk-l3", "CRITICAL", "severe_distribution_drift", raw_note)
    assert rec.route == "pagerduty_and_retrain"
    assert rec.deduplicated is False
    assert "/var/app/models/v1.onnx" in rec.scrubbed_note
    assert "4bf92f3577b34da6a3ce929d0e0e4736" in rec.scrubbed_note
    for leak in ("sk-proj-99887766554433221100", "+966501234567", "1098765432", "SA0380000000608010167519"):
        assert leak not in rec.scrubbed_note

    lines = sink.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert "sk-proj-99887766554433221100" not in lines[0]


def test_alert_dispatcher_deduplication_and_webhook_delivery(
    sdc_t08_p3_pkg: Any, tmp_path: Path
) -> None:
    """Suppresses duplicate alerts inside dedup window and delivers non-dedup alerts via httpx webhook."""
    t = [2000.0]
    received_webhooks: list[dict[str, Any]] = []

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        received_webhooks.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"accepted": True})

    transport = httpx.MockTransport(_mock_handler)
    sink = tmp_path / "alerts_dedup.jsonl"
    dispatcher = sdc_t08_p3_pkg.AlertDispatcher(
        sink,
        dedup_window_seconds=300.0,
        webhook_url="https://hooks.internal/ml-alerts",
        webhook_transport=transport,
        clock=lambda: t[0],
    )

    first = dispatcher.dispatch("credit-risk-l3", "WARNING", "moderate_distribution_shift", "note-1")
    assert first.deduplicated is False
    assert len(received_webhooks) == 1

    t[0] += 60.0
    second = dispatcher.dispatch("credit-risk-l3", "WARNING", "moderate_distribution_shift", "note-2")
    assert second.deduplicated is True
    assert len(received_webhooks) == 1

    t[0] += 301.0
    third = dispatcher.dispatch("credit-risk-l3", "WARNING", "moderate_distribution_shift", "note-3")
    assert third.deduplicated is False
    assert len(received_webhooks) == 2


def test_pandera_schema_rejects_bad_batch_and_accepts_clean_batch(sdc_t08_p3_pkg: Any) -> None:
    clean_df = sdc_t08_p3_pkg.build_credit_dataset(n_rows=60, seed=7)
    ok, failures = sdc_t08_p3_pkg.validate_batch_dataframe(clean_df)
    assert ok is True and failures == []

    bad_df = clean_df.copy()
    bad_df.loc[0, "income_k"] = -50.0
    bad_df.loc[1, "default_flag"] = 7
    ok_bad, bad_failures = sdc_t08_p3_pkg.validate_batch_dataframe(bad_df)
    assert ok_bad is False
    assert len(bad_failures) >= 2


def test_retrainer_isolates_mlflow_in_tmp_path_and_never_uses_deprecated_stages(
    sdc_t08_p3_pkg: Any, tmp_path: Path
) -> None:
    """Isolated SQLite MLflow 3.x uses @challenger/@champion/@rollback with zero stray mlruns/."""
    retrainer = sdc_t08_p3_pkg.IsolatedMLflowRetrainer(tmp_path / "mlflow_unit")
    v1 = retrainer.bootstrap_initial_champion("credit-risk-unit")
    assert v1.status == "promoted"
    assert v1.champion_version == "1"
    assert v1.onnx_parity_max_diff is not None and v1.onnx_parity_max_diff <= 1e-4

    v2_df = sdc_t08_p3_pkg.build_credit_dataset(n_rows=360, seed=88, label_noise=0.0)
    v2 = retrainer.run_retraining("credit-risk-unit", v2_df, reason="drift_recovery", c_reg=1.5)
    assert v2.status == "promoted"
    assert v2.champion_version == "2"
    assert v2.rollback_version == "1"
    assert (tmp_path / "mlflow_unit" / "mlflow_l3_registry.db").is_file()


def test_retrainer_quarantines_corrupt_batch_and_protects_champion(
    sdc_t08_p3_pkg: Any, tmp_path: Path
) -> None:
    """Corrupt training batch fails Pandera contract, writes quarantine JSONL, and keeps @champion untouched."""
    retrainer = sdc_t08_p3_pkg.IsolatedMLflowRetrainer(tmp_path / "mlflow_quarantine")
    v1 = retrainer.bootstrap_initial_champion("credit-risk-q")
    assert v1.champion_version == "1"

    bad_df = sdc_t08_p3_pkg.build_credit_dataset(n_rows=80, seed=19)
    bad_df.loc[0, "debt_ratio"] = float("nan")
    bad_df.loc[1, "income_k"] = -10.0

    outcome = retrainer.run_retraining("credit-risk-q", bad_df, reason="bad_batch_test")
    assert outcome.status == "quarantined"
    assert outcome.champion_version == "1"
    assert len(outcome.quarantine_reasons) >= 2
    assert retrainer.quarantine_path.is_file()


@pytest.mark.asyncio
async def test_asgi_healthz_and_readyz_endpoints(
    sdc_t08_p3_pkg: Any, tmp_path: Path
) -> None:
    app = sdc_t08_p3_pkg.create_drift_ops_app(tmp_path / "svc_health")
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        r_health = await client.get("/healthz")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_ready = await client.get("/readyz")
        assert r_ready.status_code == 200
        body = r_ready.json()
        assert body["status"] == "ready"
        assert body["champion_version"] == "1"


@pytest.mark.asyncio
async def test_asgi_monitor_evaluate_healthy_vs_critical_and_prometheus_metrics(
    sdc_t08_p3_pkg: Any, sdc_t08_p3_score_windows: dict[str, list[float]], tmp_path: Path
) -> None:
    """Live ASGI /v1/monitor/evaluate detects KS+PSI drift, writes scrubbed JSONL, and updates /metrics."""
    work_dir = tmp_path / "svc_eval"
    app = sdc_t08_p3_pkg.create_drift_ops_app(work_dir)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        r_ok = await client.post(
            "/v1/monitor/evaluate",
            json={
                "model_id": "credit-risk-l3",
                "entity_id": "acct-10",
                "feature_name": "spend_7d",
                "now_ts": 1200,
                "reference_scores": sdc_t08_p3_score_windows["reference"],
                "current_scores": sdc_t08_p3_score_windows["healthy"],
            },
        )
        assert r_ok.status_code == 200
        ok_data = r_ok.json()
        assert ok_data["severity"] == "HEALTHY"
        assert ok_data["retrain_recommended"] is False

        r_crit = await client.post(
            "/v1/monitor/evaluate",
            json={
                "model_id": "credit-risk-l3",
                "entity_id": "acct-10",
                "feature_name": "spend_7d",
                "now_ts": 1200,
                "reference_scores": sdc_t08_p3_score_windows["reference"],
                "current_scores": sdc_t08_p3_score_windows["critical"],
                "debug_note": "token=ghp_1234567890abcdefghijklmno trace=4bf92f3577b34da6a3ce929d0e0e4736",
            },
        )
        assert r_crit.status_code == 200
        crit_data = r_crit.json()
        assert crit_data["severity"] == "CRITICAL"
        assert crit_data["retrain_recommended"] is True
        assert crit_data["metrics"]["psi"] >= 0.25
        assert crit_data["metrics"]["ks_statistic"] >= 0.50
        assert "ghp_1234567890abcdefghijklmno" not in crit_data["alert"]["scrubbed_note"]
        assert "4bf92f3577b34da6a3ce929d0e0e4736" in crit_data["alert"]["scrubbed_note"]

        r_metrics = await client.get("/metrics")
        assert r_metrics.status_code == 200
        metrics_body = r_metrics.text
        assert "sdc_drift_psi_score" in metrics_body
        assert "sdc_drift_ks_statistic" in metrics_body
        assert "sdc_drift_evaluations_total" in metrics_body

    alerts_file = work_dir / "alerts.jsonl"
    assert alerts_file.is_file()
    assert "ghp_1234567890abcdefghijklmno" not in alerts_file.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_asgi_monitor_detects_stale_feature_ttl_as_critical(
    sdc_t08_p3_pkg: Any, sdc_t08_p3_score_windows: dict[str, list[float]], tmp_path: Path
) -> None:
    """Even with healthy scores, an expired online feature TTL triggers CRITICAL alert."""
    app = sdc_t08_p3_pkg.create_drift_ops_app(tmp_path / "svc_ttl")
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        r_stale = await client.post(
            "/v1/monitor/evaluate",
            json={
                "model_id": "credit-risk-l3",
                "entity_id": "acct-10",
                "feature_name": "spend_7d",
                "now_ts": 5000,  # seeded event_ts=1000, ttl=600 -> stale!
                "reference_scores": sdc_t08_p3_score_windows["reference"],
                "current_scores": sdc_t08_p3_score_windows["healthy"],
            },
        )
        assert r_stale.status_code == 200
        data = r_stale.json()
        assert data["metrics"]["feature_fresh"] is False
        assert data["severity"] == "CRITICAL"
        assert data["alert"]["reason"] == "stale_online_feature_ttl"


@pytest.mark.asyncio
async def test_asgi_retrain_trigger_promotes_clean_and_quarantines_corrupt(
    sdc_t08_p3_pkg: Any, tmp_path: Path
) -> None:
    """Live ASGI /v1/retrain/trigger blocks corrupt batches via Pandera and promotes clean ONNX challenger."""
    app = sdc_t08_p3_pkg.create_drift_ops_app(tmp_path / "svc_retrain")
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        r_bad = await client.post(
            "/v1/retrain/trigger",
            json={"model_name": "credit-risk-l3", "inject_corrupt_batch": True},
        )
        assert r_bad.status_code == 200
        bad_data = r_bad.json()
        assert bad_data["status"] == "quarantined"
        assert bad_data["champion_version"] == "1"

        r_good = await client.post(
            "/v1/retrain/trigger",
            json={"model_name": "credit-risk-l3", "reason": "severe_distribution_drift", "seed": 111},
        )
        assert r_good.status_code == 200
        good_data = r_good.json()
        assert good_data["status"] == "promoted"
        assert good_data["champion_version"] == "2"
        assert good_data["rollback_version"] == "1"
        assert good_data["onnx_parity_max_diff"] <= 1e-4
        assert good_data["onnx_sha256"] and len(good_data["onnx_sha256"]) == 64

        r_metrics = await client.get("/metrics")
        assert 'sdc_retrain_runs_total{model_name="credit-risk-l3",status="quarantined"} 1.0' in r_metrics.text
        assert 'sdc_retrain_runs_total{model_name="credit-risk-l3",status="promoted"} 1.0' in r_metrics.text


@pytest.mark.asyncio
async def test_asgi_monitor_categorical_chi2_shift_triggers_warning(
    sdc_t08_p3_pkg: Any, sdc_t08_p3_score_windows: dict[str, list[float]], tmp_path: Path
) -> None:
    app = sdc_t08_p3_pkg.create_drift_ops_app(tmp_path / "svc_chi2")
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        resp = await client.post(
            "/v1/monitor/evaluate",
            json={
                "model_id": "credit-risk-l3",
                "entity_id": "acct-10",
                "feature_name": "spend_7d",
                "now_ts": 1200,
                "reference_scores": sdc_t08_p3_score_windows["reference"],
                "current_scores": sdc_t08_p3_score_windows["healthy"],
                "reference_categories": ["riyadh"] * 80 + ["jeddah"] * 20,
                "current_categories": ["riyadh"] * 15 + ["jeddah"] * 85,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["metrics"]["chi2_pvalue"] is not None
        assert data["metrics"]["chi2_pvalue"] < 0.001
        assert data["severity"] == "WARNING"


def test_retrainer_rejects_degraded_model_by_quality_gate(
    sdc_t08_p3_pkg: Any, tmp_path: Path
) -> None:
    """Flipped-label batch passes Pandera schema but is blocked by MLflow golden-F1 gate."""
    retrainer = sdc_t08_p3_pkg.IsolatedMLflowRetrainer(tmp_path / "mlflow_gate")
    retrainer.bootstrap_initial_champion("credit-risk-g")

    flipped_df = sdc_t08_p3_pkg.build_credit_dataset(n_rows=320, seed=55, label_noise=0.0)
    flipped_df["default_flag"] = 1 - flipped_df["default_flag"]

    outcome = retrainer.run_retraining("credit-risk-g", flipped_df, reason="label_corruption")
    assert outcome.status == "rejected_by_gate"
    assert outcome.champion_version == "1"


def test_no_deprecated_mlflow_stages_api_in_starter(sdc_t08_p3_starter_dir: Path) -> None:
    """Hard security & modernization invariant: zero transition_model_version_stage calls in starter/."""
    for py_file in sorted(sdc_t08_p3_starter_dir.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        assert "transition_model_version_stage" not in src
