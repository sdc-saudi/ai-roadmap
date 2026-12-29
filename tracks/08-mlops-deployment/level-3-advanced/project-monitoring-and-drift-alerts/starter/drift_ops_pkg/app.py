"""FastAPI lifespan service exposing /healthz, /readyz, /v1/monitor/evaluate, /v1/retrain/trigger, /metrics."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import yaml
from fastapi import FastAPI, Response

from .alerts import AlertDispatcher
from .drift_monitor import DriftMonitorEngine
from .retrainer import IsolatedMLflowRetrainer, build_credit_dataset
from .schemas import (
    HealthResponse,
    MonitorEvaluateRequest,
    MonitorEvaluateResponse,
    RetrainTriggerRequest,
    RetrainTriggerResponse,
)


def audit_compose_yaml(compose_path: Path) -> dict[str, Any]:
    """Validate starter/compose.yaml with PyYAML for pinned images, healthchecks, and internal network."""
    doc = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    assert isinstance(doc, dict), "compose.yaml must be a YAML mapping"
    services = doc.get("services") or {}
    violations: list[str] = []

    if "drift-monitor-api" not in services:
        violations.append("missing_service:drift-monitor-api")
    if "prometheus" not in services:
        violations.append("missing_service:prometheus")

    for svc_name, cfg in services.items():
        if not isinstance(cfg, dict):
            violations.append(f"{svc_name}:invalid_config")
            continue
        image = str(cfg.get("image", ""))
        if not image or image.endswith(":latest"):
            violations.append(f"{svc_name}:unpinned_or_latest_image")
        if "healthcheck" not in cfg:
            violations.append(f"{svc_name}:missing_healthcheck")
        if not cfg.get("networks"):
            violations.append(f"{svc_name}:missing_network_isolation")

    return {
        "passed": len(violations) == 0,
        "services": sorted(services.keys()),
        "networks": sorted((doc.get("networks") or {}).keys()),
        "violations": violations,
    }


def create_drift_ops_app(
    work_dir: Path,
    *,
    webhook_url: str | None = None,
    webhook_transport: httpx.BaseTransport | None = None,
    clock: Callable[[], float] | None = None,
) -> FastAPI:
    """Factory creating a fully isolated FastAPI monitoring & retraining service."""
    state_holder: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        work_dir.mkdir(parents=True, exist_ok=True)
        monitor = DriftMonitorEngine(work_dir / "online_features.db")
        # Seed baseline fresh feature so readiness & default evaluations work immediately
        monitor.upsert_feature("acct-10", "spend_7d", 240.0, event_ts=1000, ttl_seconds=600)
        dispatcher = AlertDispatcher(
            work_dir / "alerts.jsonl",
            webhook_url=webhook_url,
            webhook_transport=webhook_transport,
            clock=clock,
        )
        retrainer = IsolatedMLflowRetrainer(work_dir / "mlflow_store")
        retrainer.bootstrap_initial_champion("credit-risk-l3")

        app.state.monitor = monitor
        app.state.dispatcher = dispatcher
        app.state.retrainer = retrainer
        app.state.work_dir = work_dir
        state_holder["ready"] = True
        try:
            yield
        finally:
            monitor.close()
            state_holder["ready"] = False

    app = FastAPI(
        title="SDC Level 3 Capstone — Drift Monitoring & Automated Retraining Service",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/healthz", response_model=HealthResponse)
    async def healthz() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.get("/readyz", response_model=HealthResponse)
    async def readyz() -> HealthResponse:
        champ = app.state.retrainer.get_alias_version("credit-risk-l3", "champion")
        return HealthResponse(
            status="ready",
            champion_version=champ,
            alerts_emitted=app.state.dispatcher.emitted_count,
        )

    @app.post("/v1/monitor/evaluate", response_model=MonitorEvaluateResponse)
    async def evaluate_window(req: MonitorEvaluateRequest) -> MonitorEvaluateResponse:
        severity, reason, metrics = app.state.monitor.evaluate(
            model_id=req.model_id,
            reference_scores=req.reference_scores,
            current_scores=req.current_scores,
            entity_id=req.entity_id,
            feature_name=req.feature_name,
            now_ts=req.now_ts,
            reference_categories=req.reference_categories,
            current_categories=req.current_categories,
        )
        alert = app.state.dispatcher.dispatch(
            model_id=req.model_id,
            severity=severity,
            reason=reason,
            debug_note=req.debug_note,
        )
        return MonitorEvaluateResponse(
            model_id=req.model_id,
            severity=severity,
            metrics=metrics,
            alert=alert,
            retrain_recommended=(severity == "CRITICAL"),
        )

    @app.post("/v1/retrain/trigger", response_model=RetrainTriggerResponse)
    async def trigger_retrain(req: RetrainTriggerRequest) -> RetrainTriggerResponse:
        if req.records is not None:
            batch_df = pd.DataFrame(req.records)
        else:
            batch_df = build_credit_dataset(n_rows=360, seed=req.seed, label_noise=0.01)
            if req.inject_corrupt_batch:
                batch_df.loc[0, "income_k"] = -999.0
                batch_df.loc[1, "debt_ratio"] = float("nan")
                batch_df.loc[2, "default_flag"] = 99

        outcome = app.state.retrainer.run_retraining(
            model_name=req.model_name,
            train_df=batch_df,
            reason=req.reason,
            c_reg=1.5,
        )
        app.state.monitor.record_retrain_outcome(req.model_name, outcome.status)
        return outcome

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        payload = app.state.monitor.render_prometheus_metrics()
        return Response(content=payload, media_type="text/plain; version=0.0.4; charset=utf-8")

    return app
