#!/usr/bin/env python3
"""Level 4 Graduation Capstone CLI: Offline smoke runner & YAML/Grafana ops verifier."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import httpx
import numpy as np
import yaml
from platform_pkg.app import create_platform_app

STARTER_DIR = Path(__file__).resolve().parent


def audit_ops_manifests(starter_dir: Path = STARTER_DIR) -> dict[str, Any]:
    """Validate compose.yaml, monitoring/prometheus-rules.yaml, and monitoring/grafana-dashboard.json."""
    violations: list[str] = []

    compose_path = starter_dir / "compose.yaml"
    compose_doc = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    services = compose_doc.get("services", {}) if isinstance(compose_doc, dict) else {}
    required_services = {"api", "mlflow", "prometheus", "grafana"}
    missing_services = sorted(required_services - set(services.keys()))
    if missing_services:
        violations.append(f"compose_missing_services:{missing_services}")
    for svc_name, svc_cfg in services.items():
        img = str(svc_cfg.get("image", ""))
        if img.endswith(":latest"):
            violations.append(f"compose_latest_tag_banned:{svc_name}")

    rules_path = starter_dir / "monitoring" / "prometheus-rules.yaml"
    rules_doc = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    if not isinstance(rules_doc, dict) or rules_doc.get("apiVersion") != "monitoring.coreos.com/v1":
        violations.append("prometheus_rules_invalid_api_version")
    if not isinstance(rules_doc, dict) or rules_doc.get("kind") != "PrometheusRule":
        violations.append("prometheus_rules_invalid_kind")
    alert_exprs = [
        str(rule.get("expr", ""))
        for grp in (rules_doc.get("spec", {}).get("groups", []) if isinstance(rules_doc, dict) else [])
        for rule in grp.get("rules", [])
        if "alert" in rule
    ]
    if len(alert_exprs) < 2 or not all(" and " in " ".join(e.lower().split()) for e in alert_exprs):
        violations.append("prometheus_rules_missing_paired_burn_windows")

    dash_path = starter_dir / "monitoring" / "grafana-dashboard.json"
    dash_doc = json.loads(dash_path.read_text(encoding="utf-8"))
    panels = dash_doc.get("panels", []) if isinstance(dash_doc, dict) else []
    if len(panels) < 4:
        violations.append("grafana_dashboard_requires_at_least_4_panels")

    return {
        "passed": len(violations) == 0,
        "services": sorted(services.keys()),
        "alert_count": len(alert_exprs),
        "grafana_panels": len(panels),
        "violations": violations,
    }


async def run_platform_smoke_demo(work_dir: Path) -> dict[str, Any]:
    """Exercise /readyz, /v1/predict, /v1/chat/completions (SSE), /v1/drift/evaluate, /v1/release/gate, and /metrics."""
    app = create_platform_app(work_dir=work_dir, canary_pct=25)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://platform.local") as client:
            ready = (await client.get("/readyz")).json()
            pred = (
                await client.post(
                    "/v1/predict",
                    json={
                        "request_id": "req-smoke-01",
                        "user_id": "usr-ksa-101",
                        "features": [72.0, 0.28, 11.0, 0.0],
                        "note": "Customer phone +966512345678 key sk-proj-secret12345678",
                    },
                )
            ).json()

            sse_resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen3-8b-instruct-fp8",
                    "messages": [{"role": "user", "content": "Check status for ID 1098765432"}],
                    "max_tokens": 6,
                    "stream": True,
                },
            )
            sse_lines = [ln for ln in sse_resp.text.splitlines() if ln.startswith("data: ")]

            rng = np.random.default_rng(7)
            drift = (
                await client.post(
                    "/v1/drift/evaluate",
                    json={
                        "feature_name": "debt_ratio",
                        "reference_values": rng.normal(0.35, 0.08, size=120).tolist(),
                        "production_values": rng.normal(0.62, 0.12, size=120).tolist(),
                    },
                )
            ).json()

            gate = (
                await client.post(
                    "/v1/release/gate",
                    json={
                        "candidate_version": ready["challenger_version"],
                        "prod_f1": 0.90,
                        "candidate_f1": 0.92,
                        "critical_cves": 0,
                        "baseline_psi": 0.04,
                        "ks_statistic": 0.05,
                        "pdpl_region": "me-central-1",
                        "rollback_target_version": ready["champion_version"],
                        "promote_if_approved": True,
                    },
                )
            ).json()

            metrics_text = (await client.get("/metrics")).text
            spans = app.state.telemetry.exported_spans()

    return {
        "ready": ready,
        "predict": pred,
        "sse_chunk_count": len(sse_lines),
        "drift": drift,
        "gate": gate,
        "has_prometheus_metrics": "ml_platform_requests_total" in metrics_text,
        "span_count": len(spans),
    }


def main() -> int:
    ops = audit_ops_manifests()
    with tempfile.TemporaryDirectory(prefix="sdc_t08_l4_smoke_") as tmp:
        smoke = asyncio.run(run_platform_smoke_demo(Path(tmp)))
    print("Ops Manifests Audit:", ops)
    print("Platform Smoke Demo:", {k: v for k, v in smoke.items() if k != "ready"})
    assert ops["passed"] is True
    assert smoke["gate"]["decision"] == "APPROVE"
    assert smoke["gate"]["promoted_to_champion"] is True
    assert smoke["has_prometheus_metrics"] is True
    assert smoke["sse_chunk_count"] >= 2
    print("Level 4 Graduation Capstone platform checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
