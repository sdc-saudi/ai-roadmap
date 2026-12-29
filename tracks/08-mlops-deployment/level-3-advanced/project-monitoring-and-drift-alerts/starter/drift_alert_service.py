#!/usr/bin/env python3
"""Level 3 Capstone Thin CLI Entrypoint: Live ASGI Drift Monitoring, Prometheus Metrics & Retraining Demo."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import httpx
import numpy as np

STARTER_DIR = Path(__file__).resolve().parent
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

from drift_ops_pkg import audit_compose_yaml, create_drift_ops_app  # noqa: E402


async def run_end_to_end_demo(work_dir: Path) -> dict[str, object]:
    """Exercise /healthz, /readyz, /v1/monitor/evaluate, /v1/retrain/trigger, and /metrics over ASGI."""
    app = create_drift_ops_app(work_dir)
    rng = np.random.default_rng(42)
    ref_scores = rng.normal(0.30, 0.10, size=400).tolist()
    healthy_scores = rng.normal(0.305, 0.10, size=400).tolist()
    drifted_scores = rng.normal(0.68, 0.14, size=400).tolist()

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            ready = (await client.get("/readyz")).json()

            ok_resp = (
                await client.post(
                    "/v1/monitor/evaluate",
                    json={
                        "model_id": "credit-risk-l3",
                        "entity_id": "acct-10",
                        "feature_name": "spend_7d",
                        "now_ts": 1200,
                        "reference_scores": ref_scores,
                        "current_scores": healthy_scores,
                    },
                )
            ).json()

            crit_resp = (
                await client.post(
                    "/v1/monitor/evaluate",
                    json={
                        "model_id": "credit-risk-l3",
                        "entity_id": "acct-10",
                        "feature_name": "spend_7d",
                        "now_ts": 1200,
                        "reference_scores": ref_scores,
                        "current_scores": drifted_scores,
                        "debug_note": "trace=4bf92f3577b34da6a3ce929d0e0e4736 key=sk-proj-9988776655443322 phone=+966501234567",
                    },
                )
            ).json()

            quarantined = (
                await client.post(
                    "/v1/retrain/trigger",
                    json={"model_name": "credit-risk-l3", "inject_corrupt_batch": True},
                )
            ).json()

            promoted = (
                await client.post(
                    "/v1/retrain/trigger",
                    json={"model_name": "credit-risk-l3", "reason": "severe_distribution_drift", "seed": 108},
                )
            ).json()

            metrics_text = (await client.get("/metrics")).text

    compose_audit = audit_compose_yaml(STARTER_DIR / "compose.yaml")
    return {
        "ready": ready,
        "healthy_eval": ok_resp,
        "critical_eval": crit_resp,
        "quarantined_retrain": quarantined,
        "promoted_retrain": promoted,
        "metrics_has_psi": "sdc_drift_psi_score" in metrics_text,
        "compose_audit": compose_audit,
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sdc_t08_p3_demo_") as tmp:
        res = asyncio.run(run_end_to_end_demo(Path(tmp)))
        print("Ready:", res["ready"])
        print("Healthy Eval:", res["healthy_eval"]["severity"], res["healthy_eval"]["metrics"])  # type: ignore[index]
        print("Critical Eval:", res["critical_eval"]["severity"], res["critical_eval"]["alert"]["scrubbed_note"])  # type: ignore[index]
        print("Quarantined Batch:", res["quarantined_retrain"]["status"], res["quarantined_retrain"]["quarantine_reasons"])  # type: ignore[index]
        print("Promoted Retrain:", res["promoted_retrain"]["status"], "champ=", res["promoted_retrain"]["champion_version"], "rollback=", res["promoted_retrain"]["rollback_version"])  # type: ignore[index]
        print("Compose Audit:", res["compose_audit"])

        assert res["healthy_eval"]["severity"] == "HEALTHY"  # type: ignore[index]
        assert res["critical_eval"]["severity"] == "CRITICAL"  # type: ignore[index]
        assert "sk-proj-9988776655443322" not in res["critical_eval"]["alert"]["scrubbed_note"]  # type: ignore[index]
        assert res["quarantined_retrain"]["status"] == "quarantined"  # type: ignore[index]
        assert res["promoted_retrain"]["status"] == "promoted"  # type: ignore[index]
        assert res["metrics_has_psi"] is True
        assert res["compose_audit"]["passed"] is True  # type: ignore[index]
        print("Level 3 Capstone end-to-end drift monitoring & retraining checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
