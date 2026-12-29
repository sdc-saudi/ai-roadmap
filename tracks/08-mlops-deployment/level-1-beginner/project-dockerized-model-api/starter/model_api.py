#!/usr/bin/env python3
"""Thin production entrypoint for Uvicorn (`uvicorn model_api:app`) and in-process capstone verification."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx

STARTER_DIR = Path(__file__).resolve().parent
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

from model_api_pkg.app import audit_container_bundle, create_model_api_app  # noqa: E402
from model_api_pkg.training import train_and_export_onnx  # noqa: E402

app = create_model_api_app(os.environ.get("MODEL_MANIFEST_PATH"))


async def run_inprocess_verification(manifest_path: Path) -> dict[str, Any]:
    """Verify `/healthz`, `/readyz`, `/v1/predict`, and `/metrics` in-process via `httpx.ASGITransport`."""
    serving_app = create_model_api_app(manifest_path)
    async with serving_app.router.lifespan_context(serving_app):
        transport = httpx.ASGITransport(app=serving_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://capstone-local") as client:
            health = await client.get("/healthz")
            ready = await client.get("/readyz")
            pred = await client.post(
                "/v1/predict",
                json={
                    "request_id": "cap-check-01",
                    "instances": [
                        {
                            "debt_ratio": 1.15,
                            "late_payments": 7.0,
                            "income_norm": -1.2,
                            "credit_utilization": 0.92,
                            "region": "riyadh-1",
                        },
                        {
                            "debt_ratio": 0.12,
                            "late_payments": 0.0,
                            "income_norm": 1.6,
                            "credit_utilization": 0.15,
                            "region": "jeddah-1",
                        },
                    ],
                },
            )
            prom = await client.get("/metrics")
            return {
                "health_status": health.status_code,
                "ready_status": ready.status_code,
                "ready_body": ready.json(),
                "predict_status": pred.status_code,
                "predict_body": pred.json(),
                "metrics_status": prom.status_code,
                "metrics_has_counter": "capstone_api_requests_total" in prom.text,
            }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sdc_t08_p1_run_") as tmp:
        _, manifest_path, manifest, parity = train_and_export_onnx(Path(tmp) / "artifacts")
        api_out = asyncio.run(run_inprocess_verification(manifest_path))

    bundle_audit = audit_container_bundle(STARTER_DIR)
    print(f"Model version      : {manifest.model_version} (eval_acc={manifest.eval_accuracy})")
    print(f"ONNX SHA-256       : {manifest.sha256[:16]}... | parity_diff={parity.max_abs_diff:.2e}")
    print(
        f"HTTP endpoints     : /healthz={api_out['health_status']} | "
        f"/readyz={api_out['ready_status']} | /v1/predict={api_out['predict_status']} | "
        f"/metrics={api_out['metrics_status']}"
    )
    print("Predict response   :", json.dumps(api_out["predict_body"]["predictions"]))
    print(f"Container audit ok : {bundle_audit.ok}")

    assert parity.allclose and parity.label_agreement == 1.0
    assert api_out["health_status"] == 200
    assert api_out["ready_status"] == 200
    assert api_out["predict_status"] == 200
    assert api_out["metrics_has_counter"] is True
    assert bundle_audit.ok is True
    print("\nLevel 1 Capstone (Dockerized Model API) verification passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
