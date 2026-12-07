#!/usr/bin/env python3
"""Station 03 Example: FastAPI-style typed REST serving router & in-process TestClient (no port binding)."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any


class SchemaValidationError(ValueError):
    def __init__(self, details: list[dict[str, str]]) -> None:
        super().__init__("Request validation failed")
        self.details = details


@dataclass(frozen=True)
class PredictRequest:
    request_id: str
    features: tuple[float, ...]
    model_version: str = "v1"

    @classmethod
    def model_validate(cls, payload: dict[str, Any], expected_dim: int = 4) -> PredictRequest:
        errors: list[dict[str, str]] = []
        if not isinstance(payload, dict):
            raise SchemaValidationError([{"field": "body", "msg": "Payload must be a JSON object"}])

        req_id = payload.get("request_id")
        if not isinstance(req_id, str) or not req_id.strip():
            errors.append({"field": "request_id", "msg": "Must be a non-empty string"})

        raw_feats = payload.get("features")
        clean_feats: list[float] = []
        if not isinstance(raw_feats, list) or len(raw_feats) != expected_dim:
            errors.append({"field": "features", "msg": f"Must be a list of length {expected_dim}"})
        else:
            for idx, val in enumerate(raw_feats):
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    errors.append({"field": f"features[{idx}]", "msg": "Must be a finite float/int"})
                elif not (-1000.0 <= float(val) <= 1000.0):
                    errors.append({"field": f"features[{idx}]", "msg": "Out of bounds [-1000, 1000]"})
                else:
                    clean_feats.append(float(val))

        if errors:
            raise SchemaValidationError(errors)

        version = str(payload.get("model_version", "v1")).strip() or "v1"
        return cls(request_id=req_id.strip(), features=tuple(clean_feats), model_version=version)


@dataclass(frozen=True)
class HTTPResponse:
    status_code: int
    headers: dict[str, str]
    body: dict[str, Any]


@dataclass
class LinearRiskModel:
    version: str = "v1.2.0"
    weights: tuple[float, ...] = (0.35, 0.85, 0.20, -0.15)
    bias: float = -1.1

    def predict(self, features: tuple[float, ...]) -> tuple[float, str]:
        z = sum(w * x for w, x in zip(self.weights, features)) + self.bias
        prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        label = "high_risk" if prob >= 0.5 else "low_risk"
        return round(prob, 4), label


@dataclass
class ModelServiceRouter:
    model: LinearRiskModel | None = None
    total_requests: int = 0
    failed_requests: int = 0
    audit_trail: list[dict[str, Any]] = field(default_factory=list)

    def load_model(self, model: LinearRiskModel) -> None:
        self.model = model

    def handle(self, method: str, path: str, body: dict[str, Any] | None = None) -> HTTPResponse:
        t0 = time.perf_counter()
        self.total_requests += 1
        headers = {"content-type": "application/json"}

        if method == "GET" and path == "/health":
            return HTTPResponse(200, headers, {"status": "alive"})

        if method == "GET" and path == "/ready":
            if self.model is None:
                self.failed_requests += 1
                return HTTPResponse(503, headers, {"status": "not_ready", "reason": "model_not_loaded"})
            return HTTPResponse(200, headers, {"status": "ready", "model_version": self.model.version})

        if method == "POST" and path == "/predict":
            if self.model is None:
                self.failed_requests += 1
                return HTTPResponse(503, headers, {"detail": "Model not loaded yet"})
            try:
                req = PredictRequest.model_validate(body or {})
            except SchemaValidationError as exc:
                self.failed_requests += 1
                return HTTPResponse(422, headers, {"detail": exc.details})

            score, label = self.model.predict(req.features)
            latency_ms = round((time.perf_counter() - t0) * 1000, 3)
            resp_body = {
                "request_id": req.request_id,
                "model_version": self.model.version,
                "risk_score": score,
                "label": label,
                "latency_ms": latency_ms,
            }
            self.audit_trail.append({"request_id": req.request_id, "status": 200, "latency_ms": latency_ms})
            return HTTPResponse(200, headers, resp_body)

        self.failed_requests += 1
        return HTTPResponse(404, headers, {"detail": f"Route {method} {path} not found"})


class InProcessTestClient:
    """ASGI-like test client calling the router directly in memory without binding sockets."""

    def __init__(self, router: ModelServiceRouter) -> None:
        self.router = router

    def get(self, path: str) -> HTTPResponse:
        return self.router.handle("GET", path)

    def post(self, path: str, json_body: dict[str, Any] | None = None) -> HTTPResponse:
        return self.router.handle("POST", path, body=json_body)


def main() -> int:
    router = ModelServiceRouter()
    client = InProcessTestClient(router)

    r_health = client.get("/health")
    r_ready_early = client.get("/ready")
    r_pred_early = client.post("/predict", {"request_id": "req-0", "features": [1.0, 2.0, 0.5, 0.1]})
    print("Pre-load  /health :", r_health.status_code, r_health.body)
    print("Pre-load  /ready  :", r_ready_early.status_code, r_ready_early.body)
    print("Pre-load  /predict:", r_pred_early.status_code, r_pred_early.body)

    router.load_model(LinearRiskModel())
    r_ready_ok = client.get("/ready")
    r_pred_ok = client.post("/predict", {"request_id": "req-1", "features": [1.2, 2.0, 0.4, 0.2]})
    r_pred_bad = client.post("/predict", {"request_id": "", "features": [1.0, float("nan"), 0.4]})
    print("\nPost-load /ready  :", r_ready_ok.status_code, r_ready_ok.body)
    print("Post-load /predict (valid)  :", r_pred_ok.status_code, json.dumps(r_pred_ok.body))
    print("Post-load /predict (invalid):", r_pred_bad.status_code, r_pred_bad.body)

    assert r_health.status_code == 200
    assert r_ready_early.status_code == 503
    assert r_pred_early.status_code == 503
    assert r_ready_ok.status_code == 200
    assert r_pred_ok.status_code == 200 and r_pred_ok.body["label"] == "high_risk"
    assert r_pred_bad.status_code == 422 and len(r_pred_bad.body["detail"]) == 2
    print("\nAll REST serving & schema validation checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
