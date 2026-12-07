#!/usr/bin/env python3
"""Starter capstone for Level 1: Dockerized Model API (env, SHA-256 artifact, REST router, Dockerfile audit)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SECRET_RE = re.compile(r"(API_KEY|SECRET|PASSWORD|TOKEN)\s*=\s*\S+", re.IGNORECASE)


@dataclass(frozen=True)
class ModelArtifact:
    version: str
    weights: tuple[float, float, float, float]
    bias: float

    def canonical_sha256(self) -> str:
        payload = json.dumps(
            {"version": self.version, "weights": list(self.weights), "bias": self.bias},
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def predict(self, features: tuple[float, float, float, float]) -> dict[str, Any]:
        z = sum(w * x for w, x in zip(self.weights, features)) + self.bias
        score = round(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z)))), 4)
        return {"model_version": self.version, "risk_score": score, "label": "high" if score >= 0.5 else "low"}


class ModelAPIService:
    """In-memory REST serving router with readiness gate and schema validation."""

    def __init__(self, expected_sha256: str) -> None:
        self.expected_sha256 = expected_sha256
        self.artifact: ModelArtifact | None = None

    def load_artifact(self, artifact: ModelArtifact) -> None:
        actual = artifact.canonical_sha256()
        if actual != self.expected_sha256:
            raise ValueError(f"Model checksum mismatch: expected {self.expected_sha256[:12]}, got {actual[:12]}")
        self.artifact = artifact

    def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        if method == "GET" and path == "/health":
            return 200, {"status": "alive"}
        if method == "GET" and path == "/ready":
            if self.artifact is None:
                return 503, {"status": "not_ready", "reason": "artifact_not_loaded"}
            return 200, {"status": "ready", "version": self.artifact.version}
        if method == "POST" and path == "/predict":
            if self.artifact is None:
                return 503, {"detail": "Service not ready"}
            payload = body or {}
            req_id = payload.get("request_id")
            feats = payload.get("features")
            if not isinstance(req_id, str) or not req_id.strip():
                return 422, {"detail": "request_id must be a non-empty string"}
            if not isinstance(feats, list) or len(feats) != 4:
                return 422, {"detail": "features must be a list of 4 finite floats"}
            clean: list[float] = []
            for val in feats:
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    return 422, {"detail": f"Invalid numeric feature: {val!r}"}
                clean.append(float(val))
            out = self.artifact.predict((clean[0], clean[1], clean[2], clean[3]))
            out["request_id"] = req_id.strip()
            return 200, out
        return 404, {"detail": "Not found"}


def audit_dockerfile(dockerfile_text: str) -> list[str]:
    issues: list[str] = []
    lines = [ln.strip() for ln in dockerfile_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    froms = [ln for ln in lines if ln.upper().startswith("FROM ")]
    if not froms or any(":latest" in ln.lower() or ":" not in ln.split()[1] for ln in froms):
        issues.append("Base image tag must be pinned.")
    if not (any(" AS " in ln.upper() for ln in froms) and any("--from=" in ln.lower() for ln in lines)):
        issues.append("Multi-stage build required.")
    if not any(ln.upper().startswith("USER ") and "root" not in ln.lower() for ln in lines):
        issues.append("Non-root USER required.")
    if not any(ln.upper().startswith("HEALTHCHECK ") for ln in lines):
        issues.append("HEALTHCHECK required.")
    if any(SECRET_RE.search(ln) for ln in lines):
        issues.append("Hardcoded secret detected.")
    return issues


def main() -> int:
    artifact = ModelArtifact(version="v1.0.0", weights=(0.45, 0.90, 0.25, -0.10), bias=-1.2)
    digest = artifact.canonical_sha256()

    service = ModelAPIService(expected_sha256=digest)
    assert service.request("GET", "/health")[0] == 200
    assert service.request("GET", "/ready")[0] == 503

    service.load_artifact(artifact)
    assert service.request("GET", "/ready")[0] == 200

    # Valid + Invalid schema + Behavioral directional check
    c_ok, b_ok = service.request("POST", "/predict", {"request_id": "cap-01", "features": [1.0, 2.0, 0.5, 0.0]})
    c_bad, _ = service.request("POST", "/predict", {"request_id": "cap-02", "features": [1.0, float("nan"), 0.5, 0.0]})
    _, low = service.request("POST", "/predict", {"request_id": "dir-1", "features": [0.5, 0.2, 0.2, 0.0]})
    _, high = service.request("POST", "/predict", {"request_id": "dir-2", "features": [0.5, 2.5, 0.2, 0.0]})
    assert c_ok == 200 and b_ok["label"] == "high"
    assert c_bad == 422
    assert high["risk_score"] > low["risk_score"]

    df_path = Path(__file__).resolve().parent / "Dockerfile.reference"
    df_issues = audit_dockerfile(df_path.read_text(encoding="utf-8"))
    assert df_issues == [], f"Unexpected Dockerfile issues: {df_issues}"

    print("Artifact SHA-256 :", digest[:24])
    print("Predict Output   :", b_ok)
    print("Dockerfile Audit : PASSED (0 issues)")
    print("\nLevel 1 Capstone (Dockerized Model API) starter checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
