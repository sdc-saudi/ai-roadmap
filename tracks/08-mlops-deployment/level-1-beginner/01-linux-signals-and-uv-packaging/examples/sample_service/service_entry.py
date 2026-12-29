"""Minimal reference entrypoint bundled with sample_service for SHA-256 lock verification."""

from __future__ import annotations

SERVICE_NAME = "sdc-risk-inference-service"
SERVICE_VERSION = "1.2.0"


def health_payload() -> dict[str, str]:
    """Return a deterministic liveness payload."""
    return {"service": SERVICE_NAME, "version": SERVICE_VERSION, "status": "ok"}
