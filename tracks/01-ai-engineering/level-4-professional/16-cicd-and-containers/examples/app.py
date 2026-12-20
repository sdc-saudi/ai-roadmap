#!/usr/bin/env python3
"""Station 16 Container Entrypoint: Runnable FastAPI AI service with /health, /ready, and /v1/infer."""

from __future__ import annotations

import hashlib
import os
import time
from typing import Literal

from fastapi import FastAPI, HTTPException, Response, status
from pydantic import BaseModel, ConfigDict, Field

SERVICE_NAME = "sdc-ai-eval-service"
SERVICE_VERSION = "1.0.0"
PROMPT_VERSION = os.getenv("SDC_PROMPT_VERSION", "prompt-v2.4")


class InferRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=4000)
    tenant_id: str = Field(default="default", min_length=1, max_length=64)
    max_tokens: int = Field(default=128, ge=1, le=2048)


class InferResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service: str
    prompt_version: str
    tenant_id: str
    answer: str
    citations: list[str]
    request_hash: str
    latency_ms: float
    mode: Literal["LOCAL_DETERMINISTIC"]


def create_service_app(*, ready: bool = True, prompt_version: str = PROMPT_VERSION) -> FastAPI:
    """Create the containerized FastAPI application for liveness, readiness, and inference."""
    application = FastAPI(title="SDC Containerized AI Service", version=SERVICE_VERSION)
    application.state.ready = ready
    application.state.prompt_version = prompt_version

    @application.get("/health")
    async def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": SERVICE_NAME,
            "version": SERVICE_VERSION,
            "prompt_version": application.state.prompt_version,
        }

    @application.get("/ready")
    async def readiness() -> dict[str, str | bool]:
        if not application.state.ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Service dependencies or prompt bundle not yet ready.",
            )
        return {
            "ready": True,
            "service": SERVICE_NAME,
            "prompt_version": application.state.prompt_version,
        }

    @application.post("/v1/infer", response_model=InferResponse)
    async def infer(payload: InferRequest, response: Response) -> InferResponse:
        if not application.state.ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Service is not ready to accept inference traffic.",
            )
        t0 = time.perf_counter()
        digest = hashlib.sha256(f"{payload.tenant_id}:{payload.query}".encode()).hexdigest()[:12]
        answer = (
            f"[{application.state.prompt_version}] Grounded response for tenant '{payload.tenant_id}': "
            f"{payload.query.strip()[:160]}"
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        response.headers["X-Prompt-Version"] = application.state.prompt_version
        return InferResponse(
            service=SERVICE_NAME,
            prompt_version=application.state.prompt_version,
            tenant_id=payload.tenant_id,
            answer=answer,
            citations=["doc:sdc-ci-policy-v1#sec-2"],
            request_hash=digest,
            latency_ms=elapsed_ms,
            mode="LOCAL_DETERMINISTIC",
        )

    return application


app = create_service_app()
