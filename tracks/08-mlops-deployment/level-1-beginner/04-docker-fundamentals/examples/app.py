"""Minimal runnable FastAPI companion service packaged by Station 04's multi-stage uv Dockerfile."""

from __future__ import annotations

import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

MODEL_WEIGHTS: tuple[float, float, float, float] = (0.95, 0.72, 1.15, -0.68)
MODEL_BIAS = -0.10
MODEL_VERSION = "container-risk-v1.0.0"


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: list[float] = Field(..., min_length=4, max_length=4)

    @field_validator("features")
    @classmethod
    def check_finite(cls, values: list[float]) -> list[float]:
        for idx, val in enumerate(values):
            if not math.isfinite(val):
                raise ValueError(f"Feature {idx} must be finite")
        return values


class PredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_version: str
    label: int
    risk_probability: float


def create_app(*, ready: bool = True) -> FastAPI:
    """Create the containerized FastAPI serving app with explicit `/healthz` and `/readyz` probes."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.ready = ready
        application.state.model_version = MODEL_VERSION
        yield
        application.state.ready = False

    application = FastAPI(title="SDC Containerized Risk API", version="1.0.0", lifespan=lifespan)

    @application.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "alive"}

    @application.get("/readyz")
    async def readyz() -> dict[str, str]:
        if not getattr(application.state, "ready", False):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model weights not initialized",
            )
        return {"status": "ready", "model_version": application.state.model_version}

    @application.post("/v1/predict", response_model=PredictResponse)
    async def predict(payload: PredictRequest) -> PredictResponse:
        if not getattr(application.state, "ready", False):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model weights not initialized",
            )
        z = sum(w * x for w, x in zip(MODEL_WEIGHTS, payload.features, strict=True)) + MODEL_BIAS
        prob = 1.0 / (1.0 + math.exp(-z))
        return PredictResponse(
            model_version=application.state.model_version,
            label=1 if prob >= 0.5 else 0,
            risk_probability=round(prob, 6),
        )

    return application


app = create_app(ready=True)
