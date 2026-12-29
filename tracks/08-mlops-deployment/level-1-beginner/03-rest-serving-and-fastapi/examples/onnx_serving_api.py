#!/usr/bin/env python3
"""Station 03: Production REST ML Serving with FastAPI, Pydantic v2, ONNX Runtime & Prometheus.

Demonstrates Track 08's canonical CPU-safe ML serving stack:
1. Deterministic scikit-learn Pipeline (StandardScaler + LogisticRegression) trained on synthetic risk features.
2. Real ONNX export via `skl2onnx.convert_sklearn` (zipmap=False) + SHA-256 artifact metadata manifest.
3. Numerical parity verification between scikit-learn `predict_proba` and `onnxruntime.InferenceSession` (atol=1e-5).
4. FastAPI `lifespan` startup with SHA-256 integrity verification and warm-up inference.
5. Separate `/healthz` (liveness) and `/readyz` (readiness returning 503 when model is missing or tampered).
6. Batched `POST /v1/predict` with strict Pydantic v2 (`extra="forbid"`, finite float validation) running
   CPU-bound ONNX Runtime off the async event loop via `asyncio.to_thread`.
7. Isolated per-app `prometheus_client.CollectorRegistry` exposing `/metrics` (100% parallel-test safe).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import tempfile
import time
import warnings
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=".*enable_iterative_imputer.*", category=UserWarning)
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

FEATURE_NAMES: tuple[str, ...] = (
    "amount_zscore",
    "velocity_1h",
    "device_risk_score",
    "account_age_norm",
)
NUM_FEATURES = len(FEATURE_NAMES)


class ArtifactManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_version: str
    onnx_filename: str
    sha256: str
    feature_names: list[str]
    num_features: int
    opset_version: int
    training_seed: int
    eval_accuracy: float


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instances: list[list[float]] = Field(..., min_length=1, max_length=256)

    @field_validator("instances")
    @classmethod
    def validate_feature_matrix(cls, rows: list[list[float]]) -> list[list[float]]:
        for idx, row in enumerate(rows):
            if len(row) != NUM_FEATURES:
                raise ValueError(f"Row {idx} must have exactly {NUM_FEATURES} features, got {len(row)}")
            for col, val in enumerate(row):
                if not math.isfinite(val):
                    raise ValueError(f"Row {idx} feature {col} must be finite (no NaN/Inf)")
        return rows


class PredictionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: int
    risk_probability: float


class PredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_version: str
    batch_size: int
    predictions: list[PredictionItem]
    inference_latency_ms: float


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str


class ReadinessResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    model_version: str
    artifact_sha256_prefix: str
    warmed_up: bool


@dataclass
class ParityReport:
    max_abs_diff: float
    allclose: bool
    label_agreement: float
    samples_checked: int


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of an artifact file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_synthetic_risk_dataset(
    n_samples: int = 400, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic float32 tabular fraud/risk binary classification dataset."""
    rng = np.random.default_rng(seed)
    x = rng.normal(loc=0.0, scale=1.0, size=(n_samples, NUM_FEATURES)).astype(np.float32)
    weights = np.array([1.45, 1.15, 1.85, -1.20], dtype=np.float32)
    logits = x @ weights - 0.15 + rng.normal(0.0, 0.35, size=n_samples).astype(np.float32)
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (probs >= 0.5).astype(np.int64)
    return x, y


def train_and_export_onnx_artifact(
    artifact_dir: Path | str,
    *,
    model_version: str = "risk-logreg-v1.0.0",
    seed: int = 42,
    opset_version: int = 17,
) -> tuple[Pipeline, Path, ArtifactManifest]:
    """Train a deterministic scikit-learn Pipeline, export it to ONNX, and write a SHA-256 manifest."""
    out_dir = Path(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x_all, y_all = generate_synthetic_risk_dataset(n_samples=480, seed=seed)
    x_train, y_train = x_all[:384], y_all[:384]
    x_eval, y_eval = x_all[384:], y_all[384:]

    clf = LogisticRegression(random_state=seed, max_iter=300)
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", clf),
        ]
    )
    pipeline.fit(x_train, y_train)
    eval_acc = float(np.mean(pipeline.predict(x_eval) == y_eval))

    initial_types = [("float_input", FloatTensorType([None, NUM_FEATURES]))]
    onnx_model = convert_sklearn(
        pipeline,
        initial_types=initial_types,
        target_opset=opset_version,
        options={id(clf): {"zipmap": False}},
    )

    onnx_filename = "risk_classifier.onnx"
    onnx_path = out_dir / onnx_filename
    onnx_path.write_bytes(onnx_model.SerializeToString())

    sha256_hex = compute_sha256(onnx_path)
    manifest = ArtifactManifest(
        model_version=model_version,
        onnx_filename=onnx_filename,
        sha256=sha256_hex,
        feature_names=list(FEATURE_NAMES),
        num_features=NUM_FEATURES,
        opset_version=opset_version,
        training_seed=seed,
        eval_accuracy=round(eval_acc, 4),
    )
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return pipeline, manifest_path, manifest


def verify_sklearn_onnx_parity(
    pipeline: Pipeline,
    onnx_path: Path | str,
    x_eval: np.ndarray,
    *,
    atol: float = 1e-5,
) -> ParityReport:
    """Prove numerical parity between scikit-learn `predict_proba` and ONNX Runtime probabilities."""
    x_f32 = np.asarray(x_eval, dtype=np.float32)
    sk_probs = pipeline.predict_proba(x_f32).astype(np.float32)
    sk_labels = pipeline.predict(x_f32).astype(np.int64)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_labels, ort_probs = session.run(None, {input_name: x_f32})
    ort_probs_arr = np.asarray(ort_probs, dtype=np.float32)
    ort_labels_arr = np.asarray(ort_labels, dtype=np.int64)

    max_diff = float(np.max(np.abs(sk_probs - ort_probs_arr)))
    allclose = bool(np.allclose(sk_probs, ort_probs_arr, atol=atol, rtol=1e-4))
    label_agreement = float(np.mean(sk_labels == ort_labels_arr))
    return ParityReport(
        max_abs_diff=max_diff,
        allclose=allclose,
        label_agreement=label_agreement,
        samples_checked=int(x_f32.shape[0]),
    )


def _run_ort_batch(
    session: ort.InferenceSession,
    input_name: str,
    batch_rows: list[list[float]],
) -> list[PredictionItem]:
    """Synchronous CPU-bound ONNX Runtime inference executed via `asyncio.to_thread`."""
    arr = np.asarray(batch_rows, dtype=np.float32)
    raw_labels, raw_probs = session.run(None, {input_name: arr})
    probs = np.asarray(raw_probs, dtype=np.float32)
    labels = np.asarray(raw_labels, dtype=np.int64)
    return [
        PredictionItem(
            label=int(labels[i]),
            risk_probability=round(float(probs[i, 1]), 6),
        )
        for i in range(len(batch_rows))
    ]


def create_serving_app(manifest_path: Path | str | None) -> FastAPI:
    """Create a production FastAPI app with lifespan SHA-256 verification, warm-up, and Prometheus metrics."""
    registry = CollectorRegistry()
    requests_counter = Counter(
        "ml_inference_requests_total",
        "Total HTTP requests handled by the ML serving API.",
        labelnames=("endpoint", "status"),
        registry=registry,
    )
    latency_histogram = Histogram(
        "ml_inference_latency_seconds",
        "End-to-end ONNX inference latency in seconds.",
        labelnames=("endpoint",),
        registry=registry,
    )
    model_ready_gauge = Gauge(
        "ml_model_ready",
        "1 when the ONNX model passed SHA-256 verification and warm-up, else 0.",
        registry=registry,
    )
    model_ready_gauge.set(0)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.ready = False
        app.state.warmed_up = False
        app.state.session = None
        app.state.input_name = None
        app.state.manifest = None
        app.state.load_error = None

        if manifest_path is None:
            app.state.load_error = "No model manifest configured."
            model_ready_gauge.set(0)
            yield
            return

        mpath = Path(manifest_path)
        try:
            if not mpath.is_file():
                raise FileNotFoundError(f"Manifest not found: {mpath}")
            manifest = ArtifactManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
            onnx_path = mpath.parent / manifest.onnx_filename
            if not onnx_path.is_file():
                raise FileNotFoundError(f"ONNX artifact not found: {onnx_path}")
            actual_sha = compute_sha256(onnx_path)
            if actual_sha != manifest.sha256:
                raise ValueError(
                    f"SHA-256 mismatch for {manifest.onnx_filename}: "
                    f"expected {manifest.sha256[:12]}, got {actual_sha[:12]}"
                )

            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 1
            sess_opts.inter_op_num_threads = 1
            session = ort.InferenceSession(
                str(onnx_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            input_name = session.get_inputs()[0].name

            # Deterministic warm-up inference before marking readiness=True
            warmup_batch = np.zeros((1, manifest.num_features), dtype=np.float32)
            await asyncio.to_thread(session.run, None, {input_name: warmup_batch})

            app.state.manifest = manifest
            app.state.session = session
            app.state.input_name = input_name
            app.state.warmed_up = True
            app.state.ready = True
            model_ready_gauge.set(1)
        except Exception as exc:
            app.state.load_error = f"{type(exc).__name__}: {exc}"
            app.state.ready = False
            model_ready_gauge.set(0)

        try:
            yield
        finally:
            app.state.ready = False
            app.state.session = None
            model_ready_gauge.set(0)

    app = FastAPI(
        title="SDC Risk ONNX Serving API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.prometheus_registry = registry

    @app.get("/healthz", response_model=HealthResponse)
    async def healthz() -> HealthResponse:
        requests_counter.labels(endpoint="/healthz", status="200").inc()
        return HealthResponse(status="alive")

    @app.get("/readyz", response_model=ReadinessResponse)
    async def readyz() -> ReadinessResponse:
        if not getattr(app.state, "ready", False) or app.state.manifest is None:
            requests_counter.labels(endpoint="/readyz", status="503").inc()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=getattr(app.state, "load_error", None) or "Model not loaded",
            )
        manifest: ArtifactManifest = app.state.manifest
        requests_counter.labels(endpoint="/readyz", status="200").inc()
        return ReadinessResponse(
            status="ready",
            model_version=manifest.model_version,
            artifact_sha256_prefix=manifest.sha256[:12],
            warmed_up=bool(app.state.warmed_up),
        )

    @app.post("/v1/predict", response_model=PredictResponse)
    async def predict(payload: PredictRequest) -> PredictResponse:
        if not getattr(app.state, "ready", False) or app.state.session is None or app.state.manifest is None:
            requests_counter.labels(endpoint="/v1/predict", status="503").inc()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=getattr(app.state, "load_error", None) or "Model not ready",
            )
        t0 = time.perf_counter()
        predictions = await asyncio.to_thread(
            _run_ort_batch,
            app.state.session,
            app.state.input_name,
            payload.instances,
        )
        elapsed_s = time.perf_counter() - t0
        latency_histogram.labels(endpoint="/v1/predict").observe(elapsed_s)
        requests_counter.labels(endpoint="/v1/predict", status="200").inc()
        return PredictResponse(
            model_version=app.state.manifest.model_version,
            batch_size=len(predictions),
            predictions=predictions,
            inference_latency_ms=round(elapsed_s * 1000.0, 3),
        )

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(content=generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app


async def run_inprocess_smoke_check(app: FastAPI) -> dict[str, Any]:
    """Exercise `/healthz`, `/readyz`, `/v1/predict`, and `/metrics` in-process via `httpx.ASGITransport`."""
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            health = await client.get("/healthz")
            ready = await client.get("/readyz")
            pred = await client.post(
                "/v1/predict",
                json={"instances": [[2.2, 1.8, 2.0, -1.5], [-1.8, -1.4, -1.9, 1.6]]},
            )
            prom = await client.get("/metrics")
            return {
                "health_status": health.status_code,
                "ready_status": ready.status_code,
                "ready_body": ready.json(),
                "predict_status": pred.status_code,
                "predict_body": pred.json(),
                "metrics_status": prom.status_code,
                "metrics_has_counter": "ml_inference_requests_total" in prom.text,
            }


def main() -> int:
    """Train, export to ONNX, verify numerical parity, and run an in-process FastAPI smoke test."""
    with tempfile.TemporaryDirectory(prefix="sdc_t08_s03_") as tmp:
        artifact_dir = Path(tmp) / "artifacts"
        pipeline, manifest_path, manifest = train_and_export_onnx_artifact(artifact_dir)
        x_eval, _ = generate_synthetic_risk_dataset(n_samples=64, seed=99)
        parity = verify_sklearn_onnx_parity(pipeline, artifact_dir / manifest.onnx_filename, x_eval)

        app = create_serving_app(manifest_path)
        smoke = asyncio.run(run_inprocess_smoke_check(app))

        print(f"Model version      : {manifest.model_version} (eval_acc={manifest.eval_accuracy})")
        print(f"ONNX SHA-256       : {manifest.sha256[:16]}...")
        print(f"Sklearn/ORT parity : allclose={parity.allclose} (max_diff={parity.max_abs_diff:.2e}, agree={parity.label_agreement:.2%})")
        print(f"HTTP /healthz      : {smoke['health_status']} | /readyz: {smoke['ready_status']} | /v1/predict: {smoke['predict_status']}")
        print(f"Predictions        : {json.dumps(smoke['predict_body']['predictions'])}")
        print(f"Prometheus /metrics: {smoke['metrics_status']} (counter_present={smoke['metrics_has_counter']})")

        assert parity.allclose and parity.label_agreement == 1.0
        assert smoke["health_status"] == 200
        assert smoke["ready_status"] == 200
        assert smoke["predict_status"] == 200
        assert smoke["metrics_has_counter"] is True
    print("All Station 03 FastAPI + ONNX Runtime + Prometheus checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
