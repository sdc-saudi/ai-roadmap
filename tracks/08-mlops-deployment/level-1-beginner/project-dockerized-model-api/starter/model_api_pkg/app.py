"""FastAPI + ONNX Runtime + Pandera + Prometheus application factory & container bundle auditor."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
import pandera.pandas as pa
import yaml
from fastapi import FastAPI, HTTPException, Response, status
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from .contracts import NUMERIC_FEATURES, validate_inference_dataframe
from .schemas import (
    ArtifactManifest,
    ContainerAuditReport,
    HealthResponse,
    PredictionItem,
    PredictRequest,
    PredictResponse,
    ReadinessResponse,
)
from .training import compute_sha256

SECRET_ASSIGN_RE = re.compile(
    r"\b(?:API_KEY|SECRET|SECRET_KEY|PASSWORD|ACCESS_TOKEN|AUTH_TOKEN|PRIVATE_KEY)\s*=\s*\S+",
    re.IGNORECASE,
)
FAKE_HEALTHCHECK_RE = re.compile(
    r"print\(\s*['\"]ok['\"]\s*\)|\bCMD\s+(?:\[\s*\"?true\"?\s*\]|true\b|exit\s+0\b)",
    re.IGNORECASE,
)
REAL_HTTP_HEALTHCHECK_RE = re.compile(
    r"(?:urllib\.request\.urlopen|curl\s+-f|wget\s+-qO-).*http://(?:127\.0\.0\.1|localhost):\d+/readyz",
    re.IGNORECASE,
)


def _run_ort_inference(
    session: ort.InferenceSession,
    features_df: pd.DataFrame,
) -> list[PredictionItem]:
    """CPU-bound ONNX Runtime execution run off the event loop via `asyncio.to_thread`."""
    feed = {
        col: features_df[col].to_numpy(dtype=np.float32).reshape(-1, 1)
        for col in NUMERIC_FEATURES
    }
    raw_labels, raw_probs = session.run(None, feed)
    labels = np.asarray(raw_labels, dtype=np.int64)
    probs = np.asarray(raw_probs, dtype=np.float32)

    items: list[PredictionItem] = []
    for i in range(len(features_df)):
        prob = round(float(probs[i, 1]), 6)
        tier = "high" if prob >= 0.70 else ("medium" if prob >= 0.35 else "low")
        items.append(
            PredictionItem(
                label=int(labels[i]),
                risk_probability=prob,
                risk_tier=tier,
            )
        )
    return items


def create_model_api_app(manifest_path: Path | str | None) -> FastAPI:
    """Create the production capstone FastAPI service with SHA-256 verification and isolated metrics."""
    registry = CollectorRegistry()
    requests_counter = Counter(
        "capstone_api_requests_total",
        "Total HTTP requests served by the Dockerized Model API.",
        labelnames=("endpoint", "status"),
        registry=registry,
    )
    latency_histogram = Histogram(
        "capstone_api_inference_seconds",
        "ONNX inference latency in seconds for /v1/predict.",
        labelnames=("endpoint",),
        registry=registry,
    )
    ready_gauge = Gauge(
        "capstone_model_ready",
        "1 when the ONNX artifact passed SHA-256 check and warm-up, else 0.",
        registry=registry,
    )
    ready_gauge.set(0)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.ready = False
        app.state.warmed_up = False
        app.state.session = None
        app.state.manifest = None
        app.state.load_error = None

        if manifest_path is None:
            app.state.load_error = "MODEL_MANIFEST_PATH is not configured."
            ready_gauge.set(0)
            yield
            return

        mpath = Path(manifest_path)
        try:
            if not mpath.is_file():
                raise FileNotFoundError(f"Manifest file not found: {mpath}")
            manifest = ArtifactManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
            onnx_path = mpath.parent / manifest.onnx_filename
            if not onnx_path.is_file():
                raise FileNotFoundError(f"ONNX artifact not found: {onnx_path}")
            actual_sha = compute_sha256(onnx_path)
            if actual_sha != manifest.sha256:
                raise ValueError(
                    f"SHA-256 tamper detected for {manifest.onnx_filename}: "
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
            warmup_feed = {
                col: np.zeros((1, 1), dtype=np.float32) for col in manifest.numeric_features
            }
            await asyncio.to_thread(session.run, None, warmup_feed)

            app.state.manifest = manifest
            app.state.session = session
            app.state.warmed_up = True
            app.state.ready = True
            ready_gauge.set(1)
        except Exception as exc:
            app.state.load_error = f"{type(exc).__name__}: {exc}"
            app.state.ready = False
            ready_gauge.set(0)

        try:
            yield
        finally:
            app.state.ready = False
            app.state.session = None
            ready_gauge.set(0)

    app = FastAPI(
        title="SDC Dockerized Credit-Risk ONNX API",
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
                detail=getattr(app.state, "load_error", None) or "Model not ready",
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

        rows_df = pd.DataFrame([row.model_dump() for row in payload.instances])
        try:
            validated_df = validate_inference_dataframe(rows_df)
        except (pa.errors.SchemaError, pa.errors.SchemaErrors) as exc:
            requests_counter.labels(endpoint="/v1/predict", status="422").inc()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Pandera data contract violation: {exc}",
            ) from exc

        t0 = time.perf_counter()
        predictions = await asyncio.to_thread(_run_ort_inference, app.state.session, validated_df)
        elapsed_s = time.perf_counter() - t0
        latency_histogram.labels(endpoint="/v1/predict").observe(elapsed_s)
        requests_counter.labels(endpoint="/v1/predict", status="200").inc()

        return PredictResponse(
            request_id=payload.request_id,
            model_version=app.state.manifest.model_version,
            batch_size=len(predictions),
            predictions=predictions,
            inference_latency_ms=round(elapsed_s * 1000.0, 3),
        )

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(content=generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app


def _logical_dockerfile_lines(dockerfile_text: str) -> list[str]:
    instructions: list[str] = []
    buf = ""
    for raw in dockerfile_text.splitlines():
        stripped = raw.strip()
        if not buf and (not stripped or stripped.startswith("#")):
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1].rstrip() + " "
        else:
            buf += stripped
            if buf.strip():
                instructions.append(" ".join(buf.split()))
            buf = ""
    if buf.strip():
        instructions.append(" ".join(buf.split()))
    return instructions


def audit_dockerfile(dockerfile_text: str) -> list[str]:
    """Verify multi-stage uv build, glibc slim runtime, non-root UID, exec CMD, and real /readyz probe."""
    issues: list[str] = []
    instructions = _logical_dockerfile_lines(dockerfile_text)
    from_lines = [ins for ins in instructions if ins.upper().startswith("FROM ")]

    if len(from_lines) < 2 or not any(
        ins.upper().startswith("COPY ") and "--from=" in ins.lower() for ins in instructions
    ):
        issues.append("Dockerfile must use a multi-stage build with COPY --from=builder.")
    for fl in from_lines:
        img = fl.split()[1] if len(fl.split()) > 1 else ""
        if ":latest" in img.lower() or ":" not in img:
            issues.append(f"Base image tag must be pinned explicitly: {img}")
    if not any("uv" in fl.lower() for fl in from_lines):
        issues.append("Builder stage must use an official uv base image.")
    if from_lines and ("-alpine" in from_lines[-1].lower() or "-slim" not in from_lines[-1].lower()):
        issues.append("Runtime stage must use a glibc -slim image (not -alpine or full image).")
    if "requirements.txt" in dockerfile_text:
        issues.append("Dockerfile must not depend on legacy requirements.txt; use pyproject.toml + uv.")

    user_lines = [ins for ins in instructions if ins.upper().startswith("USER ")]
    if not user_lines or user_lines[-1].split()[1].lower() in {"root", "0", "0:0"}:
        issues.append("Dockerfile must run as a non-root USER (e.g. 10001:10001).")

    cmd_lines = [ins for ins in instructions if ins.upper().startswith("CMD ")]
    if not cmd_lines:
        issues.append("Dockerfile must specify CMD.")
    else:
        cmd_body = cmd_lines[-1][3:].strip()
        try:
            parsed_cmd = json.loads(cmd_body)
            is_uvicorn_exec = isinstance(parsed_cmd, list) and len(parsed_cmd) >= 2 and parsed_cmd[0] == "uvicorn"
        except json.JSONDecodeError:
            is_uvicorn_exec = False
        if not is_uvicorn_exec:
            issues.append('CMD must use JSON exec form invoking uvicorn (e.g. CMD ["uvicorn", ...]).')

    hc_lines = [ins for ins in instructions if ins.upper().startswith("HEALTHCHECK ")]
    if not hc_lines:
        issues.append("Dockerfile must define HEALTHCHECK probing /readyz.")
    elif FAKE_HEALTHCHECK_RE.search(hc_lines[-1]) or not REAL_HTTP_HEALTHCHECK_RE.search(hc_lines[-1]):
        issues.append("HEALTHCHECK must execute a real HTTP probe against /readyz (no fake print('ok')).")

    for ins in instructions:
        if ins.upper().startswith(("ENV ", "ARG ")) and SECRET_ASSIGN_RE.search(ins):
            issues.append(f"Hardcoded secret found in Dockerfile: {ins}")

    return issues


def audit_dockerignore(ignore_text: str) -> list[str]:
    """Verify .dockerignore excludes version control, venv, bytecode, and local secrets."""
    entries = {ln.strip() for ln in ignore_text.splitlines() if ln.strip() and not ln.strip().startswith("#")}
    issues: list[str] = []
    for req in (".git", ".venv", "__pycache__", ".env"):
        if req not in entries:
            issues.append(f"Missing required .dockerignore entry: {req}")
    if not any(pat in entries for pat in ("*.pyc", "*.py[cod]")):
        issues.append("Missing bytecode exclusion (*.py[cod] or *.pyc) in .dockerignore.")
    return issues


def audit_compose_yaml(compose_text: str) -> list[str]:
    """Parse compose.yaml via PyYAML and check service, build, healthcheck, and hardening fields."""
    issues: list[str] = []
    parsed: Any = yaml.safe_load(compose_text)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("services"), dict):
        return ["compose.yaml must be a valid mapping containing a 'services' section."]

    services = parsed["services"]
    svc = services.get("model-api")
    if not isinstance(svc, dict):
        return ["compose.yaml must define a 'model-api' service."]

    if "build" not in svc:
        issues.append("model-api service must configure 'build'.")
    if not svc.get("ports"):
        issues.append("model-api service must expose port 8000.")
    hc = svc.get("healthcheck")
    if not isinstance(hc, dict) or not hc.get("test"):
        issues.append("model-api service must define a healthcheck probing /readyz.")
    else:
        test_str = " ".join(str(x) for x in hc["test"]) if isinstance(hc["test"], list) else str(hc["test"])
        if "/readyz" not in test_str or "print('ok')" in test_str.lower():
            issues.append("compose.yaml healthcheck must probe /readyz (no fake print('ok')).")
    if svc.get("read_only") is not True:
        issues.append("model-api service should set read_only: true for immutable runtime filesystem.")
    return issues


def audit_container_bundle(starter_dir: Path | str) -> ContainerAuditReport:
    """Audit starter/Dockerfile, starter/.dockerignore, and starter/compose.yaml together."""
    root = Path(starter_dir)
    df_issues = audit_dockerfile((root / "Dockerfile").read_text(encoding="utf-8"))
    ignore_issues = audit_dockerignore((root / ".dockerignore").read_text(encoding="utf-8"))
    compose_issues = audit_compose_yaml((root / "compose.yaml").read_text(encoding="utf-8"))
    return ContainerAuditReport(
        dockerfile_issues=df_issues,
        dockerignore_issues=ignore_issues,
        compose_issues=compose_issues,
        ok=(len(df_issues) == 0 and len(ignore_issues) == 0 and len(compose_issues) == 0),
    )
