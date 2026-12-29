"""FastAPI dual-revision Canary & Shadow ONNX Router + Capstone Infra Auditor."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import onnxruntime as ort
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from .contracts import FEATURE_NAMES, validate_inference_frame
from .schemas import (
    CanaryStageSummary,
    InfraAuditSummary,
    PredictRequest,
    PredictResponse,
    RouterDeploymentReport,
)


@dataclass
class RouterRuntimeState:
    champion_version: str
    champion_sess: ort.InferenceSession
    challenger_version: str | None = None
    challenger_sess: ort.InferenceSession | None = None
    canary_weight_pct: int = 0
    shadow_enabled: bool = False
    ready: bool = True
    canary_fail_every_n: int = 0
    canary_call_counter: int = 0
    request_counter: int = 0
    shadow_divergences: list[float] = field(default_factory=list)


def _infer_single_prob(sess: ort.InferenceSession, df: pd.DataFrame) -> float:
    x = df[list(FEATURE_NAMES)].to_numpy(dtype=np.float32)
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: x})
    probs = np.asarray(outputs[1], dtype=np.float64)
    return float(probs[0, 1])


def create_canary_router_app(
    champion_onnx_path: Path,
    champion_version: str,
    challenger_onnx_path: Path | None = None,
    challenger_version: str | None = None,
    *,
    canary_weight_pct: int = 0,
    shadow_enabled: bool = False,
    canary_fail_every_n: int = 0,
    registry: CollectorRegistry | None = None,
) -> tuple[FastAPI, RouterRuntimeState, CollectorRegistry]:
    """Create a FastAPI dual-revision ONNX router with Canary, Shadow, and isolated Prometheus metrics."""
    reg = registry if registry is not None else CollectorRegistry()
    champ_sess = ort.InferenceSession(champion_onnx_path.read_bytes(), providers=["CPUExecutionProvider"])
    chal_sess = (
        ort.InferenceSession(challenger_onnx_path.read_bytes(), providers=["CPUExecutionProvider"])
        if challenger_onnx_path is not None
        else None
    )

    # Warm up champion session before marking ready
    warmup_df = pd.DataFrame(
        [{"debt_ratio": 0.4, "late_payments": 1.0, "income_norm": 2.0, "credit_utilization": 0.3}]
    )
    _infer_single_prob(champ_sess, warmup_df)

    state = RouterRuntimeState(
        champion_version=champion_version,
        champion_sess=champ_sess,
        challenger_version=challenger_version,
        challenger_sess=chal_sess,
        canary_weight_pct=canary_weight_pct,
        shadow_enabled=shadow_enabled,
        ready=True,
        canary_fail_every_n=canary_fail_every_n,
    )

    req_counter = Counter(
        "ml_cd_router_requests_total",
        "Total prediction requests served by alias and status",
        ["alias", "version", "status"],
        registry=reg,
    )
    latency_hist = Histogram(
        "ml_cd_router_latency_ms",
        "Prediction latency per alias in milliseconds",
        ["alias"],
        buckets=(0.2, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0),
        registry=reg,
    )
    canary_gauge = Gauge(
        "ml_cd_router_canary_weight_pct",
        "Current canary traffic percentage routed to @challenger",
        registry=reg,
    )
    canary_gauge.set(float(canary_weight_pct))

    app = FastAPI(title="ML CI/CD Progressive Delivery Router", version="2.0.0")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "alive", "champion_version": state.champion_version}

    @app.get("/readyz")
    async def readyz() -> dict[str, Any]:
        if not state.ready:
            raise HTTPException(status_code=503, detail="router not ready")
        return {
            "status": "ready",
            "champion_version": state.champion_version,
            "challenger_version": state.challenger_version,
            "canary_weight_pct": state.canary_weight_pct,
            "shadow_enabled": state.shadow_enabled,
        }

    @app.post("/v1/predict", response_model=PredictResponse)
    async def predict(payload: PredictRequest) -> PredictResponse:
        if not state.ready:
            raise HTTPException(status_code=503, detail="router not ready")

        df = validate_inference_frame(pd.DataFrame([payload.record.model_dump()]))
        t0 = time.perf_counter()

        # Deterministic modulo traffic splitting by canary_weight_pct
        slot = state.request_counter % 100
        state.request_counter += 1
        use_canary = (
            state.challenger_sess is not None
            and state.challenger_version is not None
            and slot < state.canary_weight_pct
        )

        if use_canary:
            alias = "challenger"
            version = str(state.challenger_version)
            state.canary_call_counter += 1
            if state.canary_fail_every_n > 0 and (state.canary_call_counter % state.canary_fail_every_n == 0):
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                req_counter.labels(alias=alias, version=version, status="500").inc()
                latency_hist.labels(alias=alias).observe(elapsed_ms)
                raise HTTPException(status_code=500, detail="challenger runtime failure")
            assert state.challenger_sess is not None
            prob = _infer_single_prob(state.challenger_sess, df)
            shadow_sent = False
        else:
            alias = "champion"
            version = state.champion_version
            prob = _infer_single_prob(state.champion_sess, df)
            shadow_sent = False
            if state.shadow_enabled and state.challenger_sess is not None:
                shadow_sent = True
                try:
                    shadow_prob = _infer_single_prob(state.challenger_sess, df)
                    state.shadow_divergences.append(abs(prob - shadow_prob))
                except Exception:
                    # Shadow faults never impact user-facing @champion response
                    pass

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        req_counter.labels(alias=alias, version=version, status="200").inc()
        latency_hist.labels(alias=alias).observe(elapsed_ms)
        canary_gauge.set(float(state.canary_weight_pct))

        return PredictResponse(
            request_id=payload.request_id,
            served_by_alias=alias,
            served_by_version=version,
            risk_probability=round(prob, 6),
            predicted_label=1 if prob >= 0.5 else 0,
            latency_ms=round(elapsed_ms, 4),
            shadow_dispatched=shadow_sent,
        )

    @app.get("/metrics")
    async def metrics() -> Response:
        canary_gauge.set(float(state.canary_weight_pct))
        return Response(content=generate_latest(reg), media_type=CONTENT_TYPE_LATEST)

    return app, state, reg


async def run_progressive_canary_rollout(
    app: FastAPI,
    state: RouterRuntimeState,
    sample_records: list[dict[str, float]],
    *,
    weights: tuple[int, ...] = (10, 50, 100),
    max_error_rate: float = 0.05,
    max_p95_ms: float = 25.0,
) -> RouterDeploymentReport:
    """Drive live ASGI Shadow + weighted Canary traffic through the FastAPI router with SLO auto-rollback."""
    stages: list[CanaryStageSummary] = []
    dropped = 0

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://ml-cd-router.internal",
    ) as client:
        ready_resp = await client.get("/readyz")
        if ready_resp.status_code != 200:
            return RouterDeploymentReport(
                active_alias="champion",
                active_version=state.champion_version,
                rolled_back=True,
                rollback_reason="router_not_ready",
                dropped_requests=0,
                stages=[],
            )

        # Stage 0: Shadow (Dark-Launch) with 0% user-facing canary traffic
        state.canary_weight_pct = 0
        state.shadow_enabled = True
        state.shadow_divergences.clear()
        shadow_batch = sample_records[: min(15, len(sample_records))]
        for idx, rec in enumerate(shadow_batch):
            resp = await client.post("/v1/predict", json={"request_id": f"shadow-{idx}", "record": rec})
            if resp.status_code != 200:
                dropped += 1
        max_div = max(state.shadow_divergences) if state.shadow_divergences else 0.0
        stages.append(
            CanaryStageSummary(
                stage_name="shadow",
                canary_weight_pct=0,
                total_requests=len(shadow_batch),
                canary_requests=0,
                canary_errors=0,
                canary_error_rate=0.0,
                canary_p95_ms=0.0,
                shadow_max_divergence=round(max_div, 6),
                passed_slo=True,
            )
        )

        # Weighted Canary stages
        state.shadow_enabled = False
        for pct in weights:
            state.canary_weight_pct = pct
            state.request_counter = 0
            canary_reqs = 0
            canary_errs = 0
            canary_lats: list[float] = []

            for idx, rec in enumerate(sample_records):
                t0 = time.perf_counter()
                resp = await client.post("/v1/predict", json={"request_id": f"c{pct}-{idx}", "record": rec})
                elapsed = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    body = resp.json()
                    if body["served_by_alias"] == "challenger":
                        canary_reqs += 1
                        canary_lats.append(elapsed)
                else:
                    canary_reqs += 1
                    canary_errs += 1
                    canary_lats.append(elapsed)

            err_rate = canary_errs / max(1, canary_reqs)
            p95 = float(np.percentile(canary_lats, 95)) if canary_lats else 0.0
            breach: str | None = None
            if err_rate > max_error_rate:
                breach = f"canary_error_rate_breach ({err_rate:.2%} > {max_error_rate:.2%})"
            elif p95 > max_p95_ms:
                breach = f"canary_p95_breach ({p95:.2f}ms > {max_p95_ms:.2f}ms)"

            stages.append(
                CanaryStageSummary(
                    stage_name=f"canary_{pct}pct",
                    canary_weight_pct=pct,
                    total_requests=len(sample_records),
                    canary_requests=canary_reqs,
                    canary_errors=canary_errs,
                    canary_error_rate=round(err_rate, 4),
                    canary_p95_ms=round(p95, 4),
                    shadow_max_divergence=round(max_div, 6),
                    passed_slo=breach is None,
                    breach_reason=breach,
                )
            )
            if breach is not None:
                # Auto-rollback traffic back to 0% canary (100% @champion)
                state.canary_weight_pct = 0
                return RouterDeploymentReport(
                    active_alias="champion",
                    active_version=state.champion_version,
                    rolled_back=True,
                    rollback_reason=breach,
                    dropped_requests=dropped,
                    stages=stages,
                )

    return RouterDeploymentReport(
        active_alias="challenger",
        active_version=str(state.challenger_version or state.champion_version),
        rolled_back=False,
        rollback_reason=None,
        dropped_requests=dropped,
        stages=stages,
    )


def audit_capstone_infra(starter_dir: Path) -> InfraAuditSummary:
    """Validate Dockerfile, .dockerignore, GitHub Actions ML CD YAML, and K8s Canary manifest."""
    issues: list[str] = []

    # 1. Dockerfile
    df_path = starter_dir / "Dockerfile"
    dockerfile_ok = False
    if not df_path.is_file():
        issues.append("Missing starter/Dockerfile")
    else:
        df_text = df_path.read_text(encoding="utf-8")
        checks = [
            (len(re.findall(r"(?m)^FROM\s+", df_text)) >= 2, "Dockerfile must be multi-stage (>= 2 FROM)"),
            ("ghcr.io/astral-sh/uv:" in df_text, "Dockerfile builder must use uv image"),
            ("USER 10001:10001" in df_text, "Dockerfile must switch to non-root USER 10001:10001"),
            ('CMD ["uvicorn",' in df_text, "Dockerfile must use JSON exec-form CMD for uvicorn"),
            ("urllib.request.urlopen('http://127.0.0.1:8000/readyz'" in df_text, "HEALTHCHECK must query HTTP /readyz"),
            ("print('ok')" not in df_text.lower(), "Dockerfile must not use fake print('ok') HEALTHCHECK"),
        ]
        for ok, msg in checks:
            if not ok:
                issues.append(msg)
        dockerfile_ok = all(ok for ok, _ in checks)

    # 2. .dockerignore
    di_path = starter_dir / ".dockerignore"
    dockerignore_ok = False
    if not di_path.is_file():
        issues.append("Missing starter/.dockerignore")
    else:
        di_text = di_path.read_text(encoding="utf-8")
        needed = (".venv", "__pycache__", ".git", "mlruns", "*.db")
        missing = [tok for tok in needed if tok not in di_text]
        if missing:
            issues.append(f".dockerignore missing entries: {missing}")
        dockerignore_ok = not missing

    # 3. GitHub Actions ML CD workflow (PyYAML)
    wf_path = starter_dir / "ml-cd.reference.yml"
    wf_ok = False
    if not wf_path.is_file():
        issues.append("Missing starter/ml-cd.reference.yml")
    else:
        wf_doc = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        wf_raw = wf_path.read_text(encoding="utf-8")
        on_section = wf_doc.get("on", wf_doc.get(True))
        jobs = wf_doc.get("jobs", {}) or {}
        wf_checks = [
            (isinstance(on_section, dict) and "pull_request" in on_section, "ml-cd workflow must trigger on pull_request"),
            (len(jobs) >= 4, "ml-cd workflow must define >= 4 chained jobs"),
            ("astral-sh/setup-uv" in wf_raw, "ml-cd workflow must use astral-sh/setup-uv"),
            ("id-token: write" in wf_raw, "ml-cd workflow must use keyless OIDC (id-token: write)"),
            ("AWS_SECRET_ACCESS_KEY" not in wf_raw, "ml-cd workflow must not use static AWS_SECRET_ACCESS_KEY"),
            ("/readyz" in wf_raw and "/v1/predict" in wf_raw, "ml-cd workflow must run live /readyz and /v1/predict smoke probes"),
            ("trivy-action" in wf_raw, "ml-cd workflow must scan container image with Trivy"),
        ]
        for ok, msg in wf_checks:
            if not ok:
                issues.append(msg)
        wf_ok = all(ok for ok, _ in wf_checks)

    # 4. Kubernetes Canary manifest (PyYAML multi-doc)
    k8s_path = starter_dir / "k8s-canary.yaml"
    k8s_ok = False
    if not k8s_path.is_file():
        issues.append("Missing starter/k8s-canary.yaml")
    else:
        docs = [d for d in yaml.safe_load_all(k8s_path.read_text(encoding="utf-8")) if d is not None]
        kinds = {str(d.get("kind", "")) for d in docs}
        k8s_raw = k8s_path.read_text(encoding="utf-8")
        k8s_checks = [
            ({"Deployment", "Service", "PodDisruptionBudget", "HorizontalPodAutoscaler"}.issubset(kinds),
             "k8s-canary.yaml must define Deployment, Service, PodDisruptionBudget, and HPA"),
            (":latest" not in k8s_raw, "k8s-canary.yaml must not use :latest image tag"),
            ("runAsNonRoot: true" in k8s_raw, "k8s-canary.yaml must enforce runAsNonRoot: true"),
            ("readOnlyRootFilesystem: true" in k8s_raw, "k8s-canary.yaml must enforce readOnlyRootFilesystem: true"),
            ("/readyz" in k8s_raw and "/healthz" in k8s_raw, "k8s-canary.yaml must define /readyz and /healthz probes"),
        ]
        for ok, msg in k8s_checks:
            if not ok:
                issues.append(msg)
        k8s_ok = all(ok for ok, _ in k8s_checks)

    return InfraAuditSummary(
        dockerfile_ok=dockerfile_ok,
        dockerignore_ok=dockerignore_ok,
        github_workflow_ok=wf_ok,
        k8s_manifest_ok=k8s_ok,
        issues=issues,
    )
