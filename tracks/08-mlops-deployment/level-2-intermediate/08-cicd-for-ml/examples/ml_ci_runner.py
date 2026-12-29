#!/usr/bin/env python3
"""Station 08: Production ML CI/CD Evaluation, Live HTTP Smoke-Probe & GitHub Actions YAML Validator.

Implements a real multi-gate ML CI/CD CLI without mock theater:
1. Structural & security validation of `ml_ci_workflow.reference.yml` via `PyYAML`:
   - Verifies `astral-sh/setup-uv` + cache, `ruff`, `pytest`, `needs:` job DAG, Champion-vs-Challenger
     evaluation gate, real `/readyz` + `/v1/predict` HTTP smoke probes (rejecting fake `echo` checks),
     Trivy vulnerability + CycloneDX SBOM scan, and keyless OIDC (`id-token: write`, zero static keys).
2. Real `scikit-learn` -> `skl2onnx` -> `onnxruntime` Champion vs Challenger evaluation on golden
   fixtures: checks F1 & accuracy delta floor, real measured p95 latency budget, and input contract.
3. Real `FastAPI` serving app (`/healthz`, `/readyz`, `/v1/predict`) exercised over live ASGI HTTP
   via `httpx.AsyncClient(transport=httpx.ASGITransport(app=app))` including `200`, `422`, and `503`.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import math
import tempfile
import time
import warnings
from pathlib import Path

import httpx
import numpy as np
import onnxruntime as ort
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=".*enable_iterative_imputer.*", category=UserWarning)
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

NUM_FEATURES = 4
STATIC_SECRET_PATTERNS: tuple[str, ...] = (
    "AWS_SECRET_ACCESS_KEY",
    "AWS_ACCESS_KEY_ID",
    "GCP_SA_KEY",
    "AZURE_CLIENT_SECRET",
)


class GateResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: str
    passed: bool
    detail: str


class ModelEvalMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_version: str
    f1: float
    accuracy: float
    p95_latency_ms: float
    schema_contract_ok: bool
    monotonic_risk_ok: bool


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: list[float] = Field(..., min_length=NUM_FEATURES, max_length=NUM_FEATURES)

    @field_validator("features")
    @classmethod
    def _validate_finite(cls, values: list[float]) -> list[float]:
        if not all(math.isfinite(v) for v in values):
            raise ValueError("All feature values must be finite numbers.")
        return values


class PredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    risk_probability: float = Field(..., ge=0.0, le=1.0)
    risk_label: int = Field(..., ge=0, le=1)
    model_version: str


def generate_golden_dataset(
    n_train: int = 480, n_golden: int = 160, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic training and golden holdout fixtures (float32)."""
    rng = np.random.default_rng(seed)
    total = n_train + n_golden
    x_all = np.column_stack(
        [
            rng.uniform(0.05, 1.25, size=total),
            rng.integers(0, 10, size=total).astype(np.float64),
            rng.normal(0.0, 1.0, size=total),
            rng.uniform(0.05, 0.98, size=total),
        ]
    ).astype(np.float32)

    logits = (
        2.6 * x_all[:, 0]
        + 0.50 * x_all[:, 1]
        - 1.15 * x_all[:, 2]
        + 1.80 * x_all[:, 3]
        - 4.1
        + rng.normal(0.0, 0.40, size=total)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    y_all = (probs >= 0.5).astype(np.int64)
    return x_all[:n_train], y_all[:n_train], x_all[n_train:], y_all[n_train:]


def _build_logistic_regression(alpha: float) -> LogisticRegression:
    """Create LogisticRegression compatible with both scikit-learn >=1.10 (`alpha`) and 1.6-1.9 (`C`)."""
    if "alpha" in inspect.signature(LogisticRegression.__init__).parameters:
        return LogisticRegression(alpha=alpha, max_iter=300, random_state=42)
    return LogisticRegression(C=1.0 / alpha, max_iter=300, random_state=42)


def train_and_export_onnx(
    x_train: np.ndarray,
    y_train: np.ndarray,
    out_path: Path,
    *,
    c_reg: float = 1.0,
    corrupt_labels: bool = False,
    graph_name: str = "credit_risk_lr",
) -> Path:
    """Train a StandardScaler + LogisticRegression pipeline and export to ONNX."""
    y_fit = y_train.copy()
    if corrupt_labels:
        # Deliberately degrade challenger quality by flipping 35% of training labels deterministically
        rng = np.random.default_rng(999)
        flip_mask = rng.random(len(y_fit)) < 0.35
        y_fit[flip_mask] = 1 - y_fit[flip_mask]

    clf = _build_logistic_regression(alpha=1.0 / c_reg)
    pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", clf)])
    pipeline.fit(x_train, y_fit)

    onnx_model = convert_sklearn(
        pipeline,
        name=graph_name,
        initial_types=[("float_input", FloatTensorType([None, NUM_FEATURES]))],
        target_opset=17,
        options={id(clf): {"zipmap": False}},
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(onnx_model.SerializeToString())
    return out_path


def _create_ort_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def evaluate_onnx_model(
    onnx_path: Path,
    x_golden: np.ndarray,
    y_golden: np.ndarray,
    model_version: str,
    *,
    latency_rounds: int = 25,
) -> ModelEvalMetrics:
    """Evaluate an exported ONNX model on golden fixtures and measure real p95 latency."""
    session = _create_ort_session(onnx_path)
    inp = session.get_inputs()[0]
    schema_ok = inp.name == "float_input" and list(inp.shape)[1] == NUM_FEATURES

    # Warm-up inference
    _ = session.run(None, {"float_input": x_golden[:1]})

    # Real single-request p95 latency measurement
    latencies_ms: list[float] = []
    for i in range(latency_rounds):
        row = x_golden[i % len(x_golden) : (i % len(x_golden)) + 1]
        t0 = time.perf_counter()
        session.run(None, {"float_input": row})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    p95_ms = float(np.percentile(latencies_ms, 95))

    _, probs = session.run(None, {"float_input": x_golden})
    probs_arr = np.asarray(probs, dtype=np.float32)
    if probs_arr.ndim != 2 or probs_arr.shape[1] != 2:
        schema_ok = False
    if not np.all(np.isfinite(probs_arr)) or np.any(probs_arr < -1e-6) or np.any(probs_arr > 1.0 + 1e-6):
        schema_ok = False

    preds = (probs_arr[:, 1] >= 0.5).astype(np.int64)
    f1 = float(f1_score(y_golden, preds, zero_division=0))
    acc = float(accuracy_score(y_golden, preds))

    # Directional monotonicity check: higher debt_ratio + late_payments + utilization -> higher risk
    low_risk = np.array([[0.10, 0.0, 1.5, 0.10]], dtype=np.float32)
    high_risk = np.array([[1.15, 8.0, -1.5, 0.92]], dtype=np.float32)
    _, p_low = session.run(None, {"float_input": low_risk})
    _, p_high = session.run(None, {"float_input": high_risk})
    monotonic_ok = float(p_high[0][1]) > float(p_low[0][1])

    return ModelEvalMetrics(
        model_version=model_version,
        f1=round(f1, 6),
        accuracy=round(acc, 6),
        p95_latency_ms=round(p95_ms, 4),
        schema_contract_ok=schema_ok,
        monotonic_risk_ok=monotonic_ok,
    )


def validate_github_actions_workflow(yml_text: str) -> GateResult:
    """Structurally and security-validate a GitHub Actions ML CI/CD workflow using `PyYAML`."""
    try:
        doc = yaml.safe_load(yml_text)
    except yaml.YAMLError as exc:
        return GateResult(stage="1_workflow_yaml", passed=False, detail=f"Invalid YAML syntax: {exc}")

    if not isinstance(doc, dict):
        return GateResult(stage="1_workflow_yaml", passed=False, detail="Workflow YAML root must be a mapping.")

    issues: list[str] = []

    # PyYAML 1.1 parses unquoted `on:` as boolean True
    triggers = doc.get("on", doc.get(True))
    if not isinstance(triggers, dict) or "pull_request" not in triggers:
        issues.append("missing pull_request trigger under 'on:'")

    top_perms = doc.get("permissions")
    if not isinstance(top_perms, dict) or top_perms.get("contents") != "read":
        issues.append("top-level permissions must enforce least-privilege 'contents: read'")

    jobs = doc.get("jobs")
    if not isinstance(jobs, dict) or len(jobs) < 3:
        return GateResult(
            stage="1_workflow_yaml",
            passed=False,
            detail="Workflow must define at least 3 staged jobs (lint/test, eval gate, container/smoke).",
        )

    all_steps_text: list[str] = []
    has_setup_uv = False
    has_uv_cache = False
    has_ruff = False
    has_pytest = False
    has_trivy_or_sbom = False
    has_oidc_token_perm = False
    has_live_readyz = False
    has_live_predict = False
    has_needs_chain = False

    for _job_name, job_cfg in jobs.items():
        if not isinstance(job_cfg, dict):
            continue
        if job_cfg.get("needs"):
            has_needs_chain = True
        job_perms = job_cfg.get("permissions", {})
        if isinstance(job_perms, dict) and job_perms.get("id-token") == "write":
            has_oidc_token_perm = True

        for step in job_cfg.get("steps", []) or []:
            if not isinstance(step, dict):
                continue
            uses = str(step.get("uses", ""))
            run_cmd = str(step.get("run", ""))
            with_cfg = step.get("with", {}) or {}
            all_steps_text.append(f"{uses}\n{run_cmd}\n{with_cfg}")

            if uses.startswith("astral-sh/setup-uv"):
                has_setup_uv = True
                if with_cfg.get("enable-cache") is True:
                    has_uv_cache = True
            if "ruff" in run_cmd:
                has_ruff = True
            if "pytest" in run_cmd:
                has_pytest = True
            if "trivy" in uses.lower() or "cyclonedx" in str(with_cfg).lower() or "sbom" in run_cmd.lower():
                has_trivy_or_sbom = True
            if "/readyz" in run_cmd and "curl" in run_cmd:
                has_live_readyz = True
            if "/v1/predict" in run_cmd and "curl" in run_cmd:
                has_live_predict = True

    combined = "\n".join(all_steps_text)
    if 'echo "Smoke check passed' in combined or "echo 'Smoke check passed" in combined:
        issues.append("banned fake echo smoke test detected")
    for secret_key in STATIC_SECRET_PATTERNS:
        if secret_key in yml_text:
            issues.append(f"banned static cloud secret key {secret_key!r} (use keyless OIDC)")

    if not has_setup_uv or not has_uv_cache:
        issues.append("missing astral-sh/setup-uv with enable-cache: true")
    if not has_ruff:
        issues.append("missing ruff lint step")
    if not has_pytest:
        issues.append("missing pytest test step")
    if not has_needs_chain:
        issues.append("missing job dependency DAG ('needs:')")
    if not (has_live_readyz and has_live_predict):
        issues.append("missing real HTTP curl smoke probes against /readyz and /v1/predict")
    if not has_trivy_or_sbom:
        issues.append("missing Trivy vulnerability scan / SBOM generation step")
    if not has_oidc_token_perm:
        issues.append("missing keyless OIDC permission 'id-token: write'")

    if issues:
        return GateResult(stage="1_workflow_yaml", passed=False, detail="; ".join(issues))
    return GateResult(
        stage="1_workflow_yaml",
        passed=True,
        detail=f"PyYAML validated {len(jobs)} jobs (uv cache, ruff, pytest, live HTTP smoke, Trivy/SBOM, OIDC)",
    )


def gate_champion_vs_challenger(
    champion: ModelEvalMetrics,
    challenger: ModelEvalMetrics,
    *,
    max_f1_drop: float = 0.005,
    max_acc_drop: float = 0.01,
    max_p95_ms: float = 25.0,
) -> GateResult:
    """Enforce Champion-vs-Challenger golden regression, latency SLA, and schema/monotonic contracts."""
    if not challenger.schema_contract_ok:
        return GateResult(stage="2_regression_gate", passed=False, detail="Challenger violated ONNX input/output schema contract.")
    if not challenger.monotonic_risk_ok:
        return GateResult(stage="2_regression_gate", passed=False, detail="Challenger failed directional risk monotonicity check.")

    min_f1 = champion.f1 - max_f1_drop
    if challenger.f1 < min_f1:
        return GateResult(
            stage="2_regression_gate",
            passed=False,
            detail=f"Challenger F1={challenger.f1:.4f} < floor {min_f1:.4f} (Champion F1={champion.f1:.4f}).",
        )

    min_acc = champion.accuracy - max_acc_drop
    if challenger.accuracy < min_acc:
        return GateResult(
            stage="2_regression_gate",
            passed=False,
            detail=f"Challenger accuracy={challenger.accuracy:.4f} < floor {min_acc:.4f} (Champion={champion.accuracy:.4f}).",
        )

    if challenger.p95_latency_ms > max_p95_ms:
        return GateResult(
            stage="2_regression_gate",
            passed=False,
            detail=f"Challenger p95={challenger.p95_latency_ms:.3f}ms exceeds SLA {max_p95_ms:.1f}ms.",
        )

    return GateResult(
        stage="2_regression_gate",
        passed=True,
        detail=(
            f"Challenger {challenger.model_version} cleared Champion {champion.model_version}: "
            f"F1={challenger.f1:.4f} vs {champion.f1:.4f}, acc={challenger.accuracy:.4f}, "
            f"p95={challenger.p95_latency_ms:.3f}ms <= {max_p95_ms:.1f}ms"
        ),
    )


def create_serving_app(onnx_path: Path | None, model_version: str) -> FastAPI:
    """Build a FastAPI ONNX serving application for live HTTP `/readyz` & `/v1/predict` smoke checks."""
    app = FastAPI(title="ML CI Smoke Serving API", version=model_version)
    session = _create_ort_session(onnx_path) if onnx_path is not None and onnx_path.is_file() else None
    app.state.session = session
    app.state.model_version = model_version

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, str]:
        if app.state.session is None:
            raise HTTPException(status_code=503, detail="ONNX model session is not loaded.")
        return {"status": "ready", "model_version": app.state.model_version}

    @app.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        if app.state.session is None:
            raise HTTPException(status_code=503, detail="Model not ready.")
        x_in = np.array([req.features], dtype=np.float32)
        _, probs = app.state.session.run(None, {"float_input": x_in})
        prob_pos = float(np.clip(probs[0][1], 0.0, 1.0))
        return PredictResponse(
            risk_probability=round(prob_pos, 6),
            risk_label=int(prob_pos >= 0.5),
            model_version=app.state.model_version,
        )

    return app


async def _run_asgi_http_smoke(onnx_path: Path, model_version: str) -> GateResult:
    """Execute real async HTTP requests against `/healthz`, `/readyz`, and `/v1/predict`."""
    app = create_serving_app(onnx_path, model_version)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ci-smoke.local") as client:
        r_health = await client.get("/healthz")
        if r_health.status_code != 200:
            return GateResult(stage="3_live_http_smoke", passed=False, detail=f"/healthz returned {r_health.status_code}")

        r_ready = await client.get("/readyz")
        if r_ready.status_code != 200 or r_ready.json().get("status") != "ready":
            return GateResult(stage="3_live_http_smoke", passed=False, detail=f"/readyz failed: {r_ready.status_code}")

        r_pred = await client.post("/v1/predict", json={"features": [0.45, 2.0, 0.25, 0.55]})
        if r_pred.status_code != 200:
            return GateResult(stage="3_live_http_smoke", passed=False, detail=f"/v1/predict returned {r_pred.status_code}")
        body = r_pred.json()
        prob = body.get("risk_probability")
        if not isinstance(prob, float) or not (0.0 <= prob <= 1.0):
            return GateResult(stage="3_live_http_smoke", passed=False, detail=f"Invalid prediction payload: {body}")

        # Verify strict schema contract rejects malformed input with 422
        r_bad = await client.post("/v1/predict", json={"features": [0.5], "unexpected": 1})
        if r_bad.status_code != 422:
            return GateResult(
                stage="3_live_http_smoke",
                passed=False,
                detail=f"Expected 422 for malformed payload, got {r_bad.status_code}",
            )

    return GateResult(
        stage="3_live_http_smoke",
        passed=True,
        detail=f"GET /readyz=200, POST /v1/predict=200 (p={prob:.4f}), malformed=422",
    )


def gate_live_http_smoke(onnx_path: Path, model_version: str) -> GateResult:
    """Synchronous wrapper executing the live FastAPI + httpx ASGI smoke probe."""
    return asyncio.run(_run_asgi_http_smoke(onnx_path, model_version))


def run_ci_gate_pipeline(
    *,
    yml_text: str,
    champion_onnx: Path,
    challenger_onnx: Path,
    challenger_version: str,
    x_golden: np.ndarray,
    y_golden: np.ndarray,
    max_f1_drop: float = 0.005,
    max_p95_ms: float = 25.0,
) -> tuple[bool, list[GateResult], ModelEvalMetrics, ModelEvalMetrics]:
    """Run all 3 real CI gates in sequence with fail-fast short-circuiting."""
    results: list[GateResult] = []
    champ_metrics = evaluate_onnx_model(champion_onnx, x_golden, y_golden, "champion-v1.0")
    chall_metrics = evaluate_onnx_model(challenger_onnx, x_golden, y_golden, challenger_version)

    g1 = validate_github_actions_workflow(yml_text)
    results.append(g1)
    if not g1.passed:
        return False, results, champ_metrics, chall_metrics

    g2 = gate_champion_vs_challenger(
        champ_metrics, chall_metrics, max_f1_drop=max_f1_drop, max_p95_ms=max_p95_ms
    )
    results.append(g2)
    if not g2.passed:
        return False, results, champ_metrics, chall_metrics

    g3 = gate_live_http_smoke(challenger_onnx, challenger_version)
    results.append(g3)
    return g3.passed, results, champ_metrics, chall_metrics


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for workflow validation, ONNX Champion-vs-Challenger eval, and HTTP smoke."""
    parser = argparse.ArgumentParser(description="Station 08 ML CI/CD Evaluation & Smoke Gate CLI")
    parser.add_argument("--mode", choices=("full", "eval", "workflow"), default="full")
    args = parser.parse_args(argv)

    yml_path = Path(__file__).resolve().parent / "ml_ci_workflow.reference.yml"
    yml_text = yml_path.read_text(encoding="utf-8")

    if args.mode == "workflow":
        res = validate_github_actions_workflow(yml_text)
        print(f"[{'PASS' if res.passed else 'FAIL'}] {res.stage}: {res.detail}")
        return 0 if res.passed else 1

    with tempfile.TemporaryDirectory(prefix="sdc_t08_s08_") as tmp:
        work_dir = Path(tmp)
        x_train, y_train, x_golden, y_golden = generate_golden_dataset()
        champion_path = train_and_export_onnx(x_train, y_train, work_dir / "champion.onnx", c_reg=0.8)
        good_path = train_and_export_onnx(x_train, y_train, work_dir / "challenger_good.onnx", c_reg=1.5)
        bad_path = train_and_export_onnx(
            x_train, y_train, work_dir / "challenger_bad.onnx", c_reg=1.0, corrupt_labels=True
        )

        ok_good, trace_good, champ_m, good_m = run_ci_gate_pipeline(
            yml_text=yml_text,
            champion_onnx=champion_path,
            challenger_onnx=good_path,
            challenger_version="challenger-v1.1-rc1",
            x_golden=x_golden,
            y_golden=y_golden,
        )
        print(f"=== PROMOTE CANDIDATE ({good_m.model_version}) -> passed={ok_good} ===")
        for item in trace_good:
            print(f"  [{'PASS' if item.passed else 'FAIL'}] {item.stage}: {item.detail}")

        if args.mode == "eval":
            assert ok_good is True
            return 0

        ok_bad, trace_bad, _, bad_m = run_ci_gate_pipeline(
            yml_text=yml_text,
            champion_onnx=champion_path,
            challenger_onnx=bad_path,
            challenger_version="challenger-v1.1-degraded",
            x_golden=x_golden,
            y_golden=y_golden,
        )
        print(f"\n=== REJECT CANDIDATE ({bad_m.model_version}) -> passed={ok_bad} ===")
        for item in trace_bad:
            print(f"  [{'PASS' if item.passed else 'FAIL'}] {item.stage}: {item.detail}")

        assert ok_good is True and len(trace_good) == 3
        assert ok_bad is False and trace_bad[-1].stage == "2_regression_gate"
        assert champ_m.f1 >= 0.80

    print("\nAll Station 08 ML CI/CD YAML, ONNX regression & live HTTP smoke checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
