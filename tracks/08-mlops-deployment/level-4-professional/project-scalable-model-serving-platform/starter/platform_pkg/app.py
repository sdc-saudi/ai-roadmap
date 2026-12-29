"""FastAPI production ML & LLM serving platform uniting ONNX, safetensors, MLflow 3.x, Canary/Shadow, SSE, OTel & Prometheus."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse

from .drift_and_gate import evaluate_and_promote_release, evaluate_feature_drift
from .models import (
    ChatCompletionRequest,
    DriftEvaluateRequest,
    DriftEvaluateResponse,
    PredictRequest,
    PredictResponse,
    ReleaseGateRequest,
    ReleaseGateResponse,
)
from .registry import IsolatedPlatformRegistry
from .router import CanaryShadowRouter
from .telemetry import PlatformTelemetry, scrub_pdpl_and_secrets


def create_platform_app(
    work_dir: Path,
    *,
    canary_pct: int = 25,
    shutdown_telemetry_on_exit: bool = True,
) -> FastAPI:
    """Create a self-contained, tmp_path-isolated FastAPI ML & LLM serving platform."""
    registry = IsolatedPlatformRegistry(work_dir=work_dir)
    router = CanaryShadowRouter(canary_pct=canary_pct, shadow_enabled=True)
    telemetry = PlatformTelemetry()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        bootstrap_info = registry.bootstrap()
        app.state.ready = True
        app.state.bootstrap = bootstrap_info
        try:
            yield
        finally:
            if shutdown_telemetry_on_exit:
                telemetry.shutdown()

    app = FastAPI(
        title="SDC Track 08 L4 — Scalable Model & LLM Serving Platform",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.ready = False
    app.state.registry = registry
    app.state.router = router
    app.state.telemetry = telemetry

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/readyz")
    async def readyz(response: Response) -> dict[str, object]:
        champ = registry.get_alias_version("champion")
        chall = registry.get_alias_version("challenger")
        is_ready = bool(app.state.ready and champ is not None)
        if not is_ready:
            response.status_code = 503
        return {
            "ready": is_ready,
            "champion_version": champ,
            "challenger_version": chall,
            "canary_pct": router.canary_pct,
        }

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(
            content=telemetry.render_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.post("/v1/predict", response_model=PredictResponse)
    async def predict(req: PredictRequest) -> PredictResponse:
        t0 = time.perf_counter()
        champ_ver = registry.get_alias_version("champion")
        chall_ver = registry.get_alias_version("challenger")
        assert champ_ver is not None, "Champion model must be bootstrapped"

        routed_alias, run_shadow = router.route(req.user_id, has_challenger=(chall_ver is not None))
        active_ver = chall_ver if (routed_alias == "challenger" and chall_ver is not None) else champ_ver
        scrubbed_note = scrub_pdpl_and_secrets(req.note)

        canary_rolled_back = False
        if routed_alias == "challenger" and req.simulate_canary_error:
            canary_rolled_back = router.record_canary_outcome(errored=True)
            if canary_rolled_back:
                telemetry.canary_rollbacks_total.inc()
            # Serve safe fallback from @champion so user never gets a 500
            prob = registry.predict_probability(champ_ver, req.features)
            routed_alias = "champion"
            active_ver = champ_ver
        else:
            prob = registry.predict_probability(active_ver, req.features)
            if routed_alias == "challenger":
                router.record_canary_outcome(errored=False)

        shadow_executed = False
        shadow_delta: float | None = None
        if run_shadow and chall_ver is not None and routed_alias == "champion":
            shadow_prob = registry.predict_probability(chall_ver, req.features)
            shadow_delta = router.record_shadow_delta(req.request_id, prob, shadow_prob)
            shadow_executed = True

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        with telemetry.tracer.start_as_current_span("ml.inference.predict") as span:
            span.set_attribute("ml.model.alias", routed_alias)
            span.set_attribute("ml.model.version", active_ver)
            span.set_attribute("ml.shadow.executed", shadow_executed)
            span.set_attribute("ml.note.scrubbed", scrubbed_note)

        telemetry.requests_total.labels(endpoint="/v1/predict", variant=routed_alias, status="200").inc()
        telemetry.inference_latency_ms.labels(endpoint="/v1/predict", variant=routed_alias).observe(elapsed_ms)

        return PredictResponse(
            request_id=req.request_id,
            routed_alias=routed_alias,
            model_version=active_ver,
            default_probability=prob,
            predicted_label=1 if prob >= 0.5 else 0,
            shadow_executed=shadow_executed,
            shadow_prob_delta=shadow_delta,
            canary_rolled_back=canary_rolled_back,
            scrubbed_note=scrubbed_note,
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> StreamingResponse:
        scrubbed_prompt = scrub_pdpl_and_secrets(req.messages[-1].content)
        input_tokens = max(1, len(scrubbed_prompt.split()))
        reply_tokens = [
            "Platform",
            "status:",
            "healthy,",
            "PDPL-redacted",
            "and",
            "SLO-compliant.",
        ][: req.max_tokens]

        async def _sse_stream() -> AsyncIterator[str]:
            t_start = time.perf_counter()
            first_token_ms = 0.0
            token_latencies_ms: list[float] = []

            for idx, tok in enumerate(reply_tokens):
                t_tok = time.perf_counter()
                chunk = {
                    "id": f"chatcmpl-l4-{idx}",
                    "object": "chat.completion.chunk",
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {"content": ("" if idx == 0 else " ") + tok}}],
                }
                if idx == 0:
                    first_token_ms = round((t_tok - t_start) * 1000.0, 4)
                else:
                    token_latencies_ms.append((t_tok - t_start) * 1000.0)
                yield f"data: {json.dumps(chunk)}\n\n"

            total_ms = round((time.perf_counter() - t_start) * 1000.0, 4)
            tpot_ms = round(total_ms / max(1, len(reply_tokens)), 4)

            with telemetry.tracer.start_as_current_span("gen_ai.chat.completions") as span:
                span.set_attribute("gen_ai.system", "sdc-vllm-gateway")
                span.set_attribute("gen_ai.request.model", req.model)
                span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
                span.set_attribute("gen_ai.usage.output_tokens", len(reply_tokens))
                span.set_attribute("gen_ai.server.time_to_first_token_ms", first_token_ms)
                span.set_attribute("gen_ai.server.time_per_output_token_ms", tpot_ms)
                span.set_attribute("gen_ai.prompt.scrubbed_preview", scrubbed_prompt[:80])

            telemetry.llm_tokens_total.labels(direction="input").inc(input_tokens)
            telemetry.llm_tokens_total.labels(direction="output").inc(len(reply_tokens))
            telemetry.requests_total.labels(endpoint="/v1/chat/completions", variant="sse", status="200").inc()
            yield "data: [DONE]\n\n"

        return StreamingResponse(_sse_stream(), media_type="text/event-stream")

    @app.post("/v1/drift/evaluate", response_model=DriftEvaluateResponse)
    async def drift_evaluate(req: DriftEvaluateRequest) -> DriftEvaluateResponse:
        res = evaluate_feature_drift(req.feature_name, req.reference_values, req.production_values)
        telemetry.drift_psi_gauge.labels(feature=req.feature_name).set(res.psi)
        telemetry.requests_total.labels(endpoint="/v1/drift/evaluate", variant="drift", status="200").inc()
        return res

    @app.post("/v1/release/gate", response_model=ReleaseGateResponse)
    async def release_gate(req: ReleaseGateRequest) -> ReleaseGateResponse:
        res = evaluate_and_promote_release(req, registry)
        telemetry.requests_total.labels(
            endpoint="/v1/release/gate",
            variant=res.decision.lower(),
            status="200",
        ).inc()
        return res

    return app
