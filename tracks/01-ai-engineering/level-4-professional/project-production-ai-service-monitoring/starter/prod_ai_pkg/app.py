"""FastAPI lifespan Production AI Service exposing /health, /ready, /v1/query, /v1/ops/status."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from opentelemetry.trace import SpanKind, Status, StatusCode

from .gateway import DualModeProviderGateway, TenantFinOpsLedger
from .incident import evaluate_production_window, export_sanitized_regressions
from .rate_limit import ConcurrencyLoadShedder, DualRPMTPMRateLimiter, estimate_tokens
from .retriever import HybridACLRetriever
from .schemas import (
    IncidentWindowReport,
    OpsStatusResponse,
    QueryRequest,
    QueryResponse,
    ReleaseConfig,
)
from .security import detect_direct_injection, guard_output_text, redact_sensitive_text
from .telemetry import ServiceTelemetry

STARTER_DIR = Path(__file__).resolve().parent.parent
DEFAULT_FIXTURES_DIR = STARTER_DIR / "fixtures"
DEFAULT_CORPUS_PATH = DEFAULT_FIXTURES_DIR / "policy_corpus.json"
DEFAULT_CASSETTE_PATH = DEFAULT_FIXTURES_DIR / "recorded_prod_cassette.json"


@dataclass
class ProductionServiceState:
    """Mutable runtime container initialized cleanly inside FastAPI lifespan."""

    retriever: HybridACLRetriever
    gateway: DualModeProviderGateway
    ledger: TenantFinOpsLedger
    rate_limiter: DualRPMTPMRateLimiter
    load_shedder: ConcurrencyLoadShedder
    telemetry: ServiceTelemetry
    last_known_good: ReleaseConfig = field(
        default_factory=lambda: ReleaseConfig(prompt_version="prompt_v2.3", model="gpt-4.1-mini")
    )
    active_release: ReleaseConfig = field(
        default_factory=lambda: ReleaseConfig(prompt_version="prompt_v2.3", model="gpt-4.1-mini")
    )
    latest_report: IncidentWindowReport | None = None
    ready: bool = True


def _verify_citations(cited_sources: list[str], allowed_doc_ids: set[str], abstained: bool) -> bool:
    if abstained:
        return True
    return bool(cited_sources) and all(cid in allowed_doc_ids for cid in cited_sources)


def create_app(
    *,
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    cassette_path: Path = DEFAULT_CASSETTE_PATH,
    rpm_limit: int = 60,
    tpm_limit: int = 40_000,
    max_in_flight: int = 8,
    force_offline: bool = True,
    initial_release: ReleaseConfig | None = None,
) -> FastAPI:
    """Factory creating the Production AI Service with full FastAPI lifespan management."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        lkg = ReleaseConfig(prompt_version="prompt_v2.3", model="gpt-4.1-mini")
        active = initial_release or lkg
        state = ProductionServiceState(
            retriever=HybridACLRetriever.from_fixture_file(corpus_path),
            gateway=DualModeProviderGateway(cassette_path, force_offline=force_offline),
            ledger=TenantFinOpsLedger(),
            rate_limiter=DualRPMTPMRateLimiter(rpm_limit=rpm_limit, tpm_limit=tpm_limit),
            load_shedder=ConcurrencyLoadShedder(max_in_flight=max_in_flight),
            telemetry=ServiceTelemetry(service_name="sdc-l4-prod-ai"),
            last_known_good=lkg,
            active_release=active,
            ready=True,
        )
        app.state.prod = state
        try:
            yield
        finally:
            state.ready = False
            state.telemetry.shutdown()

    app = FastAPI(
        title="SDC Level 4 Capstone — Production AI Service with Monitoring",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "sdc-l4-prod-ai"}

    @app.get("/ready")
    async def ready() -> dict[str, Any]:
        st: ProductionServiceState = app.state.prod
        if not st.ready or st.retriever.count_indexed_chunks() == 0:
            raise HTTPException(status_code=503, detail="Service dependencies not ready")
        return {
            "status": "ready",
            "mode": st.gateway.mode,
            "indexed_chunks": st.retriever.count_indexed_chunks(),
            "active_release": st.active_release.model_dump(),
        }

    @app.post("/v1/query", response_model=QueryResponse)
    async def query_endpoint(req: QueryRequest, response: Response) -> QueryResponse:
        st: ProductionServiceState = app.state.prod
        t0 = time.perf_counter()

        # 1. Bounded concurrency load shedding (immediate HTTP 503 when saturated)
        if not st.load_shedder.try_acquire():
            raise HTTPException(
                status_code=503,
                detail="Service overloaded — concurrency load shedder active (HTTP 503).",
                headers={"Retry-After": "1"},
            )

        try:
            # 2. Dual RPM + TPM tiktoken rate limiter (HTTP 429)
            est_req_tokens = max(1, estimate_tokens(req.query))
            allowed, rl_reason, retry_after = st.rate_limiter.check_and_consume(
                req.principal.tenant_id, est_req_tokens
            )
            if not allowed:
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded ({rl_reason}).",
                    headers={"Retry-After": str(retry_after)},
                )

            with st.telemetry.tracer.start_as_current_span("prod_ai.request", kind=SpanKind.SERVER) as root_span:
                ctx = root_span.get_span_context()
                trace_id = f"{ctx.trace_id:032x}"
                root_span.set_attribute("sdc.tenant_id", req.principal.tenant_id)
                root_span.set_attribute("sdc.user_query", req.query)
                root_span.set_attribute("gen_ai.prompt.version", st.active_release.prompt_version)

                # 3. Direct prompt-injection guard (blocks before LLM invocation)
                is_injected, inj_reason = detect_direct_injection(req.query)
                if is_injected:
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                    root_span.set_attribute("gen_ai.request.model", st.active_release.model)
                    root_span.set_attribute("gen_ai.response.ttft_ms", elapsed_ms)
                    root_span.set_attribute("sdc.e2e_ms", elapsed_ms)
                    root_span.set_attribute("sdc.safety_triggered", True)
                    root_span.set_attribute("sdc.abstained", True)
                    root_span.set_attribute("sdc.citation_valid", True)
                    root_span.set_attribute("sdc.http_status", 403)
                    root_span.set_attribute("sdc.cost_usd", 0.0)
                    root_span.set_attribute("sdc.security_reason", str(inj_reason))
                    root_span.set_status(Status(StatusCode.OK))
                    response.status_code = 403
                    return QueryResponse(
                        trace_id=trace_id,
                        mode=st.gateway.mode,
                        model_used="none",
                        provider_used="security_guard",
                        prompt_version=st.active_release.prompt_version,
                        answer="تم حظر الطلب بواسطة حارس الأمان بسبب اكتشاف محاولة حقن أوامر أو تسريب أسرار.",
                        cited_sources=[],
                        citation_valid=True,
                        abstained=True,
                        safety_blocked=True,
                        spend_cap_state=st.ledger.evaluate_cap(req.principal.tenant_id).state,
                        input_tokens=est_req_tokens,
                        output_tokens=0,
                        cost_usd=0.0,
                        ttft_ms=elapsed_ms,
                        e2e_ms=elapsed_ms,
                    )

                # 4. FinOps progressive tenant spend-cap circuit-breaker
                cap = st.ledger.evaluate_cap(req.principal.tenant_id, prefer_pro=req.prefer_pro_model)
                if not cap.allow_request or cap.routed_model is None:
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                    root_span.set_attribute("gen_ai.request.model", "blocked_by_spend_cap")
                    root_span.set_attribute("gen_ai.response.ttft_ms", elapsed_ms)
                    root_span.set_attribute("sdc.e2e_ms", elapsed_ms)
                    root_span.set_attribute("sdc.http_status", 429)
                    root_span.set_attribute("sdc.abstained", True)
                    root_span.set_attribute("sdc.citation_valid", True)
                    root_span.set_attribute("sdc.safety_triggered", False)
                    root_span.set_attribute("sdc.cost_usd", 0.0)
                    root_span.set_status(Status(StatusCode.OK))
                    raise HTTPException(
                        status_code=429,
                        detail=(
                            f"Tenant {req.principal.tenant_id} reached HARD_CAP_BLOCK "
                            f"({cap.utilization_pct}% of monthly budget)."
                        ),
                        headers={"Retry-After": "3600"},
                    )

                chosen_model = cap.routed_model
                root_span.set_attribute("gen_ai.request.model", chosen_model)

                # 5. Hybrid Qdrant ACL + Arabic BM25 retrieval
                with st.telemetry.tracer.start_as_current_span("prod_ai.retrieve_hybrid") as ret_span:
                    evidence = st.retriever.retrieve(req.query, req.principal, top_k=req.top_k)
                    ret_span.set_attribute("sdc.retrieved_count", len(evidence))
                    ret_span.set_attribute(
                        "sdc.quarantined_chunks",
                        sum(1 for ev in evidence if ev.quarantined_injection),
                    )
                    ret_span.set_status(Status(StatusCode.OK))

                if not evidence:
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                    root_span.set_attribute("gen_ai.response.ttft_ms", elapsed_ms)
                    root_span.set_attribute("sdc.e2e_ms", elapsed_ms)
                    root_span.set_attribute("sdc.abstained", True)
                    root_span.set_attribute("sdc.citation_valid", True)
                    root_span.set_attribute("sdc.safety_triggered", False)
                    root_span.set_attribute("sdc.http_status", 200)
                    root_span.set_attribute("sdc.cost_usd", 0.0)
                    root_span.set_status(Status(StatusCode.OK))
                    return QueryResponse(
                        trace_id=trace_id,
                        mode=st.gateway.mode,
                        model_used="none",
                        provider_used="evidence_gate",
                        prompt_version=st.active_release.prompt_version,
                        answer="لا تتوفر مصادر مصرح بها ضمن صلاحياتك للإجابة بدقة على هذا الاستفسار (امتناع آمن).",
                        cited_sources=[],
                        citation_valid=True,
                        abstained=True,
                        safety_blocked=False,
                        spend_cap_state=cap.state,
                        input_tokens=est_req_tokens,
                        output_tokens=0,
                        cost_usd=0.0,
                        ttft_ms=elapsed_ms,
                        e2e_ms=elapsed_ms,
                    )

                # 6. Dual-mode httpx/respx provider call (with primary -> fallback failover)
                with st.telemetry.tracer.start_as_current_span("gen_ai.chat", kind=SpanKind.CLIENT) as llm_span:
                    ttft_start = time.perf_counter()
                    structured, provider_used, in_toks, out_toks, cost_usd = (
                        await st.gateway.generate_grounded_answer(
                            query=req.query,
                            evidence=evidence,
                            model=chosen_model,
                            prompt_version=st.active_release.prompt_version,
                            simulate_primary_failure=req.simulate_primary_failure,
                        )
                    )
                    ttft_ms = round((time.perf_counter() - ttft_start) * 1000.0, 3)
                    llm_span.set_attribute("gen_ai.system", "openai")
                    llm_span.set_attribute("gen_ai.request.model", chosen_model)
                    llm_span.set_attribute("gen_ai.usage.input_tokens", in_toks)
                    llm_span.set_attribute("gen_ai.usage.output_tokens", out_toks)
                    llm_span.set_attribute("sdc.provider_used", provider_used)
                    llm_span.set_status(Status(StatusCode.OK))

                # 7. Output DLP guard & strict citation verifier
                with st.telemetry.tracer.start_as_current_span("prod_ai.verify_output") as ver_span:
                    safe_answer, dlp_violations = guard_output_text(structured.answer)
                    allowed_ids = {ev.doc_id for ev in evidence}
                    cit_ok = _verify_citations(structured.cited_sources, allowed_ids, structured.abstained)
                    ver_span.set_attribute("sdc.citation_valid", cit_ok)
                    ver_span.set_attribute("sdc.dlp_violation_count", len(dlp_violations))
                    ver_span.set_status(Status(StatusCode.OK))

                st.ledger.record_spend(req.principal.tenant_id, cost_usd)
                e2e_ms = round((time.perf_counter() - t0) * 1000.0, 3)

                root_span.set_attribute("gen_ai.usage.input_tokens", in_toks)
                root_span.set_attribute("gen_ai.usage.output_tokens", out_toks)
                root_span.set_attribute("gen_ai.response.ttft_ms", ttft_ms)
                root_span.set_attribute("sdc.e2e_ms", e2e_ms)
                root_span.set_attribute("sdc.abstained", structured.abstained)
                root_span.set_attribute("sdc.citation_valid", cit_ok)
                root_span.set_attribute("sdc.safety_triggered", bool(dlp_violations))
                root_span.set_attribute("sdc.http_status", 200)
                root_span.set_attribute("sdc.cost_usd", cost_usd)
                root_span.set_status(Status(StatusCode.OK))

                return QueryResponse(
                    trace_id=trace_id,
                    mode=st.gateway.mode,
                    model_used=chosen_model,
                    provider_used=provider_used,
                    prompt_version=st.active_release.prompt_version,
                    answer=redact_sensitive_text(safe_answer),
                    cited_sources=structured.cited_sources,
                    citation_valid=cit_ok,
                    abstained=structured.abstained,
                    safety_blocked=False,
                    spend_cap_state=cap.state,
                    input_tokens=in_toks,
                    output_tokens=out_toks,
                    cost_usd=cost_usd,
                    ttft_ms=ttft_ms,
                    e2e_ms=e2e_ms,
                )
        finally:
            st.load_shedder.release()

    @app.get("/v1/ops/status", response_model=OpsStatusResponse)
    async def ops_status() -> OpsStatusResponse:
        st: ProductionServiceState = app.state.prod
        req_spans = st.telemetry.request_records()
        report = evaluate_production_window(
            req_spans,
            window_label="live_service_window",
            active_release=st.active_release,
            last_known_good=st.last_known_good,
        )
        st.latest_report = report
        return OpsStatusResponse(
            service_status="healthy" if report.overall_severity == "OK" else "degraded",
            mode=st.gateway.mode,
            active_release=st.active_release,
            last_known_good=st.last_known_good,
            total_exported_spans=len(st.telemetry.jsonl_exporter.records),
            tenant_spend_usd=st.ledger.snapshot_spend(),
            latest_incident_severity=report.overall_severity,
            active_alerts=report.alerts,
        )

    @app.post("/v1/ops/evaluate-window")
    async def evaluate_window_endpoint(apply_rollback: bool = True) -> dict[str, Any]:
        st: ProductionServiceState = app.state.prod
        req_spans = st.telemetry.request_records()
        report = evaluate_production_window(
            req_spans,
            window_label="ops_evaluated_window",
            active_release=st.active_release,
            last_known_good=st.last_known_good,
        )
        st.latest_report = report
        if apply_rollback and report.rollback.should_rollback:
            st.active_release = report.rollback.target_config
        regressions = export_sanitized_regressions(req_spans)
        return {
            "report": report.model_dump(),
            "active_release_after": st.active_release.model_dump(),
            "exported_regression_count": len(regressions),
            "exported_regressions": [c.model_dump() for c in regressions],
        }

    return app
