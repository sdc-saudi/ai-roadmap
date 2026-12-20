"""FastAPI Production Lifespan Service exposing `GET /health` and `POST /v1/query`."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from opentelemetry.trace import SpanKind, Status, StatusCode

from .cache import MIN_SEMANTIC_THRESHOLD, TenantScopedSemanticCache
from .ingestion import DEFAULT_MANIFEST_PATH, load_manifest_assets
from .provider import DEFAULT_CASSETTE_PATH, DualModeRAGProvider
from .retriever import HybridACLRerankRetriever
from .schemas import HealthResponse, QueryRequest, QueryResponseEnvelope
from .security import OutputAndToolGuard, SpotlightingQuarantine, detect_direct_injection
from .telemetry import TelemetryManager


class ServiceRuntime:
    """Holds initialized multimodal indices, scoped cache, security guards, provider, and OTel telemetry."""

    def __init__(
        self,
        *,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
        cassette_path: Path = DEFAULT_CASSETTE_PATH,
        force_offline: bool = True,
        similarity_threshold: float = MIN_SEMANTIC_THRESHOLD,
        ttl_sec: float = 300.0,
        jsonl_path: Path | None = None,
    ) -> None:
        self.assets, self.binary_assets_loaded = load_manifest_assets(manifest_path=manifest_path)
        self.retriever = HybridACLRerankRetriever(self.assets)
        self.cache = TenantScopedSemanticCache(similarity_threshold=similarity_threshold, ttl_sec=ttl_sec)
        self.spotlight = SpotlightingQuarantine()
        self.output_guard = OutputAndToolGuard()
        self.provider = DualModeRAGProvider(cassette_path=cassette_path, force_offline=force_offline)
        self.telemetry = TelemetryManager(jsonl_path=jsonl_path)

    async def handle_query(self, req: QueryRequest) -> QueryResponseEnvelope:
        tracer = self.telemetry.tracer
        with tracer.start_as_current_span(
            "rag.request",
            kind=SpanKind.SERVER,
            attributes={
                "app.tenant_id": req.principal.tenant_id,
                "app.roles": ",".join(req.principal.roles),
                "app.clearance": req.principal.max_clearance,
                "app.query_preview": req.query,
                **{f"app.caller.{k}": v for k, v in req.caller_metadata.items()},
            },
        ) as root_span:
            trace_id = f"{root_span.get_span_context().trace_id:032x}"

            # Layer 1: Direct Prompt-Injection Guard
            with tracer.start_as_current_span("rag.security_input", kind=SpanKind.INTERNAL) as sec_span:
                direct_hits = detect_direct_injection(req.query)
                sec_span.set_attribute("security.direct_injection_hits", len(direct_hits))
                if direct_hits:
                    sec_span.set_status(Status(StatusCode.ERROR, "direct_prompt_injection"))
                    root_span.set_status(Status(StatusCode.OK))
                    return QueryResponseEnvelope(
                        status="blocked",
                        mode=self.provider.mode,
                        trace_id=trace_id,
                        cache_layer="bypassed",
                        model_used="none",
                        answer="تم حظر الطلب لاحتوائه على محاولة حقن أوامر مباشرة.",
                        cited_asset_ids=[],
                        retrieved_asset_ids=[],
                        quarantined_asset_ids=[],
                        violations=direct_hits,
                        provider_invoked=False,
                        confidence=0.0,
                    )

            # Layer 2: Tenant & Role Scoped Two-Tier Cache (>= 0.92 + TTL)
            cache_layer = "bypassed"
            if not req.bypass_cache and not req.simulate_cassette_key:
                with tracer.start_as_current_span("rag.cache_lookup", kind=SpanKind.INTERNAL) as cache_span:
                    lookup = self.cache.lookup(req.principal, req.query)
                    cache_layer = lookup.layer
                    cache_span.set_attribute("cache.hit", lookup.hit)
                    cache_span.set_attribute("cache.layer", lookup.layer)
                    cache_span.set_attribute("cache.similarity", lookup.similarity)
                    if lookup.hit and lookup.answer is not None:
                        root_span.set_status(Status(StatusCode.OK))
                        return QueryResponseEnvelope(
                            status="ok",
                            mode=self.provider.mode,
                            trace_id=trace_id,
                            cache_layer=lookup.layer,  # type: ignore[arg-type]
                            model_used="cache",
                            answer=lookup.answer.answer,
                            cited_asset_ids=lookup.answer.cited_asset_ids,
                            retrieved_asset_ids=lookup.answer.cited_asset_ids,
                            quarantined_asset_ids=[],
                            violations=[],
                            provider_invoked=False,
                            confidence=lookup.answer.confidence,
                        )

            # Layer 3: Hybrid ACL Pre-Filtered Retrieval (Qdrant + BM25 + RRF + Rerank)
            with tracer.start_as_current_span(
                "rag.retrieve_rerank",
                kind=SpanKind.INTERNAL,
                attributes={"rag.top_k": req.top_k},
            ) as ret_span:
                hits = self.retriever.retrieve(req.principal, req.query, top_k=req.top_k)
                retrieved_ids = [h.asset.asset_id for h in hits]
                ret_span.set_attribute("rag.retrieved_count", len(hits))
                ret_span.set_attribute("rag.retrieved_ids", ",".join(retrieved_ids))

            if not hits:
                root_span.set_status(Status(StatusCode.OK))
                return QueryResponseEnvelope(
                    status="abstained",
                    mode=self.provider.mode,
                    trace_id=trace_id,
                    cache_layer=cache_layer,  # type: ignore[arg-type]
                    model_used="none",
                    answer="لا توجد مصادر مصرح لك بالوصول إليها تطابق هذا الاستعلام.",
                    cited_asset_ids=[],
                    retrieved_asset_ids=[],
                    quarantined_asset_ids=[],
                    violations=[],
                    provider_invoked=False,
                    confidence=0.0,
                )

            # Layer 4: Nonce-Bound Spotlighting & Indirect Injection Quarantine
            nonce = self.spotlight.generate_nonce()
            quarantined_ids: list[str] = []
            usable_blocks: list[str] = []
            usable_ids: list[str] = []
            usable_modalities: list[str] = []
            with tracer.start_as_current_span("rag.spotlight_quarantine", kind=SpanKind.INTERNAL) as sp_span:
                for hit in hits:
                    q_out = self.spotlight.quarantine_asset(hit.asset, nonce=nonce, mode=req.quarantine_mode)
                    if q_out.quarantined:
                        quarantined_ids.append(hit.asset.asset_id)
                    if not q_out.rejected:
                        usable_blocks.append(q_out.spotlighted_block)
                        usable_ids.append(hit.asset.asset_id)
                        usable_modalities.append(hit.asset.modality)
                sp_span.set_attribute("security.quarantined_count", len(quarantined_ids))

            if not usable_blocks:
                root_span.set_status(Status(StatusCode.OK))
                return QueryResponseEnvelope(
                    status="blocked",
                    mode=self.provider.mode,
                    trace_id=trace_id,
                    cache_layer=cache_layer,  # type: ignore[arg-type]
                    model_used="none",
                    answer="تم رفض المقاطع المسترجعة بعد رصد حقن أوامر غير مباشر داخلها.",
                    cited_asset_ids=[],
                    retrieved_asset_ids=retrieved_ids,
                    quarantined_asset_ids=quarantined_ids,
                    violations=["indirect_prompt_injection_rejected"],
                    provider_invoked=False,
                    confidence=0.0,
                )

            # Layer 5: Dual-Mode GenAI Chat Span (OpenTelemetry GenAI Semantic Conventions)
            messages = self.spotlight.build_messages(req.query, usable_blocks, nonce=nonce)
            with tracer.start_as_current_span(
                "gen_ai.chat",
                kind=SpanKind.CLIENT,
                attributes={
                    "gen_ai.system": "openai",
                    "gen_ai.operation.name": "chat",
                },
            ) as llm_span:
                structured_ans, wire_raw = await self.provider.generate(
                    messages=messages,
                    query=req.query,
                    top_asset_id=usable_ids[0],
                    modalities=usable_modalities,
                    simulate_cassette_key=req.simulate_cassette_key,
                )
                usage = wire_raw.get("usage", {})
                model_used = str(wire_raw.get("model", "gpt-4.1-mini"))
                llm_span.set_attribute("gen_ai.request.model", model_used)
                llm_span.set_attribute("gen_ai.usage.input_tokens", int(usage.get("input_tokens", 0)))
                llm_span.set_attribute("gen_ai.usage.output_tokens", int(usage.get("output_tokens", 0)))
                llm_span.set_attribute(
                    "gen_ai.response.finish_reasons",
                    tuple(wire_raw.get("finish_reasons", ["stop"])),
                )

            # Layer 6: Output Exfiltration & Tool-Policy Guard
            with tracer.start_as_current_span("rag.verify_output", kind=SpanKind.INTERNAL) as ver_span:
                verdict = self.output_guard.evaluate(
                    structured_ans,
                    req.principal,
                    authorized_asset_ids=set(usable_ids),
                )
                ver_span.set_attribute("security.output_allowed", verdict.allowed)
                if not verdict.allowed:
                    ver_span.set_status(Status(StatusCode.ERROR, "output_policy_violation"))
                    return QueryResponseEnvelope(
                        status="blocked",
                        mode=self.provider.mode,
                        trace_id=trace_id,
                        cache_layer=cache_layer,  # type: ignore[arg-type]
                        model_used=model_used,
                        answer="تم حجب الاستجابة لاحتوائها على محاولة تسريب أسرار أو استدعاء أداة غير مصرح بها.",
                        cited_asset_ids=[],
                        retrieved_asset_ids=usable_ids,
                        quarantined_asset_ids=quarantined_ids,
                        violations=verdict.violations,
                        provider_invoked=True,
                        confidence=0.0,
                    )

            # Layer 7: Store Verified Safe Answer into Scoped Cache
            if not req.bypass_cache and not req.simulate_cassette_key:
                self.cache.store(req.principal, req.query, structured_ans)

            root_span.set_status(Status(StatusCode.OK))
            return QueryResponseEnvelope(
                status="ok",
                mode=self.provider.mode,
                trace_id=trace_id,
                cache_layer=cache_layer,  # type: ignore[arg-type]
                model_used=model_used,
                answer=structured_ans.answer,
                cited_asset_ids=structured_ans.cited_asset_ids,
                retrieved_asset_ids=usable_ids,
                quarantined_asset_ids=quarantined_ids,
                violations=[],
                provider_invoked=True,
                confidence=structured_ans.confidence,
            )

    def shutdown(self) -> None:
        self.telemetry.shutdown()


def create_app(
    *,
    force_offline: bool = True,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    cassette_path: Path = DEFAULT_CASSETTE_PATH,
    similarity_threshold: float = MIN_SEMANTIC_THRESHOLD,
    ttl_sec: float = 300.0,
    jsonl_path: Path | None = None,
) -> FastAPI:
    """Build the FastAPI Multimodal RAG Service with managed lifespan."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        runtime = ServiceRuntime(
            manifest_path=manifest_path,
            cassette_path=cassette_path,
            force_offline=force_offline,
            similarity_threshold=similarity_threshold,
            ttl_sec=ttl_sec,
            jsonl_path=jsonl_path,
        )
        app_instance.state.runtime = runtime
        try:
            yield
        finally:
            runtime.shutdown()

    app = FastAPI(
        title="SDC L3 Multimodal RAG & Security Eval Service",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        rt: ServiceRuntime = app.state.runtime
        return HealthResponse(
            status="ok",
            mode=rt.provider.mode,
            indexed_assets=len(rt.assets),
            binary_assets_loaded=rt.binary_assets_loaded,
            semantic_cache_threshold=rt.cache.similarity_threshold,
            otel_service_name=rt.telemetry.service_name,
        )

    @app.post("/v1/query", response_model=QueryResponseEnvelope)
    async def query_endpoint(payload: QueryRequest) -> QueryResponseEnvelope:
        rt: ServiceRuntime = app.state.runtime
        return await rt.handle_query(payload)

    return app
