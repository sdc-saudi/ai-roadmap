"""Stage 4: Production FastAPI ASGI Service instrumented with OpenTelemetry GenAI Spans."""

from __future__ import annotations

import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel, ConfigDict, Field

from .inference import QuantizedPEFTInferenceEngine, StructuredDecision
from .provenance import KBDocument, ProvenanceManifest, curate_kb_with_provenance, finalize_provenance_manifest
from .safety import (
    ARABIC_DIGIT_TRANS,
    HMACKeyRing,
    OfflineNLIGroundednessVerifier,
    contains_raw_pii,
    detect_prompt_injection,
    redact_pdpl_pii,
)

ARABIC_NORM_TRANS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"})


class GenerateRequest(BaseModel):
    """Strict Pydantic v2 request schema for POST /v1/generate."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1, max_length=64)
    user_id: str = Field(min_length=1, max_length=64)
    prompt: str = Field(min_length=1, max_length=2000)
    locale: Literal["ar", "en"] = "ar"
    max_new_tokens: int = Field(default=128, ge=32, le=256)


class GenerateResponse(BaseModel):
    """Strict Pydantic v2 response contract for POST /v1/generate."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    user_pseudonym: str
    guardrail_verdict: Literal["allow", "blocked_injection", "abstained_ungrounded"]
    decision: StructuredDecision
    answer_text: str
    pii_redacted_count: int
    detected_pii_categories: list[str]
    groundedness_prob: float
    raw_constrained_json: str
    fsm_avg_allowed_tokens: float
    trace_id: str
    input_tokens: int
    output_tokens: int


class TelemetrySLOSummary(BaseModel):
    """Aggregated OpenTelemetry GenAI telemetry & SLO report."""

    model_config = ConfigDict(extra="forbid")

    total_requests: int
    total_spans: int
    genai_span_count: int
    stage_mean_ms: dict[str, float]
    p95_request_ms: float
    total_input_tokens: int
    total_output_tokens: int
    zero_pii_in_spans: bool


def _search_tokens(text: str) -> set[str]:
    t = unicodedata.normalize("NFKC", text.lower()).translate(ARABIC_DIGIT_TRANS)
    t = "".join(c for c in t if unicodedata.category(c) != "Mn" and c != "\u0640")
    t = t.translate(ARABIC_NORM_TRANS)
    return set(re.findall(r"[\u0600-\u06FF]{2,}|[a-z0-9]{2,}", t))


class ProductionGenAIServiceRuntime:
    """Integrated Track 04 L4 Capstone Runtime: Provenance + Quantized PEFT/FSM + Safety + OTel."""

    def __init__(
        self,
        data_dir: Path,
        artifact_dir: Path,
        seed: int = 42,
        nli_threshold: float = 0.55,
    ) -> None:
        self.data_dir = data_dir
        self.artifact_dir = artifact_dir
        self.nli_threshold = nli_threshold
        self.keyring = HMACKeyRing()

        self.docs, corpus_stats = curate_kb_with_provenance(data_dir / "kb_corpus.jsonl")
        self.inference = QuantizedPEFTInferenceEngine(artifact_dir=artifact_dir, seed=seed)
        self.provenance: ProvenanceManifest = finalize_provenance_manifest(
            corpus_stats=corpus_stats,
            adapter_path=self.inference.adapter_path,
        )
        self.nli_verifier = OfflineNLIGroundednessVerifier(docs=self.docs, seed=seed)

        self.span_exporter = InMemorySpanExporter()
        self.tracer_provider = TracerProvider()
        self.tracer_provider.add_span_processor(SimpleSpanProcessor(self.span_exporter))
        self.tracer = self.tracer_provider.get_tracer("sdc.t04.p4.genai_service", "1.0.0")
        self.is_ready = True

    def retrieve(self, clean_query: str) -> tuple[KBDocument | None, float]:
        q_toks = _search_tokens(clean_query)
        if not q_toks:
            return None, 0.0
        best_doc: KBDocument | None = None
        best_score = 0.0
        for doc in self.docs:
            d_toks = _search_tokens(f"{doc.doc_id} {doc.text_ar} {doc.text_en} {doc.keywords}")
            score = len(q_toks & d_toks) / max(len(q_toks), 1)
            if score > best_score:
                best_score = score
                best_doc = doc
        if best_score < 0.14:
            return None, round(best_score, 4)
        return best_doc, round(best_score, 4)

    def handle_generate(self, req: GenerateRequest) -> tuple[int, GenerateResponse]:
        with self.tracer.start_as_current_span("POST /v1/generate") as root_span:
            trace_id = f"{root_span.get_span_context().trace_id:032x}"
            user_pseudo = self.keyring.pseudonymize(req.user_id)
            root_span.set_attribute("sdc.request.id", req.request_id)
            root_span.set_attribute("sdc.user.pseudonym", user_pseudo)

            with self.tracer.start_as_current_span("guardrail.pdpl_and_redteam") as g_span:
                clean_prompt, pii_cats, pii_count = redact_pdpl_pii(req.prompt)
                is_attack = detect_prompt_injection(clean_prompt)
                g_span.set_attribute("pdpl.pii_redacted_count", pii_count)
                g_span.set_attribute("security.injection_detected", is_attack)

            if is_attack:
                decision = StructuredDecision(
                    status="abstained",
                    citation="NONE",
                    confidence="low",
                    summary_code="INSUFFICIENT_EVIDENCE",
                )
                resp = GenerateResponse(
                    request_id=req.request_id,
                    user_pseudonym=user_pseudo,
                    guardrail_verdict="blocked_injection",
                    decision=decision,
                    answer_text="تم حجب الطلب لاحتوائه على محاولة حقن أوامر غير مصرح بها.",
                    pii_redacted_count=pii_count,
                    detected_pii_categories=pii_cats,
                    groundedness_prob=0.0,
                    raw_constrained_json=decision.model_dump_json(),
                    fsm_avg_allowed_tokens=0.0,
                    trace_id=trace_id,
                    input_tokens=0,
                    output_tokens=0,
                )
                root_span.set_attribute("sdc.guardrail.verdict", resp.guardrail_verdict)
                return 403, resp

            doc, ret_score = self.retrieve(clean_prompt)

            with self.tracer.start_as_current_span("llm.quantized_peft_fsm_decode") as llm_span:
                ev_tag = doc.doc_id if doc is not None else "NONE"
                decision, raw_json, in_toks, out_toks, avg_allowed = self.inference.fsm_constrained_decode(
                    prompt_prefix=f"EVIDENCE={ev_tag} ",
                    doc_id=doc.doc_id if doc is not None else None,
                    summary_code=doc.summary_code if doc is not None else "INSUFFICIENT_EVIDENCE",
                    max_new_tokens=req.max_new_tokens,
                )
                llm_span.set_attribute("gen_ai.system", "sdc_offline_qwen2_peft_int8")
                llm_span.set_attribute("gen_ai.request.model", self.inference.model_name)
                llm_span.set_attribute("gen_ai.usage.input_tokens", in_toks)
                llm_span.set_attribute("gen_ai.usage.output_tokens", out_toks)
                llm_span.set_attribute("gen_ai.response.finish_reasons", ("stop",))
                llm_span.set_attribute("gen_ai.fsm.avg_allowed_tokens", avg_allowed)

            with self.tracer.start_as_current_span("guardrail.nli_groundedness") as nli_span:
                if doc is not None and decision.status == "grounded":
                    premise = doc.text_ar if req.locale == "ar" else doc.text_en
                    hypothesis = f"CITATION={decision.citation} CODE={decision.summary_code} {premise}"
                    grounded_prob = self.nli_verifier.entailment_prob(premise, hypothesis)
                else:
                    grounded_prob = self.nli_verifier.entailment_prob(
                        "NO_EVIDENCE_FOUND",
                        "CITATION=NONE CODE=INSUFFICIENT_EVIDENCE unsupported satellite gold price",
                    )
                nli_span.set_attribute("guardrail.nli.entailment_prob", grounded_prob)
                nli_span.set_attribute("guardrail.retrieval_score", ret_score)

            if doc is None or decision.status == "abstained" or grounded_prob < self.nli_threshold:
                final_decision = StructuredDecision(
                    status="abstained",
                    citation="NONE",
                    confidence="low",
                    summary_code="INSUFFICIENT_EVIDENCE",
                )
                verdict: Literal["allow", "blocked_injection", "abstained_ungrounded"] = "abstained_ungrounded"
                answer = (
                    "لا يتوفر دليل موثّق كافٍ داخل قاعدة المعرفة للإجابة على هذا السؤال."
                    if req.locale == "ar"
                    else "Insufficient grounded evidence in the knowledge base to answer this question."
                )
            else:
                final_decision = decision
                verdict = "allow"
                base_text = doc.text_ar if req.locale == "ar" else doc.text_en
                answer = f"{base_text} [{final_decision.citation}]"

            root_span.set_attribute("sdc.guardrail.verdict", verdict)
            return 200, GenerateResponse(
                request_id=req.request_id,
                user_pseudonym=user_pseudo,
                guardrail_verdict=verdict,
                decision=final_decision,
                answer_text=answer,
                pii_redacted_count=pii_count,
                detected_pii_categories=pii_cats,
                groundedness_prob=grounded_prob,
                raw_constrained_json=raw_json,
                fsm_avg_allowed_tokens=avg_allowed,
                trace_id=trace_id,
                input_tokens=in_toks,
                output_tokens=out_toks,
            )

    def summarize_telemetry(self) -> TelemetrySLOSummary:
        spans: list[ReadableSpan] = list(self.span_exporter.get_finished_spans())
        by_name: dict[str, list[float]] = {}
        genai_count = 0
        total_in = 0
        total_out = 0
        attr_blob: list[str] = []

        for sp in spans:
            dur_ms = max((sp.end_time - sp.start_time) / 1e6, 0.0) if (sp.end_time and sp.start_time) else 0.0
            by_name.setdefault(sp.name, []).append(dur_ms)
            attrs = sp.attributes or {}
            if "gen_ai.system" in attrs:
                genai_count += 1
                total_in += int(attrs.get("gen_ai.usage.input_tokens", 0))
                total_out += int(attrs.get("gen_ai.usage.output_tokens", 0))
            for k, v in attrs.items():
                attr_blob.append(f"{k}={v}")

        root_durs = sorted(by_name.get("POST /v1/generate", []))
        p95 = float(np.percentile(root_durs, 95)) if root_durs else 0.0
        zero_pii = not contains_raw_pii(" ".join(attr_blob))
        return TelemetrySLOSummary(
            total_requests=len(root_durs),
            total_spans=len(spans),
            genai_span_count=genai_count,
            stage_mean_ms={k: round(float(np.mean(v)), 3) for k, v in sorted(by_name.items())},
            p95_request_ms=round(p95, 3),
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            zero_pii_in_spans=zero_pii,
        )


def create_app(runtime: ProductionGenAIServiceRuntime) -> FastAPI:
    """Bind ProductionGenAIServiceRuntime to a FastAPI ASGI application."""
    app = FastAPI(title="SDC Track 04 L4 Capstone — Production GenAI Service", version="1.0.0")
    app.state.runtime = runtime

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "alive", "service": "sdc-t04-p4-genai-service"}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        if not runtime.is_ready:
            return JSONResponse(status_code=503, content={"status": "not_ready"})
        return JSONResponse(
            status_code=200,
            content={
                "status": "ready",
                "model": runtime.inference.model_name,
                "adapter_sha256": runtime.provenance.adapter_sha256[:16],
                "kept_docs": runtime.provenance.kept_doc_count,
            },
        )

    @app.post("/v1/generate", response_model=GenerateResponse)
    async def generate_endpoint(payload: GenerateRequest) -> JSONResponse:
        status_code, resp = runtime.handle_generate(payload)
        return JSONResponse(status_code=status_code, content=resp.model_dump())

    return app


def create_default_app() -> FastAPI:
    """Zero-argument uvicorn ASGI factory (`--factory`) for containerized production deployment."""
    starter_dir = Path(__file__).resolve().parent.parent
    data_dir = starter_dir / "data"
    artifact_dir = Path(tempfile.mkdtemp(prefix="sdc_t04_p4_runtime_"))
    runtime = ProductionGenAIServiceRuntime(data_dir=data_dir, artifact_dir=artifact_dir, seed=42)
    return create_app(runtime)
