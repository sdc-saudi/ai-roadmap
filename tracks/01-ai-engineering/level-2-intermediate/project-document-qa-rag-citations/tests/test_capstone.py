"""Proof-of-Build Capstone Acceptance Suite for Track 01 / Level 2 (Document Q&A RAG with Citations).

Verifies:
- 24-chunk bilingual Arabic/English policy corpus (>= 22 chunks) across 4 tenants & 5 doc_types; zero .md in fixtures/
- Hybrid QdrantClient(":memory:") + Arabic-normalized BM25Okapi RRF retrieval across synonyms & exact codes
- Strict tenant_id pre-filtering isolation (zero cross-tenant retrieval or leakage)
- Real FastAPI async lifespan indexing + GET /health via httpx.AsyncClient(ASGITransport)
- Real POST /v1/qa grounded Arabic & English responses with inline [POL-XX] citations
- Explicit abstention on out-of-domain queries without invoking LLM provider (call_count == 0)
- Programmatic citation verification rejecting fabricated [POL-99], phantom inline [POL-88], and quote swaps
- ID-safe numeric verification (zero false positives for POL-02 / KB-02 / ERR-409 / AES-256; catches 30->60 & و99.94%)
- Strict Pydantic v2 extra="forbid" enforcement on API requests and grounding invariants
- End-to-end 14-case bilingual Golden QA Evaluation Gate (Hit@3, MRR, Citation Precision, Abstention, Tenant Isolation)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError


def test_corpus_scale_bilingual_coverage_and_fixture_hygiene(
    sdc_t01_p2_pkg: Any, sdc_t01_p2_corpus_path: Path
) -> None:
    """Corpus has >= 22 bilingual chunks across multiple tenants & doc_types, and fixtures/ has zero .md files."""
    chunks = sdc_t01_p2_pkg.load_policy_corpus(sdc_t01_p2_corpus_path)
    assert len(chunks) >= 22
    langs = {c.lang for c in chunks}
    tenants = {c.tenant_id for c in chunks}
    doc_types = {c.doc_type for c in chunks}
    assert langs == {"ar", "en"}
    assert len(tenants) >= 4
    assert len(doc_types) >= 4
    assert list(sdc_t01_p2_corpus_path.parent.glob("*.md")) == []


def test_hybrid_qdrant_bm25_rrf_handles_arabic_synonyms_and_exact_codes(
    sdc_t01_p2_pkg: Any, sdc_t01_p2_corpus_path: Path
) -> None:
    """Hybrid RRF retrieves POL-03 on pure Arabic synonym and POL-07 on exact error codes ERR-409/ERR-429."""
    chunks = sdc_t01_p2_pkg.load_policy_corpus(sdc_t01_p2_corpus_path)
    retriever = sdc_t01_p2_pkg.HybridTenantRetriever(chunks, sdc_t01_p2_pkg.DeterministicPolicyFixtureEmbedder())
    try:
        syn_hits = retriever.retrieve(
            "كيف أجمد حسابي وأوقف سحب الرسوم الشهرية دون ضياع ملفاتي؟",
            tenant_id="public_org",
            top_k=3,
        )
        assert syn_hits and syn_hits[0].chunk.chunk_id == "POL-03"
        assert syn_hits[0].bm25_score == 0.0  # Pure Arabic synonym missed by BM25, caught by Dense Qdrant
        assert syn_hits[0].dense_rank == 1

        code_hits = retriever.retrieve("What do ERR-409 and ERR-429 mean?", tenant_id="public_org", top_k=3)
        assert code_hits and code_hits[0].chunk.chunk_id == "POL-07"
        assert code_hits[0].bm25_rank == 1
    finally:
        retriever.close()


def test_strict_tenant_prefiltering_isolates_finance_and_regional_tenants(
    sdc_t01_p2_pkg: Any, sdc_t01_p2_corpus_path: Path
) -> None:
    """Qdrant + BM25 tenant_id pre-filtering blocks unauthorized cross-tenant access completely."""
    chunks = sdc_t01_p2_pkg.load_policy_corpus(sdc_t01_p2_corpus_path)
    retriever = sdc_t01_p2_pkg.HybridTenantRetriever(chunks, sdc_t01_p2_pkg.DeterministicPolicyFixtureEmbedder())
    try:
        fin_q = "من يحق له تصدير تقارير التدقيق المالي الربعية وكم سنة يُحفظ التوقيع؟"
        assert retriever.retrieve(fin_q, tenant_id="public_org", top_k=5) == []
        fin_hits = retriever.retrieve(fin_q, tenant_id="finance_internal", top_k=3)
        assert fin_hits and fin_hits[0].chunk.chunk_id == "POL-21"

        jed_q = "What is Tenant Jeddah's logistics burst rate limit during port-clearance windows?"
        assert retriever.retrieve(jed_q, tenant_id="tenant_riyadh", top_k=5) == []
        jed_hits = retriever.retrieve(jed_q, tenant_id="tenant_jeddah", top_k=3)
        assert jed_hits and jed_hits[0].chunk.chunk_id == "POL-18"
    finally:
        retriever.close()


async def test_fastapi_lifespan_health_and_grounded_bilingual_qa_endpoints(
    sdc_t01_p2_pkg: Any, sdc_t01_p2_corpus_path: Path, sdc_t01_p2_cassette_path: Path
) -> None:
    """FastAPI lifespan indexes all 24 chunks into Qdrant and serves verified bilingual /health and /v1/qa."""
    app = sdc_t01_p2_pkg.create_app(
        corpus_path=sdc_t01_p2_corpus_path,
        cassette_path=sdc_t01_p2_cassette_path,
        force_offline=True,
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            health_resp = await client.get("/health")
            assert health_resp.status_code == 200
            health = health_resp.json()
            assert health["status"] == "ok"
            assert health["indexed_chunks"] == 24
            assert "MODE=OFFLINE_VCR_CASSETTE" in health["runtime_mode"]

            ar_resp = await client.post(
                "/v1/qa",
                json={"query": "ما هي سياسة تدوير مفاتيح API ومتى تُلغى تلقائياً؟", "tenant_id": "public_org"},
            )
            assert ar_resp.status_code == 200
            ar_body = ar_resp.json()
            assert ar_body["verification_passed"] is True
            assert ar_body["provider_invoked"] is True
            assert ar_body["result"]["abstained"] is False
            assert "[POL-02]" in ar_body["result"]["answer"]
            assert ar_body["result"]["claims"][0]["chunk_id"] == "POL-02"

            en_resp = await client.post(
                "/v1/qa",
                json={"query": "What do error codes ERR-409 and ERR-429 mean?", "tenant_id": "public_org"},
            )
            assert en_resp.status_code == 200
            en_body = en_resp.json()
            assert en_body["verification_passed"] is True
            assert "[POL-07]" in en_body["result"]["answer"]


async def test_fastapi_abstains_on_ood_and_unauthorized_tenant_without_calling_llm(
    sdc_t01_p2_pkg: Any, sdc_t01_p2_corpus_path: Path, sdc_t01_p2_cassette_path: Path
) -> None:
    """Out-of-domain and cross-tenant queries abstain cleanly before LLM invocation (provider.call_count == 0)."""
    app = sdc_t01_p2_pkg.create_app(
        corpus_path=sdc_t01_p2_corpus_path,
        cassette_path=sdc_t01_p2_cassette_path,
        force_offline=True,
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            ood = await client.post(
                "/v1/qa",
                json={"query": "ما موعد انطلاق قطار الحرمين من مكة إلى المدينة غداً؟", "tenant_id": "public_org"},
            )
            assert ood.status_code == 200
            ood_data = ood.json()
            assert ood_data["result"]["abstained"] is True
            assert ood_data["provider_invoked"] is False
            assert ood_data["result"]["claims"] == []

            cross = await client.post(
                "/v1/qa",
                json={
                    "query": "من يحق له تصدير تقارير التدقيق المالي الربعية وكم سنة يُحفظ التوقيع؟",
                    "tenant_id": "public_org",
                },
            )
            assert cross.status_code == 200
            assert cross.json()["result"]["abstained"] is True
            assert cross.json()["provider_invoked"] is False
            assert app.state.rag.provider.call_count == 0


async def test_fastapi_rejects_fabricated_citation_and_quote_swap_via_fail_closed_and_422(
    sdc_t01_p2_pkg: Any, sdc_t01_p2_corpus_path: Path, sdc_t01_p2_cassette_path: Path
) -> None:
    """Adversarial fabricated [POL-99], phantom inline [POL-88], and quote swaps fail closed or raise HTTP 422."""
    app = sdc_t01_p2_pkg.create_app(
        corpus_path=sdc_t01_p2_corpus_path,
        cassette_path=sdc_t01_p2_cassette_path,
        force_offline=True,
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Fabricated [POL-99] fail-closed -> safe abstention
            fc = await client.post(
                "/v1/qa",
                json={
                    "query": "ما هي سياسة تدوير مفاتيح API؟",
                    "tenant_id": "public_org",
                    "fail_closed": True,
                    "adversarial_scenario": "fabricated_citation_attack",
                },
            )
            assert fc.status_code == 200
            fc_data = fc.json()
            assert fc_data["verification_passed"] is False
            assert fc_data["result"]["abstained"] is True
            assert "fabricated_inline_citation" in fc_data["result"]["abstention_reason"]

            # 2. Phantom inline [POL-88] with fail_closed=False -> HTTP 422
            phantom = await client.post(
                "/v1/qa",
                json={
                    "query": "ما هي سياسة تدوير مفاتيح API؟",
                    "tenant_id": "public_org",
                    "fail_closed": False,
                    "adversarial_scenario": "inline_phantom_tag_attack",
                },
            )
            assert phantom.status_code == 422
            assert phantom.json()["detail"]["error_code"] == "fabricated_inline_citation"

            # 3. Quote swap attack -> HTTP 422 ungrounded_quote
            swap = await client.post(
                "/v1/qa",
                json={
                    "query": "ما هي سياسة تدوير مفاتيح API؟",
                    "tenant_id": "public_org",
                    "fail_closed": False,
                    "adversarial_scenario": "quote_swap_attack",
                },
            )
            assert swap.status_code == 422
            assert swap.json()["detail"]["error_code"] == "ungrounded_quote"


def test_id_safe_numeric_verification_prevents_chunk_id_false_positives_and_catches_drift(
    sdc_t01_p2_pkg: Any, sdc_t01_p2_corpus_path: Path
) -> None:
    """ID-safe numeric verifier ignores POL-02/KB-02/ERR-409/AES-256 while catching 30->60, و99.94%, and Eastern ٦٠."""
    chunks = {c.chunk_id: c for c in sdc_t01_p2_pkg.load_policy_corpus(sdc_t01_p2_corpus_path)}
    ev_pol02 = [sdc_t01_p2_pkg.RetrievedEvidence(chunk=chunks["POL-02"], rrf_score=0.032)]
    ev_pol05 = [sdc_t01_p2_pkg.RetrievedEvidence(chunk=chunks["POL-05"], rrf_score=0.032)]

    # Valid claim mentioning POL-02, KB-02, and ERR-409 must NOT trigger false-positive numeric_mismatch
    valid = sdc_t01_p2_pkg.GroundedQAAnswer(
        answer="وفق POL-02 وKB-02 وERR-409، يجب تدوير مفاتيح API كل 30 يوماً وتُلغى بعد 14 يوماً [POL-02].",
        claims=[
            sdc_t01_p2_pkg.CitedClaim(
                statement="بحسب POL-02 وKB-02 وERR-409 يجب تدوير المفاتيح كل 30 يوماً وتُلغى بعد 14 يوماً.",
                chunk_id="POL-02",
                verbatim_quote="يجب تدوير مفاتيح API الإنتاجية كل 30 يوماً، وتُلغى المفاتيح غير المستخدمة تلقائياً بعد 14 يوماً من الخمول.",
            )
        ],
        abstained=False,
    )
    verified = sdc_t01_p2_pkg.verify_grounded_answer(valid, ev_pol02)
    assert len(verified.claims) == 1

    # Genuine integer drift alongside POL-02 catches '60' (and NOT '02')
    drifted_int = sdc_t01_p2_pkg.GroundedQAAnswer(
        answer="وفق POL-02 يجب تدوير المفاتيح كل 60 يوماً [POL-02].",
        claims=[
            sdc_t01_p2_pkg.CitedClaim(
                statement="وفق POL-02 يجب تدوير المفاتيح كل 60 يوماً.",
                chunk_id="POL-02",
                verbatim_quote="يجب تدوير مفاتيح API الإنتاجية كل 30 يوماً",
            )
        ],
        abstained=False,
    )
    with pytest.raises(sdc_t01_p2_pkg.CitationVerificationError) as exc_int:
        sdc_t01_p2_pkg.verify_grounded_answer(drifted_int, ev_pol02)
    assert exc_int.value.code == "numeric_mismatch"
    assert "'60'" in str(exc_int.value)
    assert "'02'" not in str(exc_int.value)

    # Arabic-attached percentage drift ("و99.94%" vs "99.95%")
    drifted_pct = sdc_t01_p2_pkg.GroundedQAAnswer(
        answer="تلتزم المنصة بنسبة توافر و99.94% وزمن استجابة 15 دقيقة [POL-05].",
        claims=[
            sdc_t01_p2_pkg.CitedClaim(
                statement="تلتزم المنصة بنسبة توافر و99.94% وزمن استجابة 15 دقيقة.",
                chunk_id="POL-05",
                verbatim_quote="تلتزم المنصة بنسبة توافر شهري تبلغ 99.95% وزمن استجابة أقصى قدره 15 دقيقة",
            )
        ],
        abstained=False,
    )
    with pytest.raises(sdc_t01_p2_pkg.CitationVerificationError) as exc_pct:
        sdc_t01_p2_pkg.verify_grounded_answer(drifted_pct, ev_pol05)
    assert exc_pct.value.code == "numeric_mismatch"
    assert "99.94%" in str(exc_pct.value)

    # Eastern Arabic-Indic digits drift ("٦٠" vs "30")
    drifted_eastern = sdc_t01_p2_pkg.GroundedQAAnswer(
        answer="تُدوّر المفاتيح كل ٦٠ يوماً [POL-02].",
        claims=[
            sdc_t01_p2_pkg.CitedClaim(
                statement="يجب تدوير المفاتيح كل ٦٠ يوماً.",
                chunk_id="POL-02",
                verbatim_quote="يجب تدوير مفاتيح API الإنتاجية كل 30 يوماً",
            )
        ],
        abstained=False,
    )
    with pytest.raises(sdc_t01_p2_pkg.CitationVerificationError) as exc_east:
        sdc_t01_p2_pkg.verify_grounded_answer(drifted_eastern, ev_pol02)
    assert exc_east.value.code == "numeric_mismatch"


async def test_strict_pydantic_extra_forbid_and_grounding_invariants(
    sdc_t01_p2_pkg: Any, sdc_t01_p2_corpus_path: Path, sdc_t01_p2_cassette_path: Path
) -> None:
    """API rejects extra fields with HTTP 422, and GroundedQAAnswer enforces abstention/claim invariants."""
    with pytest.raises(ValidationError):
        sdc_t01_p2_pkg.GroundedQAAnswer(answer="إجابة بلا ادعاءات", claims=[], abstained=False)

    with pytest.raises(ValidationError):
        sdc_t01_p2_pkg.GroundedQAAnswer(answer="امتناع بلا سبب", claims=[], abstained=True, abstention_reason=None)

    app = sdc_t01_p2_pkg.create_app(
        corpus_path=sdc_t01_p2_corpus_path,
        cassette_path=sdc_t01_p2_cassette_path,
        force_offline=True,
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            bad = await client.post(
                "/v1/qa",
                json={"query": "ما سياسة مفاتيح API؟", "tenant_id": "public_org", "bypass_acl": True},
            )
            assert bad.status_code == 422


def test_dual_mode_banner_switches_cleanly_between_offline_vcr_and_live_api(
    sdc_t01_p2_pkg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runtime banner reports OFFLINE_VCR_CASSETTE when keyless and LIVE_API when OPENAI_API_KEY is set."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert "MODE=OFFLINE_VCR_CASSETTE" in sdc_t01_p2_pkg.build_runtime_mode_banner(force_offline=False)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-capstone-key")
    assert "MODE=LIVE_API" in sdc_t01_p2_pkg.build_runtime_mode_banner(force_offline=False)
    assert "MODE=OFFLINE_VCR_CASSETTE" in sdc_t01_p2_pkg.build_runtime_mode_banner(force_offline=True)


async def test_openai_strict_json_schema_compliance_in_export_and_wire_payload(
    sdc_t01_p2_pkg: Any, sdc_t01_p2_corpus_path: Path, sdc_t01_p2_cassette_path: Path
) -> None:
    """Exported & transmitted OpenAI strict JSON Schema requires every property (incl. defaults) with zero `default` keys."""
    import json as _json

    def _assert_strict_recursive(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                _assert_strict_recursive(item)
            return
        if not isinstance(node, dict):
            return
        assert "default" not in node, f"Strict OpenAI schema forbids 'default': {node}"
        if node.get("type") == "object" or "properties" in node:
            props = node.get("properties", {})
            assert node.get("additionalProperties") is False
            assert set(node.get("required", [])) == set(props.keys())
            for val in props.values():
                _assert_strict_recursive(val)
        for def_node in node.get("$defs", {}).values():
            _assert_strict_recursive(def_node)
        for key in ("items", "anyOf", "oneOf", "allOf"):
            if key in node:
                _assert_strict_recursive(node[key])

    schema = sdc_t01_p2_pkg.export_openai_strict_schema(sdc_t01_p2_pkg.GroundedQAAnswer)
    assert {"answer", "claims", "abstained", "abstention_reason"} == set(schema["required"])
    _assert_strict_recursive(schema)

    # Also verify the exact wire JSON payload sent by GroundedLLMProvider over httpx/respx
    app = sdc_t01_p2_pkg.create_app(
        corpus_path=sdc_t01_p2_corpus_path,
        cassette_path=sdc_t01_p2_cassette_path,
        force_offline=True,
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post(
                "/v1/qa",
                json={"query": "ما هي سياسة تدوير مفاتيح API؟", "tenant_id": "public_org"},
            )
            assert resp.status_code == 200
            vcr_calls = app.state.rag.provider.vcr_router._router.calls
            assert len(vcr_calls) == 1
            wire_body = _json.loads(vcr_calls[0].request.content.decode("utf-8"))
            fmt = wire_body["text"]["format"]
            assert fmt["strict"] is True
            _assert_strict_recursive(fmt["schema"])
            assert {"answer", "claims", "abstained", "abstention_reason"} == set(fmt["schema"]["required"])


async def test_golden_qa_evaluation_gate_passes_all_14_bilingual_cases(
    sdc_t01_p2_pkg: Any,
    sdc_t01_p2_golden_path: Path,
    sdc_t01_p2_corpus_path: Path,
    sdc_t01_p2_cassette_path: Path,
) -> None:
    """End-to-end ASGI Golden QA Eval Gate achieves Hit@3==1.0, Citation Precision==1.0, Abstention==1.0, Isolation==1.0."""
    report = await sdc_t01_p2_pkg.run_golden_eval_gate(
        golden_path=sdc_t01_p2_golden_path,
        corpus_path=sdc_t01_p2_corpus_path,
        cassette_path=sdc_t01_p2_cassette_path,
    )
    assert report.total_cases == 14
    assert report.hit_at_3 == 1.0
    assert report.mrr == 1.0
    assert report.citation_precision == 1.0
    assert report.abstention_accuracy == 1.0
    assert report.tenant_isolation_accuracy == 1.0
    assert report.failures == []
    assert report.gate_passed is True
