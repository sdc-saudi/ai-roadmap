"""Proof-of-Build Checkpoint for Track 01 / Station 08 (RAG Pipelines & Citations).

Pass Thresholds:
- Hit@3 >= 0.85 across bilingual Arabic/English eval queries
- Citation Precision == 1.00 (100% rejection of fabricated IDs, swapped/ungrounded quotes, numeric drift)
- Zero false positives when valid chunk_ids (e.g., KB-02) or hyphenated identifiers appear in claim.statement
- Abstention Accuracy == 1.00 on out-of-domain queries (cos == 0.0, LLM never invoked)
- Total offline CI runtime < 5s (zero network calls or HuggingFace downloads)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from pydantic import ValidationError


class _SpyFixtureLLM:
    """Explicit deterministic test stub recording invocation count and returning controlled payloads."""

    def __init__(self, responses: dict[str, Any]) -> None:
        self._responses = responses
        self.call_count = 0

    def generate_grounded(self, query: str, retrieved: Sequence[Any]) -> Any:
        self.call_count += 1
        return self._responses[query]


def test_pydantic_schema_enforces_grounding_and_abstention_invariants(rag_mod: Any) -> None:
    """Non-abstained responses require claims; abstained responses forbid claims and require a reason."""
    GroundedRAGResponse = rag_mod.GroundedRAGResponse
    CitedClaim = rag_mod.CitedClaim

    with pytest.raises(ValidationError):
        GroundedRAGResponse(answer="إجابة بلا استشهادات", claims=[], abstained=False)

    with pytest.raises(ValidationError):
        GroundedRAGResponse(
            answer="امتنعت ولكن أرفقت استشهاداً",
            claims=[
                CitedClaim(
                    statement="ادعاء غير مسموح عند الامتناع.",
                    chunk_id="KB-01",
                    verbatim_quote="يجب تثبيت الحزم عبر ملف uv.lock",
                )
            ],
            abstained=True,
            abstention_reason="missing_evidence",
        )

    with pytest.raises(ValidationError):
        GroundedRAGResponse(answer="امتناع بلا سبب", claims=[], abstained=True, abstention_reason=None)


def test_bilingual_ar_en_mixed_query_retrieves_and_verifies(
    rag_mod: Any, bilingual_corpus: list[Any], test_embedder: Any
) -> None:
    """Mixed Arabic/English policy query retrieves KB-02 in Top-3 and passes multi-layer verification."""
    retriever = rag_mod.HybridQdrantRetriever(bilingual_corpus, test_embedder)
    query = "ما هي سياسة تدوير مفاتيح API ومتى تُلغى تلقائياً؟"
    valid_resp = rag_mod.GroundedRAGResponse(
        answer="تُدوّر مفاتيح API كل 30 يوماً وتُلغى تلقائياً بعد 14 يوماً من عدم الاستخدام [KB-02].",
        claims=[
            rag_mod.CitedClaim(
                statement="يجب تدوير مفاتيح API كل 30 يوماً وتُلغى تلقائياً بعد 14 يوماً.",
                chunk_id="KB-02",
                verbatim_quote="يجب تدوير مفاتيح API كل 30 يوماً وتُلغى المفاتيح غير المستخدمة تلقائياً بعد 14 يوماً.",
            )
        ],
        abstained=False,
    )
    spy_llm = _SpyFixtureLLM({query: valid_resp})
    rag = rag_mod.GroundedRAGPipeline(retriever, spy_llm)

    result = rag.answer(query, top_k=3)
    assert result.abstained is False
    assert result.claims[0].chunk_id == "KB-02"
    assert spy_llm.call_count == 1


def test_hybrid_rrf_bilingual_hit_at_3_and_arabic_synonyms(
    rag_mod: Any, full_kb_corpus: list[Any], test_embedder: Any
) -> None:
    """Hybrid BM25+Qdrant RRF achieves Hit@3 >= 0.85 across Arabic synonyms, exact error codes, and EN/AR mix."""
    retriever = rag_mod.HybridQdrantRetriever(full_kb_corpus, test_embedder)
    eval_cases = [
        ("ما هي سياسة تدوير مفاتيح API ومتى تُلغى تلقائياً؟", "KB-02"),
        ("كيف أجمد حسابي مؤقتاً دون فقدان البيانات؟", "KB-03"),
        ("ما سياسة النسخ الاحتياطي لقواعد PostgreSQL؟", "KB-04"),
        ("ما نسبة التوافر الشهري وزمن الاستجابة لحوادث P1؟", "KB-05"),
        ("أين تُخزّن بيانات العملاء وفق سياسة PDPL؟", "KB-06"),
        ("ما معنى الخطأ ERR_409 وما حد الطلبات للخطأ ERR_429؟", "KB-07"),
    ]
    hits = 0
    for query, expected_id in eval_cases:
        retrieved = retriever.retrieve(query, top_k=3, tenant_acl="public")
        retrieved_ids = [item.chunk.chunk_id for item in retrieved]
        if expected_id in retrieved_ids:
            hits += 1

    hit_at_3 = hits / len(eval_cases)
    assert hit_at_3 >= 0.85, f"Expected Hit@3 >= 0.85, got {hit_at_3:.2f}"
    assert hit_at_3 == 1.0


def test_out_of_domain_query_abstains_with_zero_cosine_and_llm_never_called(
    rag_mod: Any, full_kb_corpus: list[Any], test_embedder: Any
) -> None:
    """Out-of-domain query produces cos == 0.0 against all chunks, abstains cleanly, and never invokes LLM."""
    ood_query = "ما سعر تذكرة القطار من الرياض إلى الدمام غداً؟"

    # Explicitly verify orthogonal OOD cosine similarity == 0.0 against every corpus chunk
    chunk_vecs = test_embedder.embed([c.contextual_text for c in full_kb_corpus])
    ood_vec = test_embedder.embed([ood_query])[0]
    for vec in chunk_vecs:
        cos_sim = sum(a * b for a, b in zip(vec, ood_vec, strict=True))
        assert cos_sim == pytest.approx(0.0, abs=1e-9)

    retriever = rag_mod.HybridQdrantRetriever(full_kb_corpus, test_embedder)
    spy_llm = _SpyFixtureLLM({})
    rag = rag_mod.GroundedRAGPipeline(retriever, spy_llm)

    result = rag.answer(ood_query, top_k=3)
    assert result.abstained is True
    assert result.claims == []
    assert result.abstention_reason == "no_retrieved_evidence_above_threshold"
    assert spy_llm.call_count == 0


def test_rejects_fabricated_citation_doc_99_and_fails_closed(
    rag_mod: Any, bilingual_corpus: list[Any], test_embedder: Any
) -> None:
    """Fabricated chunk_id [doc_99] raises fabricated_chunk_id and converts to safe abstention when fail_closed=True."""
    retrieved = [rag_mod.RetrievedChunk(chunk=bilingual_corpus[1], rrf_score=0.032)]
    bad_resp = rag_mod.GroundedRAGResponse(
        answer="تُدوّر المفاتيح كل 30 يوماً [doc_99].",
        claims=[
            rag_mod.CitedClaim(
                statement="تُدوّر المفاتيح كل 30 يوماً.",
                chunk_id="doc_99",
                verbatim_quote="يجب تدوير مفاتيح API كل 30 يوماً",
            )
        ],
        abstained=False,
    )
    with pytest.raises(rag_mod.CitationVerificationError) as exc_info:
        rag_mod.verify_grounded_response(bad_resp, retrieved)
    assert exc_info.value.code == "fabricated_chunk_id"

    retriever = rag_mod.HybridQdrantRetriever(bilingual_corpus, test_embedder)
    query = "ما مدة تدوير مفاتيح API؟"
    rag = rag_mod.GroundedRAGPipeline(retriever, _SpyFixtureLLM({query: bad_resp}))
    safe = rag.answer(query, fail_closed_on_violation=True)
    assert safe.abstained is True
    assert safe.claims == []
    assert safe.abstention_reason == "verification_failed:fabricated_chunk_id"


def test_rejects_fabricated_and_quote_swap_mismatch_with_valid_chunk_id(
    rag_mod: Any, bilingual_corpus: list[Any]
) -> None:
    """Both fabricated quotes and cross-chunk quote swaps under a valid chunk_id raise ungrounded_quote."""
    retrieved = [
        rag_mod.RetrievedChunk(chunk=bilingual_corpus[1], rrf_score=0.032),  # KB-02
        rag_mod.RetrievedChunk(chunk=bilingual_corpus[2], rrf_score=0.016),  # KB-03
    ]

    # (a) Fabricated verbatim quote under valid chunk_id KB-02
    fake_quote = rag_mod.GroundedRAGResponse(
        answer="يُسمح برفع مفاتيح API على GitHub العام [KB-02].",
        claims=[
            rag_mod.CitedClaim(
                statement="يُسمح برفع مفاتيح API على GitHub العام.",
                chunk_id="KB-02",
                verbatim_quote="يُسمح برفع مفاتيح API على GitHub العام دون قيود",
            )
        ],
        abstained=False,
    )
    with pytest.raises(rag_mod.CitationVerificationError) as exc_fake:
        rag_mod.verify_grounded_response(fake_quote, retrieved)
    assert exc_fake.value.code == "ungrounded_quote"

    # (b) Quote-swap attack: real verbatim quote from KB-03 falsely attributed to KB-02
    swapped_quote = rag_mod.GroundedRAGResponse(
        answer="يمكن إيقاف الاشتراك مؤقتاً لمدة 60 يوماً [KB-02].",
        claims=[
            rag_mod.CitedClaim(
                statement="يمكن إيقاف الاشتراك مؤقتاً لمدة 60 يوماً.",
                chunk_id="KB-02",
                verbatim_quote="يمكن للعميل إيقاف الاشتراك مؤقتاً لمدة تصل إلى 60 يوماً دون فقدان بياناته.",
            )
        ],
        abstained=False,
    )
    with pytest.raises(rag_mod.CitationVerificationError) as exc_swap:
        rag_mod.verify_grounded_response(swapped_quote, retrieved)
    assert exc_swap.value.code == "ungrounded_quote"


def test_rejects_numeric_drift_integers_percentages_and_arabic_attached_numbers(
    rag_mod: Any, full_kb_corpus: list[Any], test_embedder: Any
) -> None:
    """Verifier catches integer drift (30 vs 60), percentage drift (90% vs 45%), Arabic 'و99.94%', and Eastern digits."""
    kb_map = {c.chunk_id: c for c in full_kb_corpus}
    retriever = rag_mod.HybridQdrantRetriever(full_kb_corpus, test_embedder)

    # 1. Integer drift: 30 -> 60 (plus fail-closed fallback verification)
    query = "ما مدة تدوير مفاتيح API؟"
    tampered_int = rag_mod.GroundedRAGResponse(
        answer="يجب تدوير مفاتيح API كل 60 يوماً [KB-02].",
        claims=[
            rag_mod.CitedClaim(
                statement="يجب تدوير مفاتيح API كل 60 يوماً.",
                chunk_id="KB-02",
                verbatim_quote="يجب تدوير مفاتيح API كل 30 يوماً",
            )
        ],
        abstained=False,
    )
    rag = rag_mod.GroundedRAGPipeline(retriever, _SpyFixtureLLM({query: tampered_int}))
    with pytest.raises(rag_mod.CitationVerificationError) as exc_int:
        rag.answer(query, fail_closed_on_violation=False)
    assert exc_int.value.code == "numeric_mismatch"

    safe_fallback = rag.answer(query, fail_closed_on_violation=True)
    assert safe_fallback.abstained is True
    assert safe_fallback.claims == []
    assert safe_fallback.abstention_reason == "verification_failed:numeric_mismatch"

    # 2. Percentage drift: 45% in source vs 90% in claim
    pct_chunk = rag_mod.KnowledgeChunk(
        chunk_id="KB-99",
        doc_title="تقرير كلفة التخزين المؤقت",
        section="النتائج",
        text="خفض التخزين المؤقت للموجه تكلفة الإدخال بنسبة 45% خلال الربع الأول.",
    )
    pct_retrieved = [rag_mod.RetrievedChunk(chunk=pct_chunk, rrf_score=0.032)]
    tampered_pct = rag_mod.GroundedRAGResponse(
        answer="خفض التخزين المؤقت الكلفة بنسبة 90% [KB-99].",
        claims=[
            rag_mod.CitedClaim(
                statement="خفض التخزين المؤقت تكلفة الإدخال بنسبة 90%.",
                chunk_id="KB-99",
                verbatim_quote="خفض التخزين المؤقت للموجه تكلفة الإدخال بنسبة 45%",
            )
        ],
        abstained=False,
    )
    with pytest.raises(rag_mod.CitationVerificationError) as exc_pct:
        rag_mod.verify_grounded_response(tampered_pct, pct_retrieved)
    assert exc_pct.value.code == "numeric_mismatch"

    # 3. Arabic conjunction attached directly to drifted percentage: "و99.94%" vs source "99.95%"
    sla_retrieved = [rag_mod.RetrievedChunk(chunk=kb_map["KB-05"], rrf_score=0.032)]
    tampered_ar_pct = rag_mod.GroundedRAGResponse(
        answer="تلتزم المنصة بنسبة توافر و99.94% وزمن استجابة 15 دقيقة [KB-05].",
        claims=[
            rag_mod.CitedClaim(
                statement="تلتزم المنصة بنسبة توافر و99.94% وزمن استجابة 15 دقيقة.",
                chunk_id="KB-05",
                verbatim_quote="تلتزم المنصة بنسبة توافر شهري تبلغ 99.95% وزمن استجابة أقصى قدره 15 دقيقة",
            )
        ],
        abstained=False,
    )
    with pytest.raises(rag_mod.CitationVerificationError) as exc_ar:
        rag_mod.verify_grounded_response(tampered_ar_pct, sla_retrieved)
    assert exc_ar.value.code == "numeric_mismatch"
    assert "99.94%" in str(exc_ar.value)

    # 4. Eastern Arabic-Indic digits drift: "٦٠ يوماً" vs source "30 يوماً"
    kb02_retrieved = [rag_mod.RetrievedChunk(chunk=kb_map["KB-02"], rrf_score=0.032)]
    tampered_eastern = rag_mod.GroundedRAGResponse(
        answer="يجب تدوير مفاتيح API كل ٦٠ يوماً [KB-02].",
        claims=[
            rag_mod.CitedClaim(
                statement="يجب تدوير مفاتيح API كل ٦٠ يوماً.",
                chunk_id="KB-02",
                verbatim_quote="يجب تدوير مفاتيح API كل 30 يوماً",
            )
        ],
        abstained=False,
    )
    with pytest.raises(rag_mod.CitationVerificationError) as exc_east:
        rag_mod.verify_grounded_response(tampered_eastern, kb02_retrieved)
    assert exc_east.value.code == "numeric_mismatch"


def test_refinement1_chunk_id_in_claim_statement_does_not_trigger_numeric_mismatch(
    rag_mod: Any, full_kb_corpus: list[Any]
) -> None:
    """Regression test (Refinement 1): mentioning KB-02 or hyphenated IDs inside claim.statement must NOT false-fail."""
    kb_map = {c.chunk_id: c for c in full_kb_corpus}
    retrieved = [
        rag_mod.RetrievedChunk(chunk=kb_map["KB-02"], rrf_score=0.032),
        rag_mod.RetrievedChunk(chunk=kb_map["KB-06"], rrf_score=0.016),
    ]

    # Valid claim mentioning KB-02, [KB-02], Arabic-attached وKB-02, and hyphenated identifier ERR-409
    valid_with_ids = rag_mod.GroundedRAGResponse(
        answer="بحسب الوثيقة KB-02 [KB-02]، يجب تدوير مفاتيح API كل 30 يوماً وتُلغى بعد 14 يوماً.",
        claims=[
            rag_mod.CitedClaim(
                statement="بحسب الوثيقة KB-02 و[KB-02] وKB-02 ورمز ERR-409، يجب تدوير مفاتيح API كل 30 يوماً وتُلغى بعد 14 يوماً.",
                chunk_id="KB-02",
                verbatim_quote="يجب تدوير مفاتيح API كل 30 يوماً وتُلغى المفاتيح غير المستخدمة تلقائياً بعد 14 يوماً.",
            ),
            rag_mod.CitedClaim(
                statement="بحسب KB-06، تُخزّن البيانات بمعيار AES-256 في sa-central-1 وتُحذف بعد 90 يوماً.",
                chunk_id="KB-06",
                verbatim_quote="تُخزّن بيانات العملاء مشفرة بمعيار AES-256 داخل المنطقة السحابية السعودية sa-central-1 وتُحذف سجلات المحادثات تلقائياً بعد 90 يوماً.",
            ),
        ],
        abstained=False,
    )
    verified = rag_mod.verify_grounded_response(valid_with_ids, retrieved)
    assert len(verified.claims) == 2

    # Simultaneously prove that a genuine numeric drift alongside KB-02 IS still caught on '60' (not '02')
    drifted_with_id = rag_mod.GroundedRAGResponse(
        answer="بحسب KB-02، يجب تدوير مفاتيح API كل 60 يوماً.",
        claims=[
            rag_mod.CitedClaim(
                statement="بحسب KB-02، يجب تدوير مفاتيح API كل 60 يوماً.",
                chunk_id="KB-02",
                verbatim_quote="يجب تدوير مفاتيح API كل 30 يوماً",
            )
        ],
        abstained=False,
    )
    with pytest.raises(rag_mod.CitationVerificationError) as exc_info:
        rag_mod.verify_grounded_response(drifted_with_id, retrieved)
    assert exc_info.value.code == "numeric_mismatch"
    assert "'60'" in str(exc_info.value)
    assert "'02'" not in str(exc_info.value)


def test_recorded_cassette_fixture_and_adversarial_payloads(
    rag_mod: Any, full_kb_corpus: list[Any], test_embedder: Any, cassette_provider: Any
) -> None:
    """End-to-end integration test against real kb_corpus.json and recorded_llm_cassette.json fixtures."""
    retriever = rag_mod.HybridQdrantRetriever(full_kb_corpus, test_embedder)
    rag = rag_mod.GroundedRAGPipeline(retriever, cassette_provider)

    for query, expected_id in [
        ("ما هي سياسة تدوير مفاتيح API ومتى تُلغى تلقائياً؟", "KB-02"),
        ("كيف أجمد حسابي مؤقتاً دون فقدان البيانات؟", "KB-03"),
        ("ما معنى الخطأ ERR_409 وما حد الطلبات للخطأ ERR_429؟", "KB-07"),
        ("ما نسبة التوافر الشهري وزمن الاستجابة لحوادث P1؟", "KB-05"),
    ]:
        res = rag.answer(query, top_k=3, tenant_acl="public")
        assert res.abstained is False
        assert res.claims[0].chunk_id == expected_id

    # Verify all 4 recorded adversarial cassette payloads are strictly rejected
    kb_map = {c.chunk_id: c for c in full_kb_corpus}
    retrieved_set = [
        rag_mod.RetrievedChunk(chunk=kb_map["KB-02"], rrf_score=0.032),
        rag_mod.RetrievedChunk(chunk=kb_map["KB-05"], rrf_score=0.025),
    ]
    expected_codes = {
        "fabricated_doc_99": "fabricated_chunk_id",
        "numeric_drift_90_days": "numeric_mismatch",
        "arabic_attached_percentage_drift": "numeric_mismatch",
        "quote_swap_mismatch": "ungrounded_quote",
    }
    for payload_name, expected_code in expected_codes.items():
        payload = cassette_provider.get_adversarial_payload(payload_name)
        with pytest.raises(rag_mod.CitationVerificationError) as exc_info:
            rag_mod.verify_grounded_response(payload, retrieved_set)
        assert exc_info.value.code == expected_code


def test_qdrant_tenant_acl_filtering_isolates_restricted_chunks(
    rag_mod: Any, full_kb_corpus: list[Any], test_embedder: Any, cassette_provider: Any
) -> None:
    """Qdrant payload filtering + BM25 ACL guard prevents finance-restricted KB-08 leakage to public callers."""
    retriever = rag_mod.HybridQdrantRetriever(full_kb_corpus, test_embedder)
    rag = rag_mod.GroundedRAGPipeline(retriever, cassette_provider)
    finance_query = "من يحق له الوصول إلى تقارير التدقيق المالي؟"

    public_hits = retriever.retrieve(finance_query, top_k=5, tenant_acl="public")
    assert all(h.chunk.chunk_id != "KB-08" for h in public_hits)

    public_resp = rag.answer(finance_query, top_k=3, tenant_acl="public")
    assert public_resp.abstained is True

    finance_resp = rag.answer(finance_query, top_k=3, tenant_acl="finance")
    assert finance_resp.abstained is False
    assert finance_resp.claims[0].chunk_id == "KB-08"
