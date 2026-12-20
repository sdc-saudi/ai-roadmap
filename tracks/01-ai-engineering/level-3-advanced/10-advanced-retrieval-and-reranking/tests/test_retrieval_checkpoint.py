"""Proof-of-Build Checkpoint Tests for Track 01 / Station 10 (Advanced Retrieval & Reranking)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import numpy as np
import pytest
import respx
from pydantic import ValidationError


def test_arabic_normalization_and_bilingual_tokenization(retrieval_mod: Any) -> None:
    raw = "إيقَافُ الاشتِراكِ مُؤقّتاً لمدّة ٦٠ يوماً — رمز الخطأ ERR_409 و شهادة GH-300"
    norm = retrieval_mod.normalize_arabic(raw)
    assert "\u0640" not in norm
    assert "أ" not in norm and "إ" not in norm and "آ" not in norm
    assert "ة" not in norm
    assert "60" in norm

    toks = retrieval_mod.tokenize_bilingual(raw)
    assert "err_409" in toks
    assert "gh-300" in toks
    assert "60" in toks
    assert "اشتراك" in toks  # definite article stem extracted


def test_numpy_l2_normalization_and_qdrant_cosine_search(
    retrieval_mod: Any,
    benchmark_data: tuple[list[Any], list[Any], int],
    hybrid_retriever: Any,
) -> None:
    docs, _, dim = benchmark_data
    embedder = retrieval_mod.DeterministicMultilingualFixtureEmbedder(dim=dim)
    matrix = embedder.embed_documents(docs)
    assert matrix.shape == (len(docs), dim)
    norms = np.linalg.norm(matrix, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    dense_hits = hybrid_retriever.dense_search(
        "كيف أجمد حسابي مؤقتاً دون خسارة ملفاتي؟",
        top_n=3,
        tenant_acl="public",
    )
    assert dense_hits
    assert dense_hits[0][0] == "D05"


def test_tenant_acl_isolation_across_bm25_dense_and_rrf(hybrid_retriever: Any) -> None:
    finance_query = "تقرير تدقيق ميزانية الحوسبة السحابية GPU 48,000 ريال"
    pub_bm25 = [d for d, _ in hybrid_retriever.bm25_search(finance_query, top_n=5, tenant_acl="public")]
    pub_dense = [d for d, _ in hybrid_retriever.dense_search(finance_query, top_n=5, tenant_acl="public")]
    pub_rrf = [c.doc_id for c in hybrid_retriever.hybrid_rrf_search(finance_query, candidate_pool_size=5, tenant_acl="public")]
    assert "D12" not in pub_bm25
    assert "D12" not in pub_dense
    assert "D12" not in pub_rrf

    fin_rrf = [c.doc_id for c in hybrid_retriever.hybrid_rrf_search(finance_query, candidate_pool_size=5, tenant_acl="finance")]
    assert fin_rrf == ["D12"]


def test_reciprocal_rank_fusion_exact_math_and_weights(retrieval_mod: Any) -> None:
    fused = retrieval_mod.reciprocal_rank_fusion([["D1", "D2", "D3"], ["D2", "D1", "D4"]], k=60)
    score_map = dict(fused)
    expected = (1.0 / 61.0) + (1.0 / 62.0)
    assert score_map["D1"] == pytest.approx(expected, rel=1e-6)
    assert score_map["D2"] == pytest.approx(expected, rel=1e-6)
    assert score_map["D1"] > score_map["D3"]

    weighted = retrieval_mod.reciprocal_rank_fusion([["D1", "D2"], ["D2", "D1"]], k=60, weights=(2.0, 1.0))
    assert weighted[0][0] == "D1"

    with pytest.raises(ValueError):
        retrieval_mod.reciprocal_rank_fusion([["D1"]], k=0)


def test_bm25_vs_dense_complementary_strengths_and_hybrid_recovery(
    hybrid_retriever: Any,
    benchmark_data: tuple[list[Any], list[Any], int],
) -> None:
    _, queries, _ = benchmark_data
    by_id = {q.query_id: q for q in queries}

    # Exact error code query (Q1: ERR_409): BM25 puts D10 at rank 1 even when Dense ranks D09 above D10
    q1 = by_id["Q1"]
    bm25_q1 = [d for d, _ in hybrid_retriever.bm25_search(q1.query, top_n=5)]
    dense_q1 = [d for d, _ in hybrid_retriever.dense_search(q1.query, top_n=5, preset_query_vector=q1.query_vector)]
    rrf_q1 = [c.doc_id for c in hybrid_retriever.hybrid_rrf_search(q1.query, candidate_pool_size=5, preset_query_vector=q1.query_vector)]
    assert bm25_q1[0] == "D10"
    assert dense_q1[0] != "D10"
    assert rrf_q1[0] == "D10"

    # Arabic synonym query (Q2): BM25 misses D05 while Dense & Hybrid RRF retrieve D05 at rank 1
    q2 = by_id["Q2"]
    bm25_q2 = [d for d, _ in hybrid_retriever.bm25_search(q2.query, top_n=5)]
    dense_q2 = [d for d, _ in hybrid_retriever.dense_search(q2.query, top_n=5, preset_query_vector=q2.query_vector)]
    rrf_q2 = [c.doc_id for c in hybrid_retriever.hybrid_rrf_search(q2.query, candidate_pool_size=5, preset_query_vector=q2.query_vector)]
    assert "D05" not in bm25_q2
    assert dense_q2[0] == "D05"
    assert rrf_q2[0] == "D05"


def test_cohere_rerank_v2_respx_contract_and_wire_payload(
    retrieval_mod: Any,
    hybrid_retriever: Any,
    offline_reranker: Any,
    benchmark_data: tuple[list[Any], list[Any], int],
) -> None:
    _, queries, _ = benchmark_data
    q4 = next(q for q in queries if q.query_id == "Q4")
    stage1 = hybrid_retriever.hybrid_rrf_search(
        q4.query,
        candidate_pool_size=6,
        preset_query_vector=q4.query_vector,
    )
    # Distractor D07 outranks true TLS doc D08 in Stage-1 RRF
    assert stage1[0].doc_id == "D07"

    captured: list[dict[str, Any]] = []
    original_handler = offline_reranker._build_offline_vcr_response

    def _spy(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return original_handler(request)

    with respx.MockRouter(assert_all_called=True) as router:
        router.post(retrieval_mod.COHERE_RERANK_V2_URL).mock(side_effect=_spy)
        docs_payload = [hybrid_retriever.doc_map[c.doc_id].contextual_text for c in stage1]
        with httpx.Client() as client:
            resp = client.post(
                retrieval_mod.COHERE_RERANK_V2_URL,
                json={"model": "rerank-v3.5", "query": q4.query, "documents": docs_payload, "top_n": 3},
            )
            parsed = retrieval_mod.CohereRerankResponse.model_validate(resp.json())

    assert len(captured) == 1
    assert captured[0]["model"] == "rerank-v3.5"
    assert captured[0]["top_n"] == 3
    assert parsed.results[0].relevance_score > 0.9

    reranked, lat_ms = offline_reranker.rerank(q4.query, stage1, hybrid_retriever.doc_map, top_k=3)
    assert reranked[0].doc_id == "D08"
    assert reranked[0].rerank_score is not None and reranked[0].rerank_score > 0.9
    assert lat_ms > 0.0


def test_stage2_cross_encoder_strictly_improves_ndcg_and_mrr_over_stage1(retrieval_mod: Any) -> None:
    report = retrieval_mod.run_two_stage_benchmark(
        k_eval=5,
        candidate_pool_size=8,
        latency_budget_ms=150.0,
        force_offline=True,
    )
    by_stage = {st.stage_name: st for st in report.stages}
    bm25 = by_stage["BM25-Only (Arabic Norm)"]
    dense = by_stage["Dense-Only (Qdrant Cosine)"]
    rrf = by_stage["Stage-1 Hybrid RRF (k=60)"]
    rerank = by_stage["Stage-2 Hybrid RRF + Cross-Encoder"]

    assert rrf.ndcg_at_k > bm25.ndcg_at_k
    assert rrf.ndcg_at_k > dense.ndcg_at_k
    assert rerank.ndcg_at_k > rrf.ndcg_at_k
    assert rerank.mrr > rrf.mrr
    assert report.ndcg_gain_over_rrf > 0.0
    assert report.mrr_gain_over_rrf > 0.0
    assert rerank.within_latency_budget is True


def test_ir_metrics_ndcg_mrr_recall_exact_values(retrieval_mod: Any) -> None:
    grades = {"A": 3, "B": 1}
    assert retrieval_mod.compute_ndcg_at_k(["A", "B", "C"], grades, k=3) == 1.0
    assert retrieval_mod.compute_ndcg_at_k(["B", "A", "C"], grades, k=3) < 1.0
    assert retrieval_mod.compute_ndcg_at_k(["X", "Y"], grades, k=2) == 0.0

    assert retrieval_mod.compute_mrr(["A", "B"], grades) == 1.0
    assert retrieval_mod.compute_mrr(["B", "A"], grades) == 0.5
    assert retrieval_mod.compute_mrr(["X", "Y"], grades) == 0.0
    assert retrieval_mod.compute_recall_at_k(["B", "A"], grades, k=2) == 1.0


def test_latency_budget_and_candidate_pool_guardrails(
    retrieval_mod: Any,
    hybrid_retriever: Any,
    offline_reranker: Any,
) -> None:
    with pytest.raises(ValueError, match="candidate_pool_size"):
        hybrid_retriever.hybrid_rrf_search("ERR_409", candidate_pool_size=100)

    # Tight budget (60 ms) flags SLA breach for Stage-2 reranking while Stage-1 passes
    tight_report = retrieval_mod.run_two_stage_benchmark(
        k_eval=5,
        candidate_pool_size=8,
        latency_budget_ms=60.0,
        force_offline=True,
    )
    assert tight_report.stages[2].within_latency_budget is True
    assert tight_report.stages[3].within_latency_budget is False

    # Larger candidate pool strictly increases estimated Stage-2 latency
    assert offline_reranker.estimate_stage2_latency_ms(20) > offline_reranker.estimate_stage2_latency_ms(8)


def test_pydantic_v2_strict_contracts_forbid_extra_fields(retrieval_mod: Any) -> None:
    with pytest.raises(ValidationError):
        retrieval_mod.RetrievalDocument(
            doc_id="D99",
            title="Test",
            section="Sec",
            text="Body",
            undeclared_field="should_fail",
        )

    with pytest.raises(ValidationError):
        retrieval_mod.BenchmarkQuery(
            query_id="QX",
            query="invalid grade",
            category="exact_code",
            relevance_grades={"D01": 5},
        )


def test_dual_mode_banner_switches_cleanly_with_cohere_key(
    retrieval_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    offline_banner = retrieval_mod.build_runtime_mode_banner(force_offline=False)
    assert offline_banner.startswith("MODE=OFFLINE_VCR_CASSETTE")

    monkeypatch.setenv("COHERE_API_KEY", "test-live-key-placeholder")
    live_banner = retrieval_mod.build_runtime_mode_banner(force_offline=False)
    assert live_banner.startswith("MODE=LIVE_API")
    assert retrieval_mod.build_runtime_mode_banner(force_offline=True).startswith("MODE=OFFLINE_VCR_CASSETTE")


def test_cli_main_executes_cleanly(retrieval_mod: Any, capsys: pytest.CaptureFixture[str]) -> None:
    rc = retrieval_mod.main()
    captured = capsys.readouterr().out
    assert rc == 0
    assert "MODE=OFFLINE_VCR_CASSETTE" in captured
    assert "Stage-2 Hybrid RRF + Cross-Encoder" in captured
