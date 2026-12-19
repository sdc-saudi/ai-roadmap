"""Proof-of-Build Checkpoint for Track 01 / Station 06 (Embeddings & Semantic Search).

Verifies:
- Real Arabic orthographic normalization (alef/yaa/taa-marbuta, tashkeel, tatweel, Eastern digits)
- Unit-norm L2 geometry & equivalence between cosine similarity and dot product in NumPy
- Pure Arabic synonyms: BM25 scores 0.0 while Dense Cosine retrieves Rank #1
- Cross-lingual AR <-> EN retrieval: BM25 scores 0.0 while Dense Cosine retrieves Rank #1
- Exact identifier / policy-code queries (POL-409, ERR-503, POL-704): BM25 beats Dense; Hybrid RRF wins overall
- Matryoshka Representation Learning (MRL) truncation (256 -> 128 -> 64 -> 32 -> 16) with L2 re-norm & RAM curve
- Dual-Mode runtime banner + OpenAI `/v1/embeddings` HTTPX contract via respx
- Strict Pydantic v2 schema validation & fixture cleanliness (zero .md files inside fixtures/)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import respx
from pydantic import ValidationError


def test_arabic_orthographic_normalization_and_code_tokenization(sdc_t01_s06_search_mod: Any) -> None:
    """Normalizer unifies alef/yaa/taa-marbuta, strips tashkeel/tatweel, maps digits, and keeps policy codes."""
    raw = "إِيقَافُ الاشتـراكِ فَوْراً — سياسة POL-409 خلال ٦٠ يوماً على خادمة أَمنيّة"
    norm = sdc_t01_s06_search_mod.normalize_arabic_text(raw)
    assert "أ" not in norm and "إ" not in norm and "آ" not in norm
    assert "ة" not in norm and "ى" not in norm and "\u0640" not in norm
    assert "60" in norm
    assert "pol-409" in norm

    tokens = sdc_t01_s06_search_mod.tokenize_bilingual(raw)
    assert "pol-409" in tokens
    assert "ايقاف" in tokens
    assert "الاشتراك" in tokens


def test_unit_norm_vectors_and_dot_product_cosine_equivalence(
    sdc_t01_s06_search_mod: Any, sdc_t01_s06_fixture_path: Path
) -> None:
    """Fixture vectors are 256-dim float32 unit vectors where dot(a, b) == cosine_similarity(a, b)."""
    docs, _queries, embedder = sdc_t01_s06_search_mod.load_benchmark_fixture(sdc_t01_s06_fixture_path)
    mat = embedder.embed([d.full_text for d in docs])
    assert mat.shape == (len(docs), 256)
    norms = np.linalg.norm(mat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    # Verify dot product equals explicit cosine formula on arbitrary pair
    a, b = mat[0], mat[1]
    dot_val = float(np.dot(a, b))
    cos_val = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert dot_val == pytest.approx(cos_val, abs=1e-6)


def test_arabic_synonyms_bm25_scores_zero_while_dense_retrieves_rank_1(
    sdc_t01_s06_search_mod: Any, sdc_t01_s06_fixture_path: Path
) -> None:
    """On pure Arabic synonyms (e.g., تجميد الحساب vs إيقاف الاشتراك), BM25 scores 0.0 while Dense nails Rank #1."""
    docs, queries, embedder = sdc_t01_s06_search_mod.load_benchmark_fixture(sdc_t01_s06_fixture_path)
    bm25 = sdc_t01_s06_search_mod.ArabicBM25Index(docs)
    dense = sdc_t01_s06_search_mod.DenseCosineIndex(docs, embedder, active_dim=256)

    syn_queries = [q for q in queries if q.category == "arabic_synonym"]
    assert len(syn_queries) >= 3
    for q in syn_queries:
        assert bm25.score_for_doc(q.query, q.expected_doc_id) == 0.0
        dense_hits = dense.search(q.query, top_k=3)
        assert dense_hits[0].doc_id == q.expected_doc_id
        assert dense_hits[0].score > 0.70


def test_cross_lingual_ar_en_retrieval_dense_beats_bm25(
    sdc_t01_s06_search_mod: Any, sdc_t01_s06_fixture_path: Path
) -> None:
    """Arabic queries retrieve English docs and English queries retrieve Arabic docs with Dense Rank #1 (BM25=0.0)."""
    docs, queries, embedder = sdc_t01_s06_search_mod.load_benchmark_fixture(sdc_t01_s06_fixture_path)
    bm25 = sdc_t01_s06_search_mod.ArabicBM25Index(docs)
    dense = sdc_t01_s06_search_mod.DenseCosineIndex(docs, embedder, active_dim=256)

    xl_queries = [q for q in queries if q.category == "cross_lingual"]
    assert len(xl_queries) >= 4
    for q in xl_queries:
        assert bm25.score_for_doc(q.query, q.expected_doc_id) == 0.0
        hits = dense.search(q.query, top_k=3)
        assert hits[0].doc_id == q.expected_doc_id


def test_exact_policy_codes_bm25_beats_dense_and_hybrid_rrf_wins_overall(
    sdc_t01_s06_search_mod: Any, sdc_t01_s06_fixture_path: Path
) -> None:
    """BM25 dominates opaque codes (POL-409, ERR-503, POL-704) where Dense misses Rank #1; Hybrid RRF wins overall."""
    report = sdc_t01_s06_search_mod.run_side_by_side_benchmark(sdc_t01_s06_fixture_path, force_offline=True)
    by_cat = {row.category: row for row in report.by_category}

    assert by_cat["exact_code"].bm25_recall_at_1 == 1.0
    assert by_cat["exact_code"].dense_recall_at_1 < by_cat["exact_code"].bm25_recall_at_1
    assert by_cat["exact_code"].hybrid_recall_at_1 == 1.0

    # Hybrid RRF strictly dominates both standalone retrievers overall
    assert report.overall_hybrid_recall_at_1 == 1.0
    assert report.overall_hybrid_recall_at_3 == 1.0
    assert report.overall_hybrid_recall_at_1 > report.overall_bm25_recall_at_1
    assert report.overall_hybrid_recall_at_1 > report.overall_dense_recall_at_1


def test_matryoshka_truncation_preserves_unit_norm_and_shows_ram_vs_quality_curve(
    sdc_t01_s06_search_mod: Any, sdc_t01_s06_fixture_path: Path
) -> None:
    """Truncating 256 -> 128 -> 64 -> 32 -> 16 re-normalizes L2 and reveals realistic RAM savings vs MRR trade-off."""
    docs, queries, embedder = sdc_t01_s06_search_mod.load_benchmark_fixture(sdc_t01_s06_fixture_path)
    full_mat = embedder.embed([d.full_text for d in docs])

    for dim in (128, 64, 32, 16):
        trunc = sdc_t01_s06_search_mod.truncate_and_renormalize(full_mat, dim)
        assert trunc.shape == (len(docs), dim)
        assert np.allclose(np.linalg.norm(trunc, axis=1), 1.0, atol=1e-5)

    curve = sdc_t01_s06_search_mod.evaluate_matryoshka_truncation(
        docs, queries, embedder, dims=(256, 128, 64, 32, 16), top_k=3
    )
    by_dim = {row.dim: row for row in curve}
    assert by_dim[256].bytes_per_vector == 1024 and by_dim[256].ram_savings_pct == 0.0
    assert by_dim[128].bytes_per_vector == 512 and by_dim[128].ram_savings_pct == 50.0
    assert by_dim[64].bytes_per_vector == 256 and by_dim[64].ram_savings_pct == 75.0
    assert by_dim[32].bytes_per_vector == 128 and by_dim[32].ram_savings_pct == 87.5
    assert by_dim[16].bytes_per_vector == 64 and by_dim[16].ram_savings_pct == 93.75

    # Full 256d preserves peak quality; aggressive 16d truncation visibly trades off Recall@1 and MRR
    assert by_dim[256].recall_at_1 == 1.0
    assert by_dim[256].mrr >= by_dim[64].mrr >= by_dim[16].mrr
    assert by_dim[16].recall_at_1 < by_dim[256].recall_at_1


def test_dual_mode_banner_and_live_openai_embeddings_httpx_contract(
    sdc_t01_s06_search_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dual-mode banner switches cleanly and OpenAIEmbeddingsClient sends valid Matryoshka /v1/embeddings requests."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    offline_banner = sdc_t01_s06_search_mod.build_runtime_mode_banner(force_offline=False)
    assert "MODE=OFFLINE_VERIFIED_EMBEDDING_FIXTURE" in offline_banner

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-embed-live-key")
    live_banner = sdc_t01_s06_search_mod.build_runtime_mode_banner(force_offline=False)
    assert "MODE=LIVE_API" in live_banner

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post("https://api.openai.com/v1/embeddings").mock(
            return_value=httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {"object": "embedding", "index": 1, "embedding": [0.0, 3.0, 4.0, 0.0]},
                        {"object": "embedding", "index": 0, "embedding": [3.0, 4.0, 0.0, 0.0]},
                    ],
                },
            )
        )
        with httpx.Client() as http_client:
            client = sdc_t01_s06_search_mod.OpenAIEmbeddingsClient(
                model="text-embedding-3-small",
                dimensions=4,
                http_client=http_client,
            )
            vecs = client.embed(["تجميد الحساب", "API key rotation"])

        assert route.called
        sent_req = route.calls[0].request
        assert sent_req.headers["authorization"] == "Bearer sk-test-embed-live-key"
        assert vecs.shape == (2, 4)
        # Re-ordered by index and L2-normalized ([3,4,0,0] -> [0.6, 0.8, 0, 0])
        assert np.allclose(vecs[0], [0.6, 0.8, 0.0, 0.0], atol=1e-5)
        assert np.allclose(vecs[1], [0.0, 0.6, 0.8, 0.0], atol=1e-5)


def test_strict_validation_and_fixture_hygiene(
    sdc_t01_s06_search_mod: Any, sdc_t01_s06_fixture_path: Path
) -> None:
    """Schemas forbid extra keys, invalid truncation dims raise ValueError, and fixtures/ contains zero .md files."""
    with pytest.raises(ValidationError):
        sdc_t01_s06_search_mod.DocumentRecord(
            doc_id="D-99",
            lang="ar",
            domain="billing",
            title="اختبار",
            text="نص اختباري طويل بما يكفي.",
            unexpected_field="forbidden",
        )

    with pytest.raises(ValueError, match="target_dim"):
        sdc_t01_s06_search_mod.truncate_and_renormalize(np.ones((2, 16), dtype=np.float32), 32)

    fixtures_dir = sdc_t01_s06_fixture_path.parent
    assert list(fixtures_dir.glob("*.md")) == []
