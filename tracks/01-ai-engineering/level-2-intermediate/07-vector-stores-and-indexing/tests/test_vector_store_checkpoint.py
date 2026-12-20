"""Proof-of-Build Checkpoint for Track 01 / Station 07 (Vector Stores & HNSW Indexing).

Verifies:
- Structure-aware Markdown/Arabic `tiktoken` chunking with heading preservation, `max_tokens`, and `overlap_tokens`
- Real `QdrantClient(":memory:")` collection creation with explicit `HnswConfigDiff(m=..., ef_construct=...)`
- Strict Pydantic v2 `ChunkPayload` validation (`extra="forbid"`)
- Strict `tenant_id` ACL pre-filtering (zero cross-tenant leakage)
- Compound metadata filtering (`tenant_id` + `doc_type` `MatchValue` + `published_ts` `Range(gte=..., lte=...)`)
- Post-filtering starvation & cross-tenant exposure proof vs Qdrant pre-filtering
- Stale-chunk deletion on document update (`upsert_document`)
- Real local disk persistence (`QdrantClient(path=tmp_path)`) surviving close & reopen
- Quantitative HNSW RAM & scalar quantization (`int8`) trade-off calculations + fixture cleanliness
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError


def test_structure_aware_markdown_arabic_tiktoken_chunking_with_overlap(sdc_t01_s07_lab_mod: Any) -> None:
    """Chunker splits Markdown along headings first, enforces max_tokens via tiktoken, and preserves overlap."""
    md = (
        "## سياسة التشفير\n"
        + ("تُشفّر جميع قواعد البيانات الإنتاجية بمعيار AES-256 داخل sa-central-1 مع تدوير تلقائي للمفاتيح. " * 6)
        + "\n\n## سياسة النسخ الاحتياطي\n"
        + ("تُحفظ النسخ الاحتياطية المشفّرة كل 6 ساعات مع اختبار استعادة أسبوعي وهدف RPO أقل من 15 دقيقة. " * 4)
    )
    chunks = sdc_t01_s07_lab_mod.chunk_markdown_by_tokens(md, max_tokens=60, overlap_tokens=15)
    assert len(chunks) >= 4
    section_titles = {c.section_title for c in chunks}
    assert "سياسة التشفير" in section_titles
    assert "سياسة النسخ الاحتياطي" in section_titles
    assert all(1 <= c.token_count <= 60 for c in chunks)

    # Verify consecutive chunks within the same oversized section share overlapping text
    enc_chunks = [c for c in chunks if c.section_title == "سياسة التشفير"]
    assert len(enc_chunks) >= 2
    enc = sdc_t01_s07_lab_mod.load_tiktoken_encoding()
    t0 = set(enc.encode(enc_chunks[0].text)[-15:])
    t1 = set(enc.encode(enc_chunks[1].text)[:15])
    assert len(t0 & t1) >= 8

    with pytest.raises(ValueError, match="overlap_tokens"):
        sdc_t01_s07_lab_mod.chunk_markdown_by_tokens(md, max_tokens=40, overlap_tokens=40)


def test_qdrant_collection_persists_explicit_hnsw_config_params(
    sdc_t01_s07_lab_mod: Any, sdc_t01_s07_fixture_path: Path
) -> None:
    """QdrantClient collection creation persists explicit HnswConfigDiff(m=24, ef_construct=160)."""
    _docs, embedder = sdc_t01_s07_lab_mod.load_policy_fixture(sdc_t01_s07_fixture_path)
    cfg = sdc_t01_s07_lab_mod.HNSWIndexConfig(m=24, ef_construct=160, hnsw_ef=96)
    index = sdc_t01_s07_lab_mod.QdrantVectorIndex(embedder, hnsw_config=cfg)
    try:
        m_val, ef_val = index.get_vector_hnsw_params()
        assert m_val == 24
        assert ef_val == 160
    finally:
        index.close()

    with pytest.raises(ValidationError):
        sdc_t01_s07_lab_mod.HNSWIndexConfig(m=64, ef_construct=32, hnsw_ef=64)


def test_strict_tenant_acl_isolation_zero_cross_tenant_leakage(
    sdc_t01_s07_lab_mod: Any, sdc_t01_s07_fixture_path: Path
) -> None:
    """Strict tenant_id Qdrant pre-filtering guarantees tenant_alpha never sees tenant_beta chunks and vice versa."""
    docs, embedder = sdc_t01_s07_lab_mod.load_policy_fixture(sdc_t01_s07_fixture_path)
    index = sdc_t01_s07_lab_mod.QdrantVectorIndex(embedder)
    try:
        for doc in docs:
            index.upsert_document(doc, max_tokens=80, overlap_tokens=16)

        alpha_hits = index.search("سياسة تدوير مفاتيح الإنتاج", top_k=10, tenant_id="tenant_alpha")
        beta_hits = index.search("سياسة تدوير مفاتيح الإنتاج", top_k=10, tenant_id="tenant_beta")

        assert len(alpha_hits) >= 2
        assert len(beta_hits) >= 2
        assert all(h.payload.tenant_id == "tenant_alpha" for h in alpha_hits)
        assert all(h.payload.tenant_id == "tenant_beta" for h in beta_hits)
        assert all("BETA" not in h.payload.doc_id for h in alpha_hits)
        assert all("ALPHA" not in h.payload.doc_id for h in beta_hits)
    finally:
        index.close()


def test_compound_doc_type_and_published_ts_range_prefiltering(
    sdc_t01_s07_lab_mod: Any, sdc_t01_s07_fixture_path: Path
) -> None:
    """Qdrant MatchValue + Range(gte, lte) isolates 2026 security policies while excluding 2024 legacy docs."""
    docs, embedder = sdc_t01_s07_lab_mod.load_policy_fixture(sdc_t01_s07_fixture_path)
    index = sdc_t01_s07_lab_mod.QdrantVectorIndex(embedder)
    try:
        for doc in docs:
            index.upsert_document(doc, max_tokens=80, overlap_tokens=16)

        ts_2026_start = 1_767_225_600  # 2026-01-01
        ts_2026_end = 1_798_761_600  # 2027-01-01
        hits_2026 = index.search(
            "تدوير مفاتيح الإنتاج",
            top_k=10,
            tenant_id="tenant_alpha",
            doc_type="security",
            published_after=ts_2026_start,
            published_before=ts_2026_end,
            hnsw_ef=64,
        )
        assert len(hits_2026) >= 2
        assert all(h.payload.doc_type == "security" for h in hits_2026)
        assert all(ts_2026_start <= h.payload.published_ts <= ts_2026_end for h in hits_2026)
        assert all(h.payload.doc_id != "POL-ALPHA-SEC-LEGACY" for h in hits_2026)

        # Querying the 2024 window retrieves ONLY the legacy 2024 document
        hits_2024 = index.search(
            "تدوير مفاتيح الإنتاج",
            top_k=5,
            tenant_id="tenant_alpha",
            doc_type="security",
            published_after=1_704_067_200,  # 2024-01-01
            published_before=1_735_689_600,  # 2025-01-01
        )
        assert len(hits_2024) >= 1
        assert {h.payload.doc_id for h in hits_2024} == {"POL-ALPHA-SEC-LEGACY"}
    finally:
        index.close()


def test_post_filtering_starvation_vs_qdrant_prefiltering_proof(
    sdc_t01_s07_lab_mod: Any, sdc_t01_s07_fixture_path: Path
) -> None:
    """Naive post-filtering suffers starvation (0 hits) and cross-tenant exposure; Qdrant pre-filtering returns exact hits."""
    docs, embedder = sdc_t01_s07_lab_mod.load_policy_fixture(sdc_t01_s07_fixture_path)
    index = sdc_t01_s07_lab_mod.QdrantVectorIndex(embedder)
    try:
        for doc in docs:
            index.upsert_document(doc, max_tokens=80, overlap_tokens=16)

        report = index.compare_post_vs_pre_filtering(
            "ما سياسة تدوير مفاتيح الإنتاج API security؟",
            target_tenant="tenant_beta",
            doc_type="security",
            top_k=2,
        )
        assert report.starvation_detected is True
        assert report.cross_tenant_candidates_exposed is True
        assert len(report.post_filter_hits) == 0
        assert len(report.pre_filter_hits) == 2
        assert all(h.payload.tenant_id == "tenant_beta" for h in report.pre_filter_hits)
    finally:
        index.close()


def test_stale_chunk_cleanup_on_document_reupsert(
    sdc_t01_s07_lab_mod: Any, sdc_t01_s07_fixture_path: Path
) -> None:
    """Updating a document deletes all stale chunks for doc_id before inserting revised chunks."""
    docs, embedder = sdc_t01_s07_lab_mod.load_policy_fixture(sdc_t01_s07_fixture_path)
    index = sdc_t01_s07_lab_mod.QdrantVectorIndex(embedder)
    try:
        original = docs[0]  # POL-ALPHA-SEC-01 (2 sections -> >= 2 chunks)
        initial_payloads = index.upsert_document(original, max_tokens=60, overlap_tokens=10)
        assert len(initial_payloads) >= 2
        assert index.count_points() == len(initial_payloads)

        revised = sdc_t01_s07_lab_mod.PolicyDocument(
            doc_id=original.doc_id,
            title=original.title,
            tenant_id=original.tenant_id,
            doc_type=original.doc_type,
            lang=original.lang,
            published_ts=1_790_000_000,
            markdown_body="## التحديث الموجز\nتم تقليص دورة تدوير المفاتيح إلى 15 يوماً فقط اعتباراً من الربع الرابع.",
        )
        revised_payloads = index.upsert_document(revised, max_tokens=80, overlap_tokens=10)
        assert len(revised_payloads) == 1
        assert index.count_points() == 1
        hits = index.search("تدوير المفاتيح", top_k=5, tenant_id="tenant_alpha")
        assert len(hits) == 1
        assert "15 يوماً" in hits[0].payload.chunk_text
    finally:
        index.close()


def test_qdrant_local_path_persistence_survives_restart(
    sdc_t01_s07_lab_mod: Any, sdc_t01_s07_fixture_path: Path, tmp_path: Path
) -> None:
    """Real QdrantClient(path=...) persists points and metadata filters cleanly across close & reopen."""
    docs, embedder = sdc_t01_s07_lab_mod.load_policy_fixture(sdc_t01_s07_fixture_path)
    persist_dir = tmp_path / "qdrant_local_store"

    writer = sdc_t01_s07_lab_mod.QdrantVectorIndex(embedder, storage_path=persist_dir, recreate=True)
    for doc in docs[:3]:
        writer.upsert_document(doc, max_tokens=80, overlap_tokens=16)
    expected_count = writer.count_points()
    assert expected_count >= 5
    writer.close()

    reopened = sdc_t01_s07_lab_mod.QdrantVectorIndex(embedder, storage_path=persist_dir, recreate=False)
    try:
        assert reopened.count_points() == expected_count
        hits = reopened.search("سياسة مفاتيح Beta", top_k=2, tenant_id="tenant_beta")
        assert len(hits) >= 1
        assert all(h.payload.tenant_id == "tenant_beta" for h in hits)
    finally:
        reopened.close()


def test_quantitative_hnsw_ram_and_int8_quantization_tradeoffs(sdc_t01_s07_lab_mod: Any) -> None:
    """HNSW trade-off table reflects monotonic RAM scaling with M and ~65%-75% int8 scalar quantization savings."""
    rows = sdc_t01_s07_lab_mod.analyze_hnsw_tradeoffs(num_vectors=1_000_000, dim=768)
    assert len(rows) == 3
    assert rows[0].m < rows[1].m < rows[2].m
    assert rows[0].float32_ram_gb_per_1m < rows[1].float32_ram_gb_per_1m < rows[2].float32_ram_gb_per_1m
    assert rows[0].expected_recall_at_10 < rows[1].expected_recall_at_10 < rows[2].expected_recall_at_10
    for row in rows:
        assert row.int8_ram_gb_per_1m < row.float32_ram_gb_per_1m
        assert 55.0 <= row.int8_ram_savings_pct <= 75.0


def test_strict_payload_validation_and_fixture_hygiene(
    sdc_t01_s07_lab_mod: Any, sdc_t01_s07_fixture_path: Path
) -> None:
    """ChunkPayload forbids extra keys and examples/fixtures/ contains zero .md files."""
    with pytest.raises(ValidationError):
        sdc_t01_s07_lab_mod.ChunkPayload(
            chunk_id="C-01",
            doc_id="D-01",
            tenant_id="tenant_alpha",
            doc_type="security",
            lang="ar",
            published_ts=1_789_430_400,
            section_title="اختبار",
            chunk_text="نص اختباري صالح للتحقق.",
            token_count=12,
            secret_extra="blocked",
        )

    assert list(sdc_t01_s07_fixture_path.parent.glob("*.md")) == []


def test_dual_mode_live_openai_embedder_and_env_factory(
    sdc_t01_s07_lab_mod: Any,
    sdc_t01_s07_fixture_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenAIVectorEmbedder sends valid /v1/embeddings requests via httpx and env factory wires QDRANT_URL/OPENAI_API_KEY."""
    import json as _json

    import httpx

    captured_requests: list[httpx.Request] = []

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"object": "embedding", "index": 1, "embedding": [0.0, 3.0, 4.0, 0.0]},
                    {"object": "embedding", "index": 0, "embedding": [3.0, 4.0, 0.0, 0.0]},
                ],
            },
        )

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-s07-live-key")
    with httpx.Client(transport=httpx.MockTransport(_mock_handler)) as mock_client:
        live_emb = sdc_t01_s07_lab_mod.OpenAIVectorEmbedder(
            model="text-embedding-3-small",
            dim=4,
            http_client=mock_client,
        )
        vecs = live_emb.embed(["سياسة التشفير", "HNSW index"])

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert str(req.url) == "https://api.openai.com/v1/embeddings"
    assert req.headers["authorization"] == "Bearer sk-test-s07-live-key"
    sent = _json.loads(req.content.decode("utf-8"))
    assert sent["dimensions"] == 4
    assert sent["model"] == "text-embedding-3-small"
    assert vecs[0] == pytest.approx([0.6, 0.8, 0.0, 0.0], abs=1e-5)
    assert vecs[1] == pytest.approx([0.0, 0.6, 0.8, 0.0], abs=1e-5)

    # Offline factory mode (ignores live env vars when force_offline=True)
    offline_idx, offline_mode = sdc_t01_s07_lab_mod.create_qdrant_index_from_env(
        force_offline=True, fixture_path=sdc_t01_s07_fixture_path
    )
    try:
        assert offline_mode == "MODE=OFFLINE_QDRANT_MEMORY"
        assert offline_idx.is_local_mode is True
        assert isinstance(offline_idx.embedder, sdc_t01_s07_lab_mod.OfflineFixtureVectorEmbedder)
    finally:
        offline_idx.close()

    # Live env factory wiring (intercepts QdrantClient constructor so zero remote network traffic occurs)
    captured_qdrant_kwargs: dict[str, Any] = {}

    class _FakeRemoteQdrantClient:
        def __init__(self, **kwargs: Any) -> None:
            captured_qdrant_kwargs.update(kwargs)

        def collection_exists(self, _name: str) -> bool:
            return False

        def create_collection(self, **_kwargs: Any) -> None:
            return None

        def close(self) -> None:
            return None

    monkeypatch.setenv("QDRANT_URL", "https://qdrant.example.invalid:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "qdrant-secret-token")
    monkeypatch.setattr(sdc_t01_s07_lab_mod, "QdrantClient", _FakeRemoteQdrantClient)
    live_idx, live_mode = sdc_t01_s07_lab_mod.create_qdrant_index_from_env(force_offline=False)
    try:
        assert live_mode == "MODE=LIVE_API"
        assert live_idx.is_local_mode is False
        assert isinstance(live_idx.embedder, sdc_t01_s07_lab_mod.OpenAIVectorEmbedder)
        assert captured_qdrant_kwargs == {
            "url": "https://qdrant.example.invalid:6333",
            "api_key": "qdrant-secret-token",
        }
    finally:
        live_idx.close()
