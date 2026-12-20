"""Proof-of-Build Checkpoint pytest suite for Track 01 / Station 11b."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError


def test_tiktoken_counter_and_airgapped_fallback(ctx_mod: Any, station_fixture: dict[str, Any]) -> None:
    """Verify real tiktoken counting on bilingual text and deterministic air-gapped byte-BPE fallback."""
    tokens_en = ctx_mod.count_tokens("Context engineering balances prompt caching against chunked RAG.")
    tokens_ar = ctx_mod.count_tokens("هندسة السياق توازن بين التخزين المؤقت للموجه والاسترجاع المجزأ.")
    assert tokens_en > 0
    assert tokens_ar > 0
    assert ctx_mod.count_tokens("") == 0

    corpus_tokens = ctx_mod.measure_corpus_tokens(station_fixture["corpus_documents"])
    assert corpus_tokens >= 200

    fallback_enc = ctx_mod._build_airgapped_byte_bpe_fallback("o200k_base")
    encoded = fallback_enc.encode("PDPL الرياض 2026")
    assert len(encoded) == len("PDPL الرياض 2026".encode())


def test_break_even_favors_long_context_for_small_static_corpus(ctx_mod: Any) -> None:
    """Small relatively static corpus (~25K tokens, 5m Anthropic cache) should favor Long-Context + Caching."""
    scenario = ctx_mod.BreakEvenScenario(
        corpus_tokens=25_000,
        queries_per_hour=120.0,
        doc_updates_per_hour=0.1,
        provider_profile=ctx_mod.DEFAULT_PROVIDER_PROFILES[("anthropic", "5m")],
    )
    analysis = ctx_mod.analyze_long_context_vs_rag(scenario)
    assert analysis.recommended_architecture == "long_context_cached"
    assert analysis.long_context_monthly_usd < analysis.rag_monthly_usd
    assert analysis.crossover_corpus_tokens is not None
    assert analysis.crossover_corpus_tokens > scenario.corpus_tokens
    assert len(analysis.curve) == 10


def test_break_even_favors_chunked_rag_for_large_or_volatile_corpus(ctx_mod: Any) -> None:
    """Large corpus (400K tokens) or frequent updates must cross over to Chunked RAG."""
    large_scenario = ctx_mod.BreakEvenScenario(
        corpus_tokens=400_000,
        queries_per_hour=150.0,
        doc_updates_per_hour=4.0,
        provider_profile=ctx_mod.DEFAULT_PROVIDER_PROFILES[("anthropic", "5m")],
    )
    analysis = ctx_mod.analyze_long_context_vs_rag(large_scenario)
    assert analysis.recommended_architecture == "chunked_rag"
    assert analysis.rag_monthly_usd < analysis.long_context_monthly_usd
    assert analysis.monthly_delta_usd < 0.0


def test_break_even_schema_forbids_extra_fields_and_invalid_rag_size(ctx_mod: Any) -> None:
    """Pydantic v2 BreakEvenScenario enforces extra='forbid' and rag_retrieved_tokens <= corpus_tokens."""
    with pytest.raises(ValidationError):
        ctx_mod.BreakEvenScenario(
            corpus_tokens=20_000,
            queries_per_hour=50.0,
            unknown_field="should_fail",
        )
    with pytest.raises(ValidationError):
        ctx_mod.BreakEvenScenario(
            corpus_tokens=2_000,
            queries_per_hour=50.0,
            rag_retrieved_tokens=4_000,
        )


def test_provider_cache_ttl_and_openai_vs_anthropic_multipliers(ctx_mod: Any) -> None:
    """Verify Anthropic 1h TTL reduces idle refreshes at low QPH compared to 5m TTL, and OpenAI profile runs cleanly."""
    low_traffic_5m = ctx_mod.BreakEvenScenario(
        corpus_tokens=40_000,
        queries_per_hour=6.0,
        doc_updates_per_hour=0.0,
        provider_profile=ctx_mod.DEFAULT_PROVIDER_PROFILES[("anthropic", "5m")],
    )
    low_traffic_1h = low_traffic_5m.model_copy(
        update={"provider_profile": ctx_mod.DEFAULT_PROVIDER_PROFILES[("anthropic", "1h")]}
    )
    res_5m = ctx_mod.analyze_long_context_vs_rag(low_traffic_5m)
    res_1h = ctx_mod.analyze_long_context_vs_rag(low_traffic_1h)
    assert res_1h.cache_refreshes_per_hour < res_5m.cache_refreshes_per_hour

    oai_scenario = low_traffic_5m.model_copy(
        update={"provider_profile": ctx_mod.DEFAULT_PROVIDER_PROFILES[("openai", "5m")]}
    )
    res_oai = ctx_mod.analyze_long_context_vs_rag(oai_scenario)
    assert res_oai.long_context_monthly_usd > 0.0


def test_lost_in_the_middle_evaluator_detects_u_shaped_degradation(
    ctx_mod: Any, station_fixture: dict[str, Any]
) -> None:
    """Verify numpy evaluator captures primacy/recency strength, middle drop, and mitigation gain."""
    cases = [ctx_mod.NeedleEvalCase.model_validate(c) for c in station_fixture["positional_eval_cases"]]
    summary = ctx_mod.evaluate_lost_in_the_middle(cases)
    assert summary.start_recall_unmitigated == 1.0
    assert summary.end_recall_unmitigated == 1.0
    assert summary.middle_recall_unmitigated <= 0.50
    assert summary.edges_vs_middle_drop >= 0.50
    assert summary.middle_recall_mitigated > summary.middle_recall_unmitigated
    assert summary.overall_mitigated_recall > summary.overall_unmitigated_recall


def test_edges_first_reordering_and_xml_evidence_framing(ctx_mod: Any) -> None:
    """Highest-salience evidence must occupy start and end edges while lowest salience sits in the middle."""
    items = [
        ctx_mod.EvidenceItem(evidence_id="E1", source_title="Policy A", salience_score=0.40, content="Low salience"),
        ctx_mod.EvidenceItem(evidence_id="E2", source_title="Policy B", salience_score=0.98, content="Top #1"),
        ctx_mod.EvidenceItem(evidence_id="E3", source_title="Policy C", salience_score=0.72, content="Rank #3"),
        ctx_mod.EvidenceItem(evidence_id="E4", source_title="Policy D", salience_score=0.91, content="Top #2"),
        ctx_mod.EvidenceItem(evidence_id="E5", source_title="Policy E", salience_score=0.55, content="Rank #4"),
    ]
    ordered = ctx_mod.reorder_evidence_edges_first(items)
    ids = [x.evidence_id for x in ordered]
    assert ids[0] == "E2"
    assert ids[-1] == "E4"
    assert ids[2] == "E1"

    xml_block = ctx_mod.render_evidence_xml_block(items, edges_first=True)
    assert '<evidence_bundle strategy="edges_first_xml">' in xml_block
    assert 'id="E2" salience="0.98" slot="start_edge"' in xml_block
    assert 'id="E4" salience="0.91" slot="end_edge"' in xml_block
    assert "</evidence_bundle>" in xml_block


def test_contextual_retrieval_vcr_synthesis_anthropic_and_openai(
    ctx_mod: Any, station_fixture: dict[str, Any]
) -> None:
    """Verify respx VCR cassette intercepts both Anthropic /v1/messages and OpenAI /v1/responses cleanly."""
    doc = station_fixture["corpus_documents"][0]
    full_doc = "\n".join(ch["bare_text"] for ch in doc["chunks"])
    ch = doc["chunks"][0]

    ant_synth = ctx_mod.ContextualHeaderSynthesizer(provider="anthropic", force_offline=True)
    ant_res = ant_synth.synthesize_header(
        doc_id=doc["doc_id"],
        doc_title=doc["doc_title"],
        full_document_text=full_doc,
        chunk_id=ch["chunk_id"],
        bare_text=ch["bare_text"],
    )
    assert ant_res.mode == "OFFLINE_VCR_CASSETTE"
    assert ant_res.provider_used == "anthropic"
    assert ant_res.cached_input_tokens == 2400
    assert "مفاتيح API" in ant_res.contextual_prefix

    oai_synth = ctx_mod.ContextualHeaderSynthesizer(provider="openai", force_offline=True)
    oai_res = oai_synth.synthesize_header(
        doc_id=doc["doc_id"],
        doc_title=doc["doc_title"],
        full_document_text=full_doc,
        chunk_id=ch["chunk_id"],
        bare_text=ch["bare_text"],
    )
    assert oai_res.mode == "OFFLINE_VCR_CASSETTE"
    assert oai_res.provider_used == "openai"
    assert oai_res.cached_input_tokens == 2400


def test_contextual_retrieval_proves_recall_uplift_over_bare_chunks(
    ctx_mod: Any, station_fixture: dict[str, Any]
) -> None:
    """Contextualized headers must disambiguate bilingual chunks and outperform bare chunks in Top-1 recall."""
    synth = ctx_mod.ContextualHeaderSynthesizer(provider="anthropic", force_offline=True)
    chunks = []
    for doc in station_fixture["corpus_documents"]:
        full_doc = "\n".join(c["bare_text"] for c in doc["chunks"])
        for ch in doc["chunks"]:
            chunks.append(
                synth.synthesize_header(
                    doc_id=doc["doc_id"],
                    doc_title=doc["doc_title"],
                    full_document_text=full_doc,
                    chunk_id=ch["chunk_id"],
                    bare_text=ch["bare_text"],
                )
            )
    bench = ctx_mod.benchmark_contextual_retrieval(chunks, station_fixture["retrieval_eval_queries"])
    assert bench.contextual_top1_recall == 1.0
    assert bench.bare_top1_recall < bench.contextual_top1_recall
    assert bench.recall_lift >= 0.20


def test_multiturn_compaction_preserves_frozen_prefix_sha256_and_saves_tokens(ctx_mod: Any) -> None:
    """Compacting older turns MUST keep prefix_sha256 byte-identical and strictly reduce total token count."""
    frozen = ctx_mod.build_frozen_prefix(
        system_prompt="You are a bilingual PDPL & SRE architecture advisor.",
        static_context="Residency: sa-central-1 | Encryption: AES-256 | Rotation: 30d.",
    )
    turns = [
        ctx_mod.ConversationTurn(role="user", content="نريد مراجعة ضوابط إقامة البيانات والتشفير لمشروع المنصة الوطنية للبيانات في منطقة الرياض مع جميع المتطلبات النظامية والتشغيلية."),
        ctx_mod.ConversationTurn(role="assistant", content="وفق نظام PDPL يجب حفظ كافة البيانات الشخصية داخل sa-central-1 مع تشفير AES-256 أثناء السكون ومنع النسخ الاحتياطي خارج الحدود الجغرافية."),
        ctx_mod.ConversationTurn(role="user", content="ما هي سياسة تدوير مفاتيح واجهات البرمجة API وماذا يحدث للمفاتيح الخاملة التي لم تُستخدم لفترة طويلة في الإنتاج؟"),
        ctx_mod.ConversationTurn(role="assistant", content="يجب تدوير مفاتيح API كل 30 يوماً إلزامياً، بينما تُلغى المفاتيح الخاملة تلقائياً بعد 14 يوماً مع إشعار فريق الأمن السيبراني."),
        ctx_mod.ConversationTurn(role="user", content="هل نختار Long-Context مع Prompt Caching أم Chunked RAG لمستند سياسات ثابت حجمه 50 ألف رمز؟"),
        ctx_mod.ConversationTurn(role="assistant", content="للمستندات الثابتة دون 100 ألف رمز يكون Long-Context + Prompt Caching أبسط وأوفر عند انتظام الاستعلامات ويلغي أخطاء التقطيع."),
        ctx_mod.ConversationTurn(role="user", content="ما هي نافذة TTL المناسبة بين 5 دقائق وساعة لحركة المرور المسائية؟"),
        ctx_mod.ConversationTurn(role="assistant", content="نختبر نقطة التعادل بين 5m و1h حسب عدد الاستعلامات في الساعة ومعدل تحديث الوثائق."),
    ]
    res = ctx_mod.compact_conversation_preserving_prefix(
        frozen_prefix=frozen,
        turns=turns,
        keep_recent_turns=2,
        force_offline=True,
    )
    assert res.prefix_preserved is True
    assert res.prefix_sha256_before == frozen.prefix_sha256
    assert res.prefix_sha256_after == frozen.prefix_sha256
    assert len(res.retained_recent_turns) == 2
    assert res.compacted_history.compacted_turn_count == 6
    assert res.tokens_after < res.tokens_before
    assert res.tokens_saved > 0
    assert res.savings_pct > 0.0


def test_openai_strict_schema_helper_recursively_strips_defaults_and_closes_objects(ctx_mod: Any) -> None:
    """Recursive strict-schema helper must enforce additionalProperties=False, full required, and zero 'default'."""
    for model_cls in (ctx_mod.ContextualChunkHeader, ctx_mod.CompactedHistory):
        strict = ctx_mod.enforce_openai_strict_schema(model_cls.model_json_schema())

        def _assert_strict(node: Any) -> None:
            if not isinstance(node, dict):
                return
            if node.get("type") == "object" or "properties" in node:
                assert node.get("additionalProperties") is False
                props = node.get("properties", {})
                assert set(node.get("required", [])) == set(props.keys())
                for prop_schema in props.values():
                    assert "default" not in prop_schema
                    _assert_strict(prop_schema)
            for sub_key in ("$defs", "definitions"):
                for sub in node.get(sub_key, {}).values():
                    _assert_strict(sub)
            if isinstance(node.get("items"), dict):
                _assert_strict(node["items"])

        _assert_strict(strict)


def test_runtime_mode_banner_explicitly_separates_offline_vcr_from_live_api(
    ctx_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runtime banner must honestly label MODE=OFFLINE_VCR_CASSETTE when offline and MODE=LIVE_API when key is set."""
    offline_banner = ctx_mod.build_runtime_mode_banner(force_offline=True)
    assert "MODE=OFFLINE_VCR_CASSETTE" in offline_banner
    assert "respx" in offline_banner

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-dummy-value")
    live_banner = ctx_mod.build_runtime_mode_banner(force_offline=False)
    assert "MODE=LIVE_API" in live_banner
    assert "anthropic" in live_banner
