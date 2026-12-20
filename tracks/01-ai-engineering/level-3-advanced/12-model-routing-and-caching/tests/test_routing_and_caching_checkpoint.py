"""Proof-of-Build Checkpoint pytest suite for Track 01 / Station 12."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError


@pytest.mark.parametrize("unsafe_threshold", [0.72, 0.82, 0.85, 0.919])
def test_similarity_threshold_hard_floor_rejects_below_092(router_mod: Any, unsafe_threshold: float) -> None:
    """Legacy loose thresholds (0.72, 0.82, 0.85, 0.919) MUST be rejected by both Pydantic and CacheStore."""
    with pytest.raises(ValidationError):
        router_mod.GatewayConfig(similarity_threshold=unsafe_threshold)
    with pytest.raises(ValueError, match="0.92"):
        router_mod.TwoTierScopedCache(similarity_threshold=unsafe_threshold)


def test_near_collision_delete_vs_create_rejected_at_092_while_loose_thresholds_collide(
    router_mod: Any, gateway: Any
) -> None:
    """Near-collision pair ('كيف أحذف حسابي؟' vs 'كيف أنشئ حساباً؟') sits in 0.85..0.88 and MUST miss at >= 0.92."""
    sim_ar = gateway.embedder.cosine_similarity("كيف أحذف حسابي؟", "كيف أنشئ حساباً؟")
    sim_en = gateway.embedder.cosine_similarity("How do I delete my account?", "How do I create an account?")
    # Explicitly prove why 0.72 and 0.85 would falsely collide while >= 0.92 rejects them cleanly
    assert 0.85 < sim_ar < 0.92
    assert 0.85 < sim_en < 0.92

    r_del = gateway.ask("كيف أحذف حسابي؟", tenant_id="acme", role="member")
    r_crt = gateway.ask("كيف أنشئ حساباً؟", tenant_id="acme", role="member")
    assert r_del.cache_layer == "miss"
    assert r_crt.cache_layer == "miss"
    assert r_del.answer != r_crt.answer
    assert "حذف" in r_del.answer
    assert "إنشاء" in r_crt.answer


def test_tier1_exact_hit_and_tier2_qdrant_semantic_paraphrase_hit(gateway: Any) -> None:
    """Identical query hits Tier-1 Exact SHA-256; bilingual paraphrase (>= 0.92) hits Tier-2 Qdrant Semantic Cache."""
    r1 = gateway.ask("ما هي أوقات عمل الدعم الفني؟", tenant_id="acme", role="member")
    r2 = gateway.ask("ما هي أوقات عمل الدعم الفني؟", tenant_id="acme", role="member")
    r3 = gateway.ask("ما أوقات الدعم الفني؟", tenant_id="acme", role="member")

    assert r1.cache_layer == "miss"
    assert r1.provider_cached_tokens == 1024
    assert r1.cached_for_future is True

    assert r2.cache_layer == "exact"
    assert r2.tier_used == "cache"
    assert r2.similarity_score == 1.0
    assert r2.cost_usd == 0.0

    assert r3.cache_layer == "semantic"
    assert r3.tier_used == "cache"
    assert r3.similarity_score >= 0.92
    assert r3.answer == r1.answer
    assert r3.cost_usd == 0.0


def test_qdrant_strict_tenant_id_and_role_isolation_prevents_leakage(gateway: Any) -> None:
    """Qdrant Filter must isolate BOTH tenant_id AND role so cached answers never cross security boundaries."""
    r_base = gateway.ask("How do I create a Python virtual environment?", tenant_id="tenant-a", role="member")
    assert r_base.cache_layer == "miss"

    # Same tenant, same role -> semantic hit
    r_same = gateway.ask("How do I create Python virtual environment?", tenant_id="tenant-a", role="member")
    assert r_same.cache_layer == "semantic"

    # Different role within same tenant -> MUST miss
    r_diff_role = gateway.ask("How do I create a Python virtual environment?", tenant_id="tenant-a", role="admin")
    assert r_diff_role.cache_layer == "miss"

    # Different tenant with same role -> MUST miss
    r_diff_tenant = gateway.ask("How do I create a Python virtual environment?", tenant_id="tenant-b", role="member")
    assert r_diff_tenant.cache_layer == "miss"


def test_ttl_expiration_invalidates_both_exact_and_semantic_cache_entries(router_mod: Any) -> None:
    """Advancing monotonic clock past `ttl_sec` must expire both Tier-1 Exact and Tier-2 Qdrant entries."""
    now = [1000.0]
    gw = router_mod.RoutedCachedGateway(
        config=router_mod.GatewayConfig(similarity_threshold=0.92, ttl_sec=10.0),
        force_offline=True,
        clock=lambda: now[0],
    )
    r1 = gw.ask("ما هي أوقات عمل الدعم الفني؟", tenant_id="acme", role="member")
    assert r1.cache_layer == "miss"

    now[0] += 5.0
    r2 = gw.ask("ما أوقات الدعم الفني؟", tenant_id="acme", role="member")
    assert r2.cache_layer == "semantic"

    # Advance past TTL expiry
    now[0] += 10.0
    r3_exact_expired = gw.ask("ما هي أوقات عمل الدعم الفني؟", tenant_id="acme", role="member")
    assert r3_exact_expired.cache_layer == "miss"


def test_cache_poisoning_guard_blocks_pii_abstained_low_confidence_and_volatile(
    router_mod: Any, gateway: Any
) -> None:
    """CachePoisoningGuard must refuse caching PII, abstentions, low-confidence, and volatile queries."""
    guard = router_mod.CachePoisoningGuard(min_cache_confidence=0.80)

    # 1. PII (email + Saudi phone + Saudi national ID + credit card)
    pii_ans = router_mod.StructuredAnswer(
        answer="تواصل عبر ahmad@example.sa أو +966551234567 برقم 1045678901 وبطاقة 4111-2222-3333-4444.",
        confidence=0.95,
        abstained=False,
        reasoning_summary="PII test",
    )
    pii_dec = guard.evaluate(query="معلومات التذكرة", structured=pii_ans)
    assert pii_dec.cacheable is False
    assert {"pii_email", "pii_phone", "pii_saudi_national_id", "pii_credit_card"}.issubset(set(pii_dec.reasons))

    # 2. Abstained answer via gateway
    r_abs = gateway.ask(
        "ما سياسة الخصم السرية؟",
        tenant_id="acme",
        role="member",
        cassette_scenario="abstained_reply",
    )
    assert r_abs.abstained is True
    assert r_abs.cached_for_future is False
    assert "abstained_answer" in r_abs.poisoning_reasons

    # 3. Low-confidence answer
    low_ans = router_mod.StructuredAnswer(
        answer="إجابة غير مؤكدة.",
        confidence=0.61,
        abstained=False,
        reasoning_summary="Low confidence",
    )
    low_dec = guard.evaluate(query="سؤال عام", structured=low_ans)
    assert low_dec.cacheable is False
    assert any(r.startswith("low_confidence") for r in low_dec.reasons)

    # 4. Volatile real-time query bypasses read AND write
    r_vol1 = gateway.ask("ما سعر الصرف الآن؟", tenant_id="acme", role="member")
    r_vol2 = gateway.ask("ما سعر الصرف الآن؟", tenant_id="acme", role="member")
    assert r_vol1.cache_layer == "bypassed_volatile"
    assert r_vol1.cached_for_future is False
    assert r_vol2.cache_layer == "bypassed_volatile"

    # 5. Gateway refuses caching PII reply from cassette
    r_pii = gateway.ask(
        "بيانات تذكرة العميل رقم 42",
        tenant_id="acme",
        role="member",
        cassette_scenario="pii_contaminated_reply",
    )
    assert r_pii.cached_for_future is False
    assert "pii_email" in r_pii.poisoning_reasons


def test_cascade_router_escalates_on_low_confidence_from_fast_to_frontier(gateway: Any) -> None:
    """Medium query starts on fast tier (gpt-4.1-mini) and escalates to frontier (gpt-4.1) on low confidence."""
    res = gateway.ask(
        "ما استثناءات نقل البيانات العابر للحدود وفق نظام PDPL؟",
        tenant_id="acme",
        role="member",
    )
    assert res.escalated is True
    assert res.escalation_reason is not None
    assert "fast_confidence_0.52" in res.escalation_reason
    assert res.tier_used == "frontier"
    assert res.model_used == "gpt-4.1"
    assert res.reasoning_effort == "medium"
    assert res.confidence >= 0.90
    assert res.cached_for_future is True


def test_cascade_router_escalates_on_malformed_fast_schema_to_frontier(gateway: Any) -> None:
    """If fast tier emits schema-violating JSON, cascade gate MUST catch ValidationError and escalate to frontier."""
    res = gateway.ask(
        "فسر استثناء نقل البيانات في سياسة PDPL",
        tenant_id="acme",
        role="member",
        cassette_scenario="cascade_malformed_schema_fast",
    )
    assert res.escalated is True
    assert res.escalation_reason is not None
    assert "fast_schema_validation_failed" in res.escalation_reason
    assert res.tier_used == "frontier"
    assert res.model_used == "gpt-4.1"
    assert res.confidence >= 0.90


def test_complex_query_routes_directly_to_frontier_high_reasoning_effort(gateway: Any) -> None:
    """Architecture comparison query routes straight to frontier o4-mini with high reasoning effort without cascade."""
    res = gateway.ask(
        "Compare architecture trade-offs between HNSW quantization and flat vector search for 5M embeddings",
        tenant_id="acme",
        role="member",
    )
    assert res.escalated is False
    assert res.tier_used == "frontier"
    assert res.model_used == "o4-mini"
    assert res.reasoning_effort == "high"
    assert res.provider_cached_tokens == 1024


def test_gateway_metrics_demonstrate_significant_cost_savings_vs_all_frontier(gateway: Any) -> None:
    """Mixed FAQ + paraphrase + complex workload must achieve > 50% USD savings vs All-Frontier baseline."""
    gateway.ask("ما هي أوقات عمل الدعم الفني؟", tenant_id="acme", role="member")
    gateway.ask("ما هي أوقات عمل الدعم الفني؟", tenant_id="acme", role="member")
    gateway.ask("ما أوقات الدعم الفني؟", tenant_id="acme", role="member")
    gateway.ask("How do I create a Python virtual environment?", tenant_id="acme", role="member")
    gateway.ask("How do I create Python virtual environment?", tenant_id="acme", role="member")
    gateway.ask(
        "Compare architecture trade-offs between HNSW quantization and flat vector search",
        tenant_id="acme",
        role="member",
    )

    stats = gateway.metrics()
    assert stats.total_requests == 6
    assert stats.exact_cache_hits == 1
    assert stats.semantic_cache_hits == 2
    assert stats.cache_hit_rate == 0.5
    assert stats.savings_pct >= 65.0
    assert stats.total_spend_usd < stats.baseline_all_frontier_usd


def test_tiktoken_accounting_and_openai_strict_schema_helper(router_mod: Any) -> None:
    """Verify tiktoken counting (plus offline fallback) and recursive OpenAI strict:true schema rules."""
    assert router_mod.count_tokens("How do I create a Python venv?") > 0
    assert router_mod.count_tokens("ما هي أوقات عمل الدعم الفني؟") > 0
    fallback = router_mod._build_airgapped_byte_bpe_fallback("o200k_base")
    assert len(fallback.encode("SDC 2026")) == 8

    strict = router_mod.enforce_openai_strict_schema(router_mod.StructuredAnswer.model_json_schema())
    assert strict["additionalProperties"] is False
    assert set(strict["required"]) == set(strict["properties"].keys())
    for prop_schema in strict["properties"].values():
        assert "default" not in prop_schema


def test_runtime_mode_banner_distinguishes_offline_vcr_and_live_api(
    router_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runtime banner must clearly separate MODE=OFFLINE_VCR_CASSETTE from MODE=LIVE_API."""
    offline = router_mod.build_runtime_mode_banner(force_offline=True)
    assert "MODE=OFFLINE_VCR_CASSETTE" in offline
    assert "respx" in offline

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy-s12")
    live = router_mod.build_runtime_mode_banner(force_offline=False)
    assert "MODE=LIVE_API" in live
    assert "OPENAI_API_KEY" in live
