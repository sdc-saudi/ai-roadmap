"""Proof-of-Build Checkpoint tests for Track 05 / Station 04: State and Context Management."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError


def test_bilingual_tiktoken_arabic_exceeds_english_footprint(state_ctx_mod: Any) -> None:
    """Exact o200k_base (or fallback) tokenization quantifies higher Arabic token footprint vs English."""
    report = state_ctx_mod.measure_bilingual_footprint(state_ctx_mod.default_bilingual_pairs())
    assert report.encoding_name == "o200k_base"
    assert len(report.pairs) == 3
    assert report.mean_ar_to_en_ratio > 1.15
    assert report.total_arabic_tokens > report.total_english_tokens


def test_monotonic_turn_ids_never_collide_after_eviction(state_ctx_mod: Any) -> None:
    """Legacy bug fix: turn_id must strictly increment (+= 1) even after repeated sliding-window evictions."""
    mgr = state_ctx_mod.CacheAwareContextManager(
        frozen_prefix=state_ctx_mod.build_default_frozen_prefix(),
        max_context_tokens=430,
        reserve_output_tokens=120,
        keep_recent=2,
        max_summary_tokens=55,
    )
    assigned: list[int] = []
    for idx in range(1, 11):
        msg = mgr.add_message(
            "user" if idx % 2 else "assistant",
            f"Turn {idx}: investigate latency spike in Riyadh payment cluster node-{idx:02d} with extended diagnostics.",
        )
        assigned.append(msg.turn_id)

    assert assigned == list(range(1, 11))
    assert mgr.compactions_count >= 4
    assert mgr.is_turn_id_strictly_monotonic() is True
    # Active rolling messages must hold the highest turn IDs, never colliding with evicted IDs.
    active_ids = [m.turn_id for m in mgr.messages]
    evicted_ids = [ev.evicted_turn_id for ev in mgr.compaction_events]
    assert set(active_ids).isdisjoint(set(evicted_ids))
    assert active_ids[-1] == 10


def test_frozen_prefix_sha256_invariant_across_compactions_and_scratchpad_updates(state_ctx_mod: Any) -> None:
    """Prompt-cache prefix SHA-256 and window[0] content must stay 100% identical across all turns and compactions."""
    prefix = state_ctx_mod.build_default_frozen_prefix()
    initial_sha = prefix.prefix_sha256
    mgr = state_ctx_mod.CacheAwareContextManager(
        frozen_prefix=prefix,
        max_context_tokens=450,
        reserve_output_tokens=120,
        keep_recent=2,
        max_summary_tokens=60,
    )
    mgr.set_fact("ticket_id", "INC-404")
    mgr.set_fact("region", "me-central-1")
    window_before = mgr.render_prompt_window()[0]

    for role, text in state_ctx_mod.default_incident_turns():
        mgr.add_message(role, text)
    mgr.set_fact("root_cause", "redis_memory_exhaustion")

    window_after = mgr.render_prompt_window()[0]
    assert window_before["content"] == window_after["content"]
    assert window_after["prefix_sha256"] == initial_sha
    assert mgr.compactions_count >= 1
    assert all(
        ev.prefix_sha256_before == initial_sha and ev.prefix_sha256_after == initial_sha
        for ev in mgr.compaction_events
    )
    stats = mgr.compute_session_stats()
    assert stats.prefix_cache_hit_ratio == 1.0


def test_frozen_prefix_tool_schema_ordering_is_canonical(state_ctx_mod: Any) -> None:
    """Reordering tool_schemas list yields the exact same prefix_sha256 (cache-safe canonicalization)."""
    p1 = state_ctx_mod.build_default_frozen_prefix()
    p2 = state_ctx_mod.FrozenPrefix(
        system_prompt=p1.system_prompt,
        static_policy=p1.static_policy,
        tool_schemas=list(reversed(p1.tool_schemas)),
    )
    assert p1.prefix_sha256 == p2.prefix_sha256


def test_hard_context_and_output_reserve_budget_enforced(state_ctx_mod: Any) -> None:
    """Total input tokens stay within max_context_tokens - reserve_output_tokens while pinned facts survive."""
    mgr = state_ctx_mod.CacheAwareContextManager(
        frozen_prefix=state_ctx_mod.build_default_frozen_prefix(),
        max_context_tokens=460,
        reserve_output_tokens=120,
        keep_recent=2,
        max_summary_tokens=65,
    )
    mgr.set_fact("ticket_id", "INC-404")
    mgr.set_fact("region", "me-central-1")
    for role, text in state_ctx_mod.default_incident_turns():
        mgr.add_message(role, text)

    assert mgr.available_input_budget == 340
    assert mgr.total_input_tokens() <= mgr.available_input_budget
    rendered = "\n".join(str(m["content"]) for m in mgr.render_prompt_window())
    assert "INC-404" in rendered
    assert "me-central-1" in rendered


def test_oversized_tool_observation_truncated_cleanly(state_ctx_mod: Any) -> None:
    """Raw tool outputs exceeding max_tool_observation_chars are clipped with an explicit marker."""
    mgr = state_ctx_mod.CacheAwareContextManager(
        frozen_prefix=state_ctx_mod.build_default_frozen_prefix(),
        max_context_tokens=500,
        reserve_output_tokens=120,
        max_tool_observation_chars=120,
    )
    long_log = "shard_error=timeout " * 40
    msg = mgr.add_message("tool", long_log, tool_call_id="call_redis_01")
    assert msg.truncated is True
    assert "[truncated " in msg.content
    assert msg.tool_call_id == "call_redis_01"


def test_hex_safe_saudi_pii_redaction_preserves_hex_hashes(state_ctx_mod: Any) -> None:
    """Saudi National ID, mobile, and API keys are redacted without corrupting hex trace identifiers."""
    raw = (
        "customer=1098765432 mobile=+966551234567 alt=0509876543 "
        "secret=sk-proj-AbCdEfGhIjKlMnOpQrStUv "
        "trace_id=deadbeef1098765432cafe0551234567"
    )
    cleaned, count = state_ctx_mod.redact_saudi_pii(raw)
    assert count == 4
    assert "1098765432" not in cleaned.split("trace_id=")[0]
    assert "+966551234567" not in cleaned
    assert "0509876543" not in cleaned
    assert "sk-proj-" not in cleaned
    assert "trace_id=deadbeef1098765432cafe0551234567" in cleaned


def test_numpy_session_telemetry_and_budget_sweep(state_ctx_mod: Any) -> None:
    """Budget sweep across tighter vs looser max_context_tokens exhibits monotonically fewer compactions."""
    sweep = state_ctx_mod.run_budget_sweep([430, 500, 720], reserve_output_tokens=120, keep_recent=2)
    assert len(sweep) == 3
    tight, medium, roomy = sweep
    assert tight.compactions_count >= medium.compactions_count >= roomy.compactions_count
    assert tight.compactions_count >= 1
    assert roomy.compactions_count == 0
    assert all(s.monotonic_turn_ids and s.prefix_cache_hit_ratio == 1.0 for s in sweep)
    assert tight.p95_tokens >= tight.mean_tokens > 0


def test_invalid_budget_configuration_rejected(state_ctx_mod: Any) -> None:
    """Reject reserve_output_tokens >= max_context_tokens, bool budgets, or too-small prefix budget."""
    prefix = state_ctx_mod.build_default_frozen_prefix()
    with pytest.raises(ValueError):
        state_ctx_mod.CacheAwareContextManager(prefix, max_context_tokens=120, reserve_output_tokens=120)
    with pytest.raises(ValueError):
        state_ctx_mod.CacheAwareContextManager(prefix, max_context_tokens=True, reserve_output_tokens=10)
    with pytest.raises(ValueError):
        state_ctx_mod.CacheAwareContextManager(prefix, max_context_tokens=160, reserve_output_tokens=120)


def test_strict_pydantic_models_forbid_extra_fields_and_bool_ints(state_ctx_mod: Any) -> None:
    """Pydantic v2 contracts reject undeclared fields and bool-as-int coercion."""
    with pytest.raises(ValidationError):
        state_ctx_mod.ContextMessage(turn_id=True, role="user", content="hi", token_count=5)
    with pytest.raises(ValidationError):
        state_ctx_mod.ScratchpadFact(key="ticket_id", value="INC-404", extra_field="forbidden")


def test_summary_cap_bounds_compacted_summary_tokens(state_ctx_mod: Any) -> None:
    """Rolling compacted_summary never grows unboundedly even after 15+ turns."""
    mgr = state_ctx_mod.CacheAwareContextManager(
        frozen_prefix=state_ctx_mod.build_default_frozen_prefix(),
        max_context_tokens=430,
        reserve_output_tokens=120,
        keep_recent=2,
        max_summary_tokens=48,
    )
    for idx in range(1, 16):
        mgr.add_message("user", f"Step {idx}: verify shard-{idx} replication lag and failover readiness in Riyadh.")
    summary_tokens = mgr.counter.count_tokens(mgr.compacted_summary)
    assert summary_tokens <= mgr.max_summary_tokens
    assert mgr.total_input_tokens() <= mgr.available_input_budget


def test_cli_main_exits_zero(state_ctx_mod: Any) -> None:
    """Standalone CLI entrypoint completes cleanly with exit code 0."""
    assert state_ctx_mod.main() == 0
