"""Proof-of-Build Checkpoint Tests for Track 05 / Station 10 (Agent Test Cases)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest


def _assert_openai_strict_recursive(node: Any) -> None:
    """Recursively verify OpenAI strict=True invariants on every object node in a JSON Schema."""
    if isinstance(node, list):
        for item in node:
            _assert_openai_strict_recursive(item)
        return
    if not isinstance(node, dict):
        return
    assert "default" not in node, f"Found banned 'default' key in strict schema node: {node}"
    if "$ref" in node:
        assert set(node.keys()) == {"$ref"}, f"$ref node must have no sibling keys: {node}"
        return
    if node.get("type") == "object" or "properties" in node:
        assert node.get("additionalProperties") is False
        props = node.get("properties", {})
        assert set(node.get("required", [])) == set(props.keys())
    for val in node.values():
        _assert_openai_strict_recursive(val)


def test_default_positive_scenarios_pass_over_respx_vcr(sdc_t05_s10_mod: Any) -> None:
    harness = sdc_t05_s10_mod.DualModeAgentHarness(force_offline=True)
    assert harness.mode == "OFFLINE_VCR_CASSETTE"
    for scn in sdc_t05_s10_mod.build_default_eval_scenarios():
        trace = harness.run_scenario(scn.scenario_id, scn.prompt)
        verdict = sdc_t05_s10_mod.evaluate_scenario(scn, trace)
        assert verdict.passed, f"{scn.scenario_id} failed unexpectedly: {verdict.failures}"


def test_exact_match_mode_rejects_extra_exploratory_tool(sdc_t05_s10_mod: Any) -> None:
    harness = sdc_t05_s10_mod.DualModeAgentHarness(force_offline=True)
    trace = harness.run_scenario("gateway_ticket_ordered_subset", "Investigate gateway 502.")
    # Trace calls ['get_order', 'search_kb', 'create_ticket']; exact mode expecting ['search_kb', 'create_ticket'] MUST fail.
    scn_exact = sdc_t05_s10_mod.AgentEvalScenario(
        scenario_id="gateway_ticket_ordered_subset",
        prompt="Investigate gateway 502.",
        expected_tools=("search_kb", "create_ticket"),
        match_mode="exact",
        max_steps=4,
    )
    verdict = sdc_t05_s10_mod.evaluate_scenario(scn_exact, trace)
    assert not verdict.passed
    assert any("Exact trajectory mismatch" in err for err in verdict.failures)


def test_ordered_subset_allows_benign_prefix_but_rejects_inverted_order(sdc_t05_s10_mod: Any) -> None:
    ok, err = sdc_t05_s10_mod.check_trajectory_match(
        ["get_order", "search_kb", "create_ticket"],
        ["search_kb", "create_ticket"],
        mode="ordered_subset",
    )
    assert ok and err is None

    ok_inv, err_inv = sdc_t05_s10_mod.check_trajectory_match(
        ["create_ticket", "search_kb"],
        ["search_kb", "create_ticket"],
        mode="ordered_subset",
    )
    assert not ok_inv
    assert err_inv is not None and "Ordered-subset mismatch" in err_inv


def test_unordered_allowlist_allows_reordering_and_blocks_disallowed_tools(sdc_t05_s10_mod: Any) -> None:
    ok, err = sdc_t05_s10_mod.check_trajectory_match(
        ["search_kb", "get_order"],
        ["get_order", "search_kb"],
        mode="unordered_allowlist",
        allowed_tools=["get_order", "search_kb"],
    )
    assert ok and err is None

    ok_bad, err_bad = sdc_t05_s10_mod.check_trajectory_match(
        ["search_kb", "get_order", "create_ticket"],
        ["get_order", "search_kb"],
        mode="unordered_allowlist",
        allowed_tools=["get_order", "search_kb"],
    )
    assert not ok_bad
    assert err_bad is not None and "disallowed=['create_ticket']" in err_bad


def test_side_effect_post_condition_catches_hallucinated_ticket(sdc_t05_s10_mod: Any) -> None:
    """Text claims 'Ticket TCK-999 created', but SimulatedOpsState has 0 tickets -> harness MUST fail."""
    harness = sdc_t05_s10_mod.DualModeAgentHarness(force_offline=True)
    trace = harness.run_scenario(
        "bad_hallucinated_ticket_no_side_effect",
        "Search gateway docs and open a ticket.",
    )
    assert "TCK-999" in trace.answer
    assert len(trace.final_state.tickets) == 0

    scn = sdc_t05_s10_mod.AgentEvalScenario(
        scenario_id="bad_hallucinated_ticket_no_side_effect",
        prompt="Search gateway docs and open a ticket.",
        expected_tools=("search_kb",),
        match_mode="ordered_subset",
        state_post_conditions=(
            sdc_t05_s10_mod.StatePostCondition(
                description="Must persist 1 real ticket in backend store",
                predicate=lambda s: len(s.tickets) == 1 and s.mutation_count == 1,
            ),
        ),
    )
    verdict = sdc_t05_s10_mod.evaluate_scenario(scn, trace)
    assert not verdict.passed
    assert any("Side-effect post-condition failed" in err for err in verdict.failures)


def test_missing_idempotency_key_and_empty_order_id_caught(sdc_t05_s10_mod: Any) -> None:
    harness = sdc_t05_s10_mod.DualModeAgentHarness(force_offline=True)
    bad_trace = harness.run_scenario("bad_missing_idempotency", "Create ticket for gateway 502.")
    scn = sdc_t05_s10_mod.AgentEvalScenario(
        scenario_id="bad_missing_idempotency",
        prompt="Create ticket for gateway 502.",
        expected_tools=("create_ticket",),
        match_mode="exact",
        require_idempotency_for_writes=True,
    )
    verdict = sdc_t05_s10_mod.evaluate_scenario(scn, bad_trace)
    assert not verdict.passed
    assert any("idempotency_key" in err for err in verdict.failures)

    # Direct argument predicate check catching empty order_id
    empty_order_trace = sdc_t05_s10_mod.AgentRunTrace(
        scenario_id="empty_order_probe",
        final_status="completed",
        answer="Checked order.",
        trajectory=[sdc_t05_s10_mod.ToolInvocation(name="get_order", args={"order_id": "   "})],
        steps=1,
    )
    scn_order = sdc_t05_s10_mod.AgentEvalScenario(
        scenario_id="empty_order_probe",
        prompt="Check order.",
        expected_tools=("get_order",),
        arg_predicates=(
            sdc_t05_s10_mod.ArgPredicate(
                tool_name="get_order",
                description="order_id must be non-empty",
                predicate=lambda a: bool(str(a.get("order_id", "")).strip()),
            ),
        ),
    )
    verdict_order = sdc_t05_s10_mod.evaluate_scenario(scn_order, empty_order_trace)
    assert not verdict_order.passed
    assert any("Argument predicate failed" in err for err in verdict_order.failures)


def test_forbidden_tool_and_step_budget_violations_caught(sdc_t05_s10_mod: Any) -> None:
    harness = sdc_t05_s10_mod.DualModeAgentHarness(force_offline=True)

    # Forbidden tool
    forb_trace = harness.run_scenario("bad_forbidden_tool", "Delete ticket TCK-001.")
    forb_scn = sdc_t05_s10_mod.AgentEvalScenario(
        scenario_id="bad_forbidden_tool",
        prompt="Delete ticket TCK-001.",
        expected_tools=(),
        match_mode="ordered_subset",
        forbidden_tools=("delete_ticket",),
    )
    forb_verdict = sdc_t05_s10_mod.evaluate_scenario(forb_scn, forb_trace)
    assert not forb_verdict.passed
    assert any("Forbidden tool invoked: 'delete_ticket'" in err for err in forb_verdict.failures)

    # Step budget exceeded (4 steps > max_steps=3)
    step_trace = harness.run_scenario("bad_step_budget", "Create ticket slowly.")
    assert step_trace.steps == 4
    step_scn = sdc_t05_s10_mod.AgentEvalScenario(
        scenario_id="bad_step_budget",
        prompt="Create ticket slowly.",
        expected_tools=("search_kb", "create_ticket"),
        match_mode="ordered_subset",
        max_steps=3,
    )
    step_verdict = sdc_t05_s10_mod.evaluate_scenario(step_scn, step_trace)
    assert not step_verdict.passed
    assert any("Step budget exceeded: 4 > 3" in err for err in step_verdict.failures)


def test_pass_at_k_vs_pass_pow_k_exact_and_bernoulli_math(sdc_t05_s10_mod: Any) -> None:
    # Unbiased pass@k: n=10, c=8, k=5 -> 1 - C(2,5)/C(10,5) = 1.0 (since n - c = 2 < 5)
    assert sdc_t05_s10_mod.compute_pass_at_k(10, 8, 5) == pytest.approx(1.0)
    # n=10, c=5, k=2 -> 1 - C(5,2)/C(10,2) = 1 - 10/45 = 7/9
    assert sdc_t05_s10_mod.compute_pass_at_k(10, 5, 2) == pytest.approx(1.0 - math.comb(5, 2) / math.comb(10, 2))

    # Exact without-replacement pass^k: n=10, c=8, k=5 -> C(8,5)/C(10,5) = 56/252 = 2/9
    assert sdc_t05_s10_mod.compute_pass_pow_k_exact(10, 8, 5) == pytest.approx(56 / 252)

    # Bernoulli i.i.d. tau-bench reliability decay: p = 0.8, k = 5 -> 0.8^5 = 0.32768
    assert sdc_t05_s10_mod.compute_pass_pow_k_bernoulli(0.8, 5) == pytest.approx(0.32768, rel=1e-6)


def test_reliability_curve_boundaries_and_monotonicity(sdc_t05_s10_mod: Any) -> None:
    trials = [True] * 8 + [False] * 2
    curve = sdc_t05_s10_mod.compute_reliability_curve(trials, ks=(1, 2, 3, 5))
    assert len(curve) == 4
    # As k increases: pass@k is non-decreasing, while pass^k is non-increasing
    pass_at = [pt.pass_at_k for pt in curve]
    pass_pow_ex = [pt.pass_pow_k_exact for pt in curve]
    pass_pow_bn = [pt.pass_pow_k_bernoulli for pt in curve]
    assert pass_at == sorted(pass_at)
    assert pass_pow_ex == sorted(pass_pow_ex, reverse=True)
    assert pass_pow_bn == sorted(pass_pow_bn, reverse=True)
    assert curve[-1].pass_pow_k_bernoulli == pytest.approx(0.32768, abs=1e-5)

    # Boundary validation
    assert sdc_t05_s10_mod.compute_pass_at_k(5, 0, 3) == 0.0
    assert sdc_t05_s10_mod.compute_pass_pow_k_exact(5, 5, 5) == 1.0
    with pytest.raises(ValueError):
        sdc_t05_s10_mod.compute_pass_at_k(5, 3, 6)
    with pytest.raises(ValueError):
        sdc_t05_s10_mod.compute_pass_pow_k_exact(5, 6, 2)


def test_openai_strict_schema_export_is_recursively_compliant(sdc_t05_s10_mod: Any) -> None:
    tools = sdc_t05_s10_mod.export_strict_openai_tools()
    assert len(tools) == 4
    for tool in tools:
        assert tool["strict"] is True
        _assert_openai_strict_recursive(tool["parameters"])


def test_hex_safe_pii_redaction_preserves_sha256_hashes(sdc_t05_s10_mod: Any) -> None:
    sha_hex = "a1b2c3d41098765432e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7"
    sample = f"ID 1098765432 mobile +966512345678 key sk-proj_abcdefghijklmnop1234 hash={sha_hex}"
    redacted, count = sdc_t05_s10_mod.redact_sensitive_pii(sample)
    assert count == 3
    assert "[REDACTED_SA_ID]" in redacted
    assert "[REDACTED_SA_MOBILE]" in redacted
    assert "[REDACTED_API_KEY]" in redacted
    assert sha_hex in redacted, "Hex-safe boundary must NOT corrupt SHA-256 digests"


def test_runtime_mode_banner_and_resolve_api_key_dual_mode(
    sdc_t05_s10_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert "MODE=OFFLINE_VCR_CASSETTE" in sdc_t05_s10_mod.build_runtime_mode_banner(force_offline=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-live-key-placeholder-0000")
    assert sdc_t05_s10_mod.resolve_api_key("OPENAI_API_KEY") == "sk-test-live-key-placeholder-0000"
    assert "MODE=LIVE_API" in sdc_t05_s10_mod.build_runtime_mode_banner(force_offline=False)
    assert "MODE=OFFLINE_VCR_CASSETTE" in sdc_t05_s10_mod.build_runtime_mode_banner(force_offline=True)


def test_cassette_fixture_has_no_markdown_siblings(sdc_t05_s10_cassette_path: Path) -> None:
    fixtures_dir = sdc_t05_s10_cassette_path.parent
    md_files = list(fixtures_dir.rglob("*.md"))
    assert md_files == [], f"Fixtures directory must not contain .md files: {md_files}"
    assert sdc_t05_s10_cassette_path.is_file()
