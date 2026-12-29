"""Proof-of-Build deterministic tests for Track 05 / Station 15 (Cost & Latency Budgets)."""

from __future__ import annotations

from typing import Any

import pytest


def test_tiktoken_counter_counts_arabic_and_english(sdc_t05_s15_mod: Any) -> None:
    counter = sdc_t05_s15_mod.TokenCounter("o200k_base")
    assert counter.count("") == 0
    en_tokens = counter.count("Budget governor enforces hard cost and latency SLAs.")
    ar_tokens = counter.count("متحكم الميزانية يفرض حدود التكلفة وزمن الاستجابة.")
    assert en_tokens >= 6
    assert ar_tokens >= 8


def test_cached_input_tokens_apply_50_to_90_percent_discount(sdc_t05_s15_mod: Any) -> None:
    uncached_cost, zero_savings = sdc_t05_s15_mod.compute_step_cost_usd(
        tier="frontier",
        uncached_input_tokens=10_000,
        cached_input_tokens=0,
        reasoning_tokens=0,
        output_tokens=0,
    )
    cached_cost, cache_savings = sdc_t05_s15_mod.compute_step_cost_usd(
        tier="frontier",
        uncached_input_tokens=0,
        cached_input_tokens=10_000,
        reasoning_tokens=0,
        output_tokens=0,
    )
    assert zero_savings == 0.0
    assert cached_cost == pytest.approx(uncached_cost * 0.25, rel=1e-4)
    assert cache_savings == pytest.approx(uncached_cost * 0.75, rel=1e-4)


def test_reasoning_tokens_billed_separately_and_reduced_on_downgrade(sdc_t05_s15_mod: Any) -> None:
    high_cost, _ = sdc_t05_s15_mod.compute_step_cost_usd(
        tier="frontier",
        uncached_input_tokens=500,
        cached_input_tokens=500,
        reasoning_tokens=600,
        output_tokens=200,
    )
    low_cost, _ = sdc_t05_s15_mod.compute_step_cost_usd(
        tier="fast",
        uncached_input_tokens=500,
        cached_input_tokens=500,
        reasoning_tokens=80,
        output_tokens=200,
    )
    assert high_cost > low_cost * 5


def test_soft_downgrade_triggers_at_75_percent_and_completes(sdc_t05_s15_mod: Any) -> None:
    workload = sdc_t05_s15_mod.build_default_incident_workload(5)
    policy = sdc_t05_s15_mod.BudgetPolicy(
        max_steps=6,
        max_total_tokens=10_000,
        max_cost_usd=0.045,
        max_e2e_latency_ms=4_500.0,
        max_step_ttft_ms=650.0,
        soft_downgrade_ratio=0.75,
    )
    report = sdc_t05_s15_mod.run_governed_workflow(workload, policy)
    assert report.status == "COMPLETED"
    assert report.completed_steps == 5
    assert report.final_tier == "fast"
    assert report.final_reasoning_effort == "low"
    assert report.downgraded_at_step is not None
    assert any("SOFT_DOWNGRADE" in e for e in report.events)
    assert report.cached_input_tokens > 0
    assert report.total_cache_savings_usd > 0.0


def test_lowering_soft_downgrade_ratio_from_075_to_050_increases_savings(sdc_t05_s15_mod: Any) -> None:
    workload = sdc_t05_s15_mod.build_default_incident_workload(5)
    policy_75 = sdc_t05_s15_mod.BudgetPolicy(
        max_steps=6,
        max_total_tokens=10_000,
        max_cost_usd=0.045,
        max_e2e_latency_ms=4_500.0,
        max_step_ttft_ms=650.0,
        soft_downgrade_ratio=0.75,
    )
    policy_50 = policy_75.model_copy(update={"soft_downgrade_ratio": 0.50})

    rep_75 = sdc_t05_s15_mod.run_governed_workflow(workload, policy_75)
    rep_50 = sdc_t05_s15_mod.run_governed_workflow(workload, policy_50)
    sav_75 = sdc_t05_s15_mod.build_savings_report(workload, rep_75, 0.75)
    sav_50 = sdc_t05_s15_mod.build_savings_report(workload, rep_50, 0.50)

    assert rep_75.status == "COMPLETED" and rep_50.status == "COMPLETED"
    assert rep_50.downgraded_at_step is not None and rep_75.downgraded_at_step is not None
    assert rep_50.downgraded_at_step < rep_75.downgraded_at_step
    assert sav_50.governed_cost_usd < sav_75.governed_cost_usd
    assert sav_50.savings_percent > sav_75.savings_percent
    assert sav_50.latency_reduction_percent > sav_75.latency_reduction_percent


def test_hard_cost_cap_circuit_breaker_stops_before_runaway_spend(sdc_t05_s15_mod: Any) -> None:
    workload = sdc_t05_s15_mod.build_default_incident_workload(12)
    policy = sdc_t05_s15_mod.BudgetPolicy(
        max_steps=12,
        max_total_tokens=50_000,
        max_cost_usd=0.012,
        max_e2e_latency_ms=20_000.0,
        max_step_ttft_ms=700.0,
        soft_downgrade_ratio=0.50,
    )
    report = sdc_t05_s15_mod.run_governed_workflow(workload, policy)
    assert report.status == "HARD_COST_CAP_EXCEEDED"
    assert 0 < report.completed_steps < 12
    assert report.total_cost_usd <= policy.max_cost_usd


def test_hard_e2e_latency_sla_circuit_breaker_with_injectable_clock(sdc_t05_s15_mod: Any) -> None:
    workload = sdc_t05_s15_mod.build_default_incident_workload(10)
    policy = sdc_t05_s15_mod.BudgetPolicy(
        max_steps=10,
        max_total_tokens=50_000,
        max_cost_usd=1.00,
        max_e2e_latency_ms=1_900.0,
        max_step_ttft_ms=650.0,
        soft_downgrade_ratio=0.50,
    )
    clock = sdc_t05_s15_mod.DeterministicClock(start_seconds=500.0)
    report = sdc_t05_s15_mod.run_governed_workflow(workload, policy, clock=clock)
    assert report.status == "LATENCY_SLA_EXCEEDED"
    assert report.completed_steps < 10
    assert report.total_e2e_latency_ms <= policy.max_e2e_latency_ms


def test_ttft_sla_breach_triggers_immediate_circuit_break(sdc_t05_s15_mod: Any) -> None:
    slow_step = sdc_t05_s15_mod.AgentStepSpec(
        step_name="stalled_stream",
        static_prefix_prompt="System prompt prefix.",
        dynamic_user_prompt="Run slow diagnostic query.",
        output_text="Partial output.",
        ttft_override_ms=920.0,
        e2e_override_ms=1100.0,
    )
    policy = sdc_t05_s15_mod.BudgetPolicy(
        max_steps=4,
        max_total_tokens=10_000,
        max_cost_usd=0.50,
        max_e2e_latency_ms=4_000.0,
        max_step_ttft_ms=500.0,
        soft_downgrade_ratio=0.75,
    )
    report = sdc_t05_s15_mod.run_governed_workflow([slow_step, slow_step], policy)
    assert report.status == "TTFT_SLA_EXCEEDED"
    assert report.completed_steps == 1
    assert report.max_observed_ttft_ms == pytest.approx(920.0)


def test_step_cap_and_token_cap_enforced(sdc_t05_s15_mod: Any) -> None:
    workload = sdc_t05_s15_mod.build_default_incident_workload(6)
    step_policy = sdc_t05_s15_mod.BudgetPolicy(
        max_steps=2,
        max_total_tokens=50_000,
        max_cost_usd=1.0,
        max_e2e_latency_ms=10_000.0,
        max_step_ttft_ms=700.0,
    )
    step_rep = sdc_t05_s15_mod.run_governed_workflow(workload, step_policy)
    assert step_rep.status == "STEP_CAP_EXCEEDED"
    assert step_rep.completed_steps == 2

    tok_policy = sdc_t05_s15_mod.BudgetPolicy(
        max_steps=6,
        max_total_tokens=1_500,
        max_cost_usd=1.0,
        max_e2e_latency_ms=10_000.0,
        max_step_ttft_ms=700.0,
    )
    tok_rep = sdc_t05_s15_mod.run_governed_workflow(workload, tok_policy)
    assert tok_rep.status == "TOKEN_CAP_EXCEEDED"
    assert tok_rep.total_tokens <= 1_500


def test_numpy_percentile_sla_summary_across_fleet(sdc_t05_s15_mod: Any) -> None:
    workload = sdc_t05_s15_mod.build_default_incident_workload(5)
    p1 = sdc_t05_s15_mod.BudgetPolicy(max_cost_usd=0.045, max_e2e_latency_ms=4_500.0, soft_downgrade_ratio=0.75)
    p2 = p1.model_copy(update={"soft_downgrade_ratio": 0.50})
    p3 = sdc_t05_s15_mod.BudgetPolicy(max_cost_usd=0.015, max_e2e_latency_ms=2_000.0, soft_downgrade_ratio=0.50)

    r1 = sdc_t05_s15_mod.run_governed_workflow(workload, p1)
    r2 = sdc_t05_s15_mod.run_governed_workflow(workload, p2)
    r3 = sdc_t05_s15_mod.run_governed_workflow(workload, p3)
    sla = sdc_t05_s15_mod.compute_sla_percentiles([r1, r2, r3])

    assert sla.run_count == 3
    assert sla.ttft_p95_ms >= sla.ttft_p50_ms > 0
    assert sla.e2e_latency_p95_ms >= sla.e2e_latency_p50_ms > 0
    assert sla.cost_p95_usd >= sla.cost_p50_usd > 0
    assert sla.completion_rate == pytest.approx(2 / 3, abs=1e-3)


def test_budget_policy_rejects_ttft_gt_e2e_sla(sdc_t05_s15_mod: Any) -> None:
    with pytest.raises(ValueError, match="max_step_ttft_ms"):
        sdc_t05_s15_mod.BudgetPolicy(max_step_ttft_ms=5000.0, max_e2e_latency_ms=2000.0)


def test_recursive_openai_strict_schema_on_budget_report(sdc_t05_s15_mod: Any) -> None:
    strict = sdc_t05_s15_mod.enforce_openai_strict_schema(
        sdc_t05_s15_mod.SavingsComparisonReport.model_json_schema()
    )
    assert strict["additionalProperties"] is False
    assert set(strict["required"]) == set(strict["properties"].keys())
    assert all("default" not in prop for prop in strict["properties"].values())


def test_hex_safe_finops_redaction_preserves_trace_ids_and_hashes(sdc_t05_s15_mod: Any) -> None:
    trace_id = "abcdef12345678901098765432abcdef"
    sha = "1098765432" + "a" * 54
    log_line = f"trace={trace_id} hash={sha} key=sk-ant-SecretKey12345678 id=1098765432 mobile=0551234567"
    cleaned, hits = sdc_t05_s15_mod.redact_finops_metadata(log_line)
    assert hits == 3
    assert trace_id in cleaned
    assert sha in cleaned
    assert "sk-ant-" not in cleaned
    assert "[REDACTED_SECRET]" in cleaned
    assert "[REDACTED_SA_ID]" in cleaned
    assert "[REDACTED_SA_MOBILE]" in cleaned


def test_main_entrypoint_passes_cleanly(sdc_t05_s15_mod: Any) -> None:
    assert sdc_t05_s15_mod.main() == 0
