"""Strict Proof-of-Build checkpoint tests for Station 18 (Governance & AI FinOps TCO)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError


def test_strict_pydantic_forbids_unknown_fields(sdc_t01_s18_mod: Any) -> None:
    """All FinOps contracts must enforce Pydantic v2 extra='forbid'."""
    with pytest.raises(ValidationError):
        sdc_t01_s18_mod.WorkloadProfile(
            scenario_name="bad",
            monthly_requests=1000,
            avg_input_tokens=500,
            avg_output_tokens=100,
            unknown_field=True,
        )


def test_baseline_vs_optimized_tco_savings_and_infra_components(sdc_t01_s18_mod: Any) -> None:
    """Governed FinOps architecture must slash total TCO while explicitly accounting for vector/reranker infra."""
    baseline_prof, optimized_prof = sdc_t01_s18_mod.default_saudi_enterprise_profiles(50_000)
    base = sdc_t01_s18_mod.calculate_monthly_tco(baseline_prof)
    opt = sdc_t01_s18_mod.calculate_monthly_tco(optimized_prof)

    assert base.vector_db_cost_usd > 0.0
    assert base.embedding_cost_usd > 0.0
    assert base.reranker_cost_usd > 0.0
    assert base.infra_total_cost_usd == pytest.approx(
        base.vector_db_cost_usd + base.embedding_cost_usd + base.reranker_cost_usd, abs=0.02
    )
    assert opt.total_monthly_tco_usd < base.total_monthly_tco_usd * 0.40
    assert opt.prompt_cache_savings_usd > 0.0
    assert opt.batch_api_savings_usd > 0.0


def test_prompt_caching_write_and_read_economics(sdc_t01_s18_mod: Any) -> None:
    """Higher prompt-cache hit rates must strictly reduce input LLM spend and report exact savings."""
    base_prof = sdc_t01_s18_mod.WorkloadProfile(
        scenario_name="no_prompt_cache",
        monthly_requests=40_000,
        avg_input_tokens=2_000,
        avg_output_tokens=200,
        prompt_cache_hit_rate=0.0,
        cached_prefix_fraction=0.70,
        prompt_cache_write_fraction=0.0,
    )
    cached_prof = base_prof.model_copy(
        update={
            "scenario_name": "with_prompt_cache",
            "prompt_cache_hit_rate": 0.80,
            "prompt_cache_write_fraction": 0.05,
        }
    )
    no_cache = sdc_t01_s18_mod.calculate_monthly_tco(base_prof)
    with_cache = sdc_t01_s18_mod.calculate_monthly_tco(cached_prof)

    assert with_cache.llm_input_cost_usd < no_cache.llm_input_cost_usd
    assert with_cache.prompt_cache_savings_usd == pytest.approx(
        no_cache.llm_total_cost_usd - with_cache.llm_total_cost_usd, abs=0.05
    )


def test_batch_api_50_percent_discount_math(sdc_t01_s18_mod: Any) -> None:
    """Routing 100% of async workload to Batch API must halve LLM token spend exactly."""
    sync_prof = sdc_t01_s18_mod.WorkloadProfile(
        scenario_name="sync_only",
        monthly_requests=20_000,
        avg_input_tokens=1_000,
        avg_output_tokens=400,
        batch_api_share=0.0,
    )
    batch_prof = sync_prof.model_copy(
        update={"scenario_name": "batch_only", "batch_api_share": 1.0}
    )
    sync_tco = sdc_t01_s18_mod.calculate_monthly_tco(sync_prof)
    batch_tco = sdc_t01_s18_mod.calculate_monthly_tco(batch_prof)

    assert batch_tco.llm_total_cost_usd == pytest.approx(sync_tco.llm_total_cost_usd * 0.50, abs=0.02)
    assert batch_tco.batch_api_savings_usd == pytest.approx(sync_tco.llm_total_cost_usd * 0.50, abs=0.02)


def test_reasoning_token_multipliers_scale_overhead_monotonically(sdc_t01_s18_mod: Any) -> None:
    """Thinking-token overhead must increase strictly from none -> low -> medium -> high."""
    costs: list[float] = []
    for effort in ("none", "low", "medium", "high"):
        prof = sdc_t01_s18_mod.WorkloadProfile(
            scenario_name=f"reasoning_{effort}",
            monthly_requests=10_000,
            avg_input_tokens=1_000,
            avg_output_tokens=300,
            reasoning_effort=effort,
        )
        tco = sdc_t01_s18_mod.calculate_monthly_tco(prof)
        costs.append(tco.llm_reasoning_overhead_cost_usd)

    assert costs[0] == 0.0
    assert costs[0] < costs[1] < costs[2] < costs[3]
    # high (3.0x) must be exactly 6x low (0.5x)
    assert costs[3] == pytest.approx(costs[1] * 6.0, rel=1e-4)


def test_vector_db_and_reranker_tco_toggle(sdc_t01_s18_mod: Any) -> None:
    """Disabling reranker must drop reranker cost to 0 while keeping vector DB and embedding costs intact."""
    with_rr = sdc_t01_s18_mod.WorkloadProfile(
        scenario_name="with_rr",
        monthly_requests=60_000,
        avg_input_tokens=1_200,
        avg_output_tokens=250,
    )
    no_rr = with_rr.model_copy(
        update={
            "scenario_name": "no_rr",
            "vector_infra": with_rr.vector_infra.model_copy(update={"reranker_enabled": False}),
        }
    )
    tco_with = sdc_t01_s18_mod.calculate_monthly_tco(with_rr)
    tco_no = sdc_t01_s18_mod.calculate_monthly_tco(no_rr)

    assert tco_with.reranker_cost_usd == pytest.approx(120.0, abs=0.01)
    assert tco_no.reranker_cost_usd == 0.0
    assert tco_no.vector_db_cost_usd == tco_with.vector_db_cost_usd
    assert tco_no.embedding_cost_usd == tco_with.embedding_cost_usd


def test_tenant_spend_cap_circuit_breaker_all_four_states(sdc_t01_s18_mod: Any) -> None:
    """Circuit-breaker must transition cleanly at 80%, 90%, and 100% thresholds."""
    policy = sdc_t01_s18_mod.TenantBudgetPolicy(
        tenant_id="tenant_jeddah",
        monthly_budget_usd=1_000.0,
    )
    ok = sdc_t01_s18_mod.evaluate_tenant_spend_cap(policy, 799.0)
    soft = sdc_t01_s18_mod.evaluate_tenant_spend_cap(policy, 800.0)
    degrade = sdc_t01_s18_mod.evaluate_tenant_spend_cap(policy, 900.0)
    block = sdc_t01_s18_mod.evaluate_tenant_spend_cap(policy, 1_000.0)

    assert ok.state == "OK" and ok.allow_request is True and ok.routed_model == policy.primary_model
    assert soft.state == "SOFT_ALERT" and soft.allow_request is True and soft.http_status == 200
    assert (
        degrade.state == "DEGRADE_TO_FAST_MODEL"
        and degrade.allow_request is True
        and degrade.routed_model == policy.fallback_fast_model
    )
    assert (
        block.state == "HARD_CAP_BLOCK"
        and block.allow_request is False
        and block.http_status == 429
        and block.routed_model is None
    )


def test_numpy_percentiles_and_sensitivity_grid(sdc_t01_s18_mod: Any) -> None:
    """NumPy workload distribution and sensitivity grid must preserve monotonic ordering."""
    _, opt_prof = sdc_t01_s18_mod.default_saudi_enterprise_profiles(50_000)
    dist = sdc_t01_s18_mod.simulate_token_cost_percentiles(opt_prof, sample_size=1_500, seed=42)
    assert dist.input_tokens_p50 < dist.input_tokens_p95 < dist.input_tokens_p99
    assert dist.cost_per_req_p50_usd < dist.cost_per_req_p95_usd < dist.cost_per_req_p99_usd

    grid = sdc_t01_s18_mod.run_sensitivity_grid(opt_prof)
    assert len(grid) == 9
    at_50k = [p for p in grid if p.monthly_requests == 50_000]
    assert at_50k[0].total_monthly_tco_usd > at_50k[1].total_monthly_tco_usd > at_50k[2].total_monthly_tco_usd


def test_bilingual_tiktoken_counting(sdc_t01_s18_mod: Any) -> None:
    """Bilingual tokenizer must return positive counts for Arabic and English prompts."""
    ar_toks, backend = sdc_t01_s18_mod.count_tokens_bilingual("حوكمة الذكاء الاصطناعي ونظام حماية البيانات الشخصية")
    en_toks, _ = sdc_t01_s18_mod.count_tokens_bilingual("AI governance and personal data protection law")
    assert ar_toks > 0 and en_toks > 0
    assert backend in {"tiktoken:o200k_base", "airgapped_bpe_fallback"}


def test_cli_json_audit_is_deterministic(sdc_t01_s18_mod: Any, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI --json output must be valid, deterministic, and hash-identical across runs."""
    rc1 = sdc_t01_s18_mod.main(["--requests", "50000", "--json"])
    out1 = json.loads(capsys.readouterr().out)
    rc2 = sdc_t01_s18_mod.main(["--requests", "50000", "--json"])
    out2 = json.loads(capsys.readouterr().out)

    assert rc1 == 0 and rc2 == 0
    assert out1["schema_version"] == "finops_tco_audit_v2"
    assert out1["audit_hash"] == out2["audit_hash"]
    assert len(out1["spend_cap_checks"]) == 4


def test_worksheet_is_unprefilled_and_covers_pdpl_and_nist_rmf(sdc_t01_s18_station_dir: Path) -> None:
    """Case-study worksheet must remain genuinely un-prefilled, cover Saudi SDAIA/PDPL + NIST AI RMF, and keep no notebook."""
    assert not (sdc_t01_s18_station_dir / "notebook.ipynb").exists(), "Station 18 must stay notebook-free"
    ws_text = (sdc_t01_s18_station_dir / "worksheet.md").read_text(encoding="utf-8")

    # Verify genuinely un-prefilled fillable placeholders
    assert ws_text.count("[ ... ]") >= 15
    assert ws_text.count("<!-- اكتب قرارك هنا -->") >= 10
    # Verify Saudi SDAIA / PDPL & NIST AI RMF coverage
    for required_term in ("SDAIA", "PDPL", "NIST AI RMF", "Govern", "Map", "Measure", "Manage"):
        assert required_term in ws_text, f"worksheet.md missing required governance term: {required_term}"
    # Verify Arabic hygiene: zero tatweels and zero ASCII commas adjacent to Arabic letters
    assert "\u0640" not in ws_text
    assert not re.search(r"[\u0600-\u06FF]\s*,|,\s*[\u0600-\u06FF]", ws_text)
