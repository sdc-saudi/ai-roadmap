"""Proof-of-Build checkpoint tests for Track 01 / Station 17 (Reliability & Load Testing)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pytest

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_numpy_percentiles_exact_match(sdc_t01_s17_mod: Any) -> None:
    vals = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
    p50, p95, p99 = sdc_t01_s17_mod.compute_percentiles(vals)
    exp = np.percentile(np.asarray(vals), [50.0, 95.0, 99.0])
    assert p50 == pytest.approx(float(exp[0]), rel=1e-4)
    assert p95 == pytest.approx(float(exp[1]), rel=1e-4)
    assert p99 == pytest.approx(float(exp[2]), rel=1e-4)
    assert sdc_t01_s17_mod.compute_percentiles([]) == (0.0, 0.0, 0.0)


@pytest.mark.asyncio
async def test_streaming_asgi_transport_measures_incremental_ttft_below_e2e(sdc_t01_s17_mod: Any) -> None:
    app = sdc_t01_s17_mod.create_streaming_app(prefill_dim=72, decode_dim=32)
    report = await sdc_t01_s17_mod.run_sse_load_test(
        app=app,
        total_requests=10,
        concurrency=3,
        max_tokens=14,
        cache_bust_ratio=1.0,
        slo=sdc_t01_s17_mod.SLOConfig(
            max_ttft_p95_ms=500.0,
            max_e2e_p95_ms=1000.0,
            max_error_rate=0.0,
            min_throughput_tok_per_sec=10.0,
        ),
    )
    assert report.errors == 0
    assert report.slo_passed is True
    assert report.ttft_p50_ms > 0.0
    assert report.ttft_p50_ms < report.e2e_p50_ms
    assert report.tpot_p50_ms > 0.0
    assert report.throughput_tok_per_sec > 10.0


@pytest.mark.asyncio
async def test_cache_hit_vs_cache_busting_quantifies_latency_and_cost_gap(sdc_t01_s17_mod: Any) -> None:
    impact = await sdc_t01_s17_mod.compare_cache_profiles(total_requests=12, concurrency=4, max_tokens=10)
    assert impact.cached_profile.cache_hit_rate == pytest.approx(1.0)
    assert impact.cache_busting_profile.cache_hit_rate == pytest.approx(0.0)
    assert impact.cache_busting_profile.ttft_p95_ms > impact.cached_profile.ttft_p95_ms
    assert impact.ttft_p95_inflation_ratio > 1.0
    assert impact.cost_multiplier == pytest.approx(20.0, rel=1e-2)


@pytest.mark.asyncio
@pytest.mark.parametrize("fault_mode", ["upstream_503", "rate_limit_429", "partial_stream_error"])
async def test_fault_injection_triggers_slo_failure_and_counts_errors(
    sdc_t01_s17_mod: Any, fault_mode: str
) -> None:
    app = sdc_t01_s17_mod.create_streaming_app(
        fault_indices={0, 2, 4},
        default_fault_mode=fault_mode,
    )
    report = await sdc_t01_s17_mod.run_sse_load_test(
        app=app,
        total_requests=10,
        concurrency=4,
        max_tokens=8,
        cache_bust_ratio=1.0,
        slo=sdc_t01_s17_mod.SLOConfig(
            max_ttft_p95_ms=500.0,
            max_e2e_p95_ms=1000.0,
            max_error_rate=0.05,
            min_throughput_tok_per_sec=1.0,
        ),
    )
    assert report.errors == 3
    assert report.error_rate == pytest.approx(0.3)
    assert report.slo_passed is False
    assert any("error rate" in v.lower() for v in report.slo_violations)


def test_google_sre_sev1_fast_burn_alert_1h_5m_14_4x(sdc_t01_s17_mod: Any) -> None:
    # SLO=99.9% -> budget=0.001; 1.5% error rate -> 15.0x burn rate (>= 14.4x)
    rep = sdc_t01_s17_mod.evaluate_multi_window_burn_rate(
        sdc_t01_s17_mod.MultiWindowBurnInput(
            slo_target=0.999,
            window_5m_error_rate=0.015,
            window_1h_error_rate=0.015,
            window_30m_error_rate=0.010,
            window_6h_error_rate=0.007,
            window_30d_error_rate=0.00025,
        )
    )
    assert rep.severity == "SEV1_PAGE"
    assert rep.sev1_fast_burn_triggered is True
    assert rep.burn_rate_1h == pytest.approx(15.0)
    assert rep.burn_rate_5m == pytest.approx(15.0)
    assert rep.budget_consumed_pct == pytest.approx(25.0)
    assert rep.remaining_budget_pct == pytest.approx(75.0)


def test_google_sre_sev2_slow_burn_alert_6h_30m_6x(sdc_t01_s17_mod: Any) -> None:
    # SLO=99.9% -> budget=0.001; 0.65% error rate -> 6.5x burn rate (>= 6.0x, < 14.4x)
    rep = sdc_t01_s17_mod.evaluate_multi_window_burn_rate(
        sdc_t01_s17_mod.MultiWindowBurnInput(
            slo_target=0.999,
            window_5m_error_rate=0.0065,
            window_1h_error_rate=0.0065,
            window_30m_error_rate=0.0065,
            window_6h_error_rate=0.0065,
            window_30d_error_rate=0.0005,
        )
    )
    assert rep.severity == "SEV2_TICKET"
    assert rep.sev1_fast_burn_triggered is False
    assert rep.sev2_slow_burn_triggered is True
    assert rep.remaining_budget_pct == pytest.approx(50.0)


def test_google_sre_anti_flap_suppresses_alert_when_short_window_recovered(sdc_t01_s17_mod: Any) -> None:
    # Long 1h/6h windows still elevated, but 5m & 30m short windows recovered -> must return OK (no flapping!)
    rep = sdc_t01_s17_mod.evaluate_multi_window_burn_rate(
        sdc_t01_s17_mod.MultiWindowBurnInput(
            slo_target=0.999,
            window_5m_error_rate=0.0005,
            window_1h_error_rate=0.020,
            window_30m_error_rate=0.001,
            window_6h_error_rate=0.009,
            window_30d_error_rate=0.0001,
        )
    )
    assert rep.severity == "OK"
    assert rep.sev1_fast_burn_triggered is False
    assert rep.sev2_slow_burn_triggered is False
    assert rep.remaining_budget_pct == pytest.approx(90.0)


def test_live_url_client_builder_and_dual_mode_banner(sdc_t01_s17_mod: Any) -> None:
    banner = sdc_t01_s17_mod.build_runtime_mode_banner(force_offline=True)
    assert "MODE=OFFLINE_STREAMING_ASGI" in banner
    client = sdc_t01_s17_mod.build_load_client(base_url="http://127.0.0.1:8000/")
    assert str(client.base_url).rstrip("/") == "http://127.0.0.1:8000"


def test_locustfile_reference_ast_and_weighted_task_contract(sdc_t01_s17_locust_mod: Any) -> None:
    src = (EXAMPLES_DIR / "locustfile.reference.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    classes = [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
    assert "AISSEServiceUser" in classes
    user_cls = sdc_t01_s17_locust_mod.AISSEServiceUser
    assert hasattr(user_cls, "stream_cache_busting_prompt")
    assert hasattr(user_cls, "stream_cached_faq_prompt")
    assert hasattr(user_cls, "probe_health")


def test_end_to_end_main_passes(sdc_t01_s17_mod: Any) -> None:
    assert sdc_t01_s17_mod.main() == 0
