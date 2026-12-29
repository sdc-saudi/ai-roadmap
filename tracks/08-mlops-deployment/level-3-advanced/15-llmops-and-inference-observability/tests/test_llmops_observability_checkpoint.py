"""Proof-of-Build checkpoint tests for Track 08 / Station 15 (LLMOps & Inference Observability)."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest
from prometheus_client import REGISTRY


def test_sse_stream_measures_exact_queue_wait_ttft_itl_and_tps(
    sdc_t08_s15_mod: Any, tmp_path: Path
) -> None:
    stack = sdc_t08_s15_mod.LLMOpsObservabilityStack(
        jsonl_path=tmp_path / "spans.jsonl",
        clock=sdc_t08_s15_mod.VirtualClock(200.0),
    )
    req = sdc_t08_s15_mod.StreamInferenceRequest(
        tenant_id="tenant-alpha",
        prompt_version="p-v1.0",
        prompt_text="Explain GenAI observability",
        input_tokens=500,
        cached_input_tokens=400,  # 100 uncached -> prefill = 18 + 100*0.18 = 36ms
        output_tokens=10,  # 9 decode steps * 20ms = 180ms
        queue_wait_ms=14.0,
        prefill_ms_per_uncached_token=0.18,
        decode_ms_per_token=20.0,
    )
    rec = asyncio.run(stack.invoke_and_observe(req))
    stack.shutdown()

    assert rec.queue_wait_ms == pytest.approx(14.0, abs=0.05)
    assert rec.ttft_ms == pytest.approx(14.0 + 36.0, abs=0.05)
    assert rec.mean_itl_ms == pytest.approx(20.0, abs=0.05)
    assert rec.total_ms == pytest.approx(50.0 + 180.0, abs=0.05)
    assert rec.output_tokens_per_sec == pytest.approx(50.0, rel=0.01)
    assert rec.prefix_cache_hit_ratio == pytest.approx(0.8, abs=1e-4)
    assert re.fullmatch(r"[0-9a-f]{32}", rec.trace_id)


def test_otel_parent_child_spans_and_genai_semantic_conventions(
    sdc_t08_s15_mod: Any, tmp_path: Path
) -> None:
    jsonl_file = tmp_path / "otel.jsonl"
    stack = sdc_t08_s15_mod.LLMOpsObservabilityStack(jsonl_path=jsonl_file)
    req = sdc_t08_s15_mod.StreamInferenceRequest(
        tenant_id="bank-ops",
        prompt_version="p-v1.0",
        prompt_text="Clean request prompt",
        input_tokens=300,
        cached_input_tokens=200,
        output_tokens=6,
    )
    asyncio.run(stack.invoke_and_observe(req))
    spans = stack.memory_exporter.get_finished_spans()
    stack.shutdown()

    by_name = {sp.name: sp for sp in spans}
    assert set(by_name.keys()) == {"llm.gateway.request", "llm.queue.wait", "llm.sse.stream"}

    root = by_name["llm.gateway.request"]
    q_span = by_name["llm.queue.wait"]
    s_span = by_name["llm.sse.stream"]

    # Real parent-child trace hierarchy verified
    assert q_span.parent.span_id == root.get_span_context().span_id
    assert s_span.parent.span_id == root.get_span_context().span_id
    assert root.attributes["gen_ai.system"] == "vllm"
    assert root.attributes["gen_ai.request.model"] == "qwen2.5-32b-instruct"
    assert root.attributes["gen_ai.usage.input_tokens"] == 300
    assert root.attributes["gen_ai.usage.cached_input_tokens"] == 200
    assert root.attributes["gen_ai.usage.output_tokens"] == 6
    assert "gen_ai.server.time_to_first_token" in s_span.attributes
    assert "gen_ai.server.time_per_output_token" in s_span.attributes
    assert s_span.attributes["gen_ai.response.finish_reasons"] == ("stop",)


def test_redacting_span_processor_scrubs_pdpl_and_secrets_while_preserving_hex_trace_ids(
    sdc_t08_s15_mod: Any, tmp_path: Path
) -> None:
    jsonl_file = tmp_path / "scrubbed.jsonl"
    stack = sdc_t08_s15_mod.LLMOpsObservabilityStack(jsonl_path=jsonl_file)
    trace_sample = "4bf92f3577b34da6a3ce929d0e0e4736"
    req = sdc_t08_s15_mod.StreamInferenceRequest(
        tenant_id="riyadh-finops",
        prompt_version="p-v1.0",
        prompt_text=(
            f"trace={trace_sample} path=/opt/models/qwen2.5 "
            "id=1098765432 phone=+966512345678 iban=SA0380000000608010167519 "
            "email=admin@bank.sa key=sk-proj-secret1234567890"
        ),
        input_tokens=120,
        cached_input_tokens=0,
        output_tokens=4,
    )
    asyncio.run(stack.invoke_and_observe(req))
    spans = stack.memory_exporter.get_finished_spans()
    stack.shutdown()

    root = next(sp for sp in spans if sp.name == "llm.gateway.request")
    preview = str(root.attributes["llmops.prompt_preview"])
    # Secrets & Saudi PDPL PII scrubbed
    assert "1098765432" not in preview
    assert "+966512345678" not in preview
    assert "SA0380000000608010167519" not in preview
    assert "admin@bank.sa" not in preview
    assert "sk-proj-secret1234567890" not in preview
    assert "[REDACTED_SA_ID]" in preview
    assert "[REDACTED_SA_PHONE]" in preview
    assert "[REDACTED_SA_IBAN]" in preview
    assert "[REDACTED_EMAIL]" in preview
    assert "[REDACTED_API_KEY]" in preview
    # Hex trace ID and path preserved intact!
    assert trace_sample in preview
    assert "/opt/models/qwen2.5" in preview

    # Verify JSONL export is also fully redacted and carries intact 32-hex trace_id
    lines = [json.loads(ln) for ln in jsonl_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3
    for row in lines:
        assert re.fullmatch(r"[0-9a-f]{32}", row["trace_id"])
        assert "1098765432" not in json.dumps(row)
        assert "sk-proj-" not in json.dumps(row)


def test_hex_safe_scrubber_preserves_uuids_and_digits_inside_hex_strings(
    sdc_t08_s15_mod: Any,
) -> None:
    text = (
        "otel_trace=a1234567890abcdef1234567890abcde "
        "uuid=550e8400-e29b-41d4-a716-446655440000 "
        "sha=1098765432abcdef"
    )
    assert sdc_t08_s15_mod.scrub_text(text) == text


def test_sensitive_attribute_keys_always_redacted(sdc_t08_s15_mod: Any) -> None:
    cleaned = sdc_t08_s15_mod.scrub_attributes(
        {
            "http.authorization": "raw-header-value",
            "llm.api_key": "plain-secret-value",
            "gen_ai.request.model": "qwen2.5-32b-instruct",
        }
    )
    assert cleaned["http.authorization"] == "[REDACTED_SECRET]"
    assert cleaned["llm.api_key"] == "[REDACTED_SECRET]"
    assert cleaned["gen_ai.request.model"] == "qwen2.5-32b-instruct"


def test_prefix_cache_discount_lowers_cost_and_ttft(
    sdc_t08_s15_mod: Any, tmp_path: Path
) -> None:
    stack = sdc_t08_s15_mod.LLMOpsObservabilityStack(jsonl_path=tmp_path / "cache.jsonl")
    cold_req = sdc_t08_s15_mod.StreamInferenceRequest(
        tenant_id="acme",
        prompt_version="p-v1.0",
        prompt_text="Cold prompt",
        input_tokens=1000,
        cached_input_tokens=0,
        output_tokens=10,
        queue_wait_ms=10.0,
    )
    warm_req = sdc_t08_s15_mod.StreamInferenceRequest(
        tenant_id="acme",
        prompt_version="p-v1.0",
        prompt_text="Warm prompt",
        input_tokens=1000,
        cached_input_tokens=800,
        output_tokens=10,
        queue_wait_ms=10.0,
    )
    cold = asyncio.run(stack.invoke_and_observe(cold_req))
    warm = asyncio.run(stack.invoke_and_observe(warm_req))
    stack.shutdown()

    assert warm.ttft_ms < cold.ttft_ms
    assert warm.cost_usd < cold.cost_usd
    assert warm.prefix_cache_hit_ratio == pytest.approx(0.8, abs=1e-4)


def test_isolated_prometheus_registry_exposes_histograms_without_polluting_global(
    sdc_t08_s15_mod: Any, tmp_path: Path
) -> None:
    stack = sdc_t08_s15_mod.LLMOpsObservabilityStack(jsonl_path=tmp_path / "prom.jsonl")
    req = sdc_t08_s15_mod.StreamInferenceRequest(
        tenant_id="t1",
        prompt_version="p-v1.0",
        prompt_text="Prometheus check",
        input_tokens=200,
        cached_input_tokens=100,
        output_tokens=5,
    )
    asyncio.run(stack.invoke_and_observe(req))
    stack.shutdown()

    # Global default Prometheus registry MUST NOT contain our isolated station metrics
    global_names = {m.name for m in REGISTRY.collect()}
    assert "llm_ttft_seconds" not in global_names

    local_names = {m.name for m in stack.metrics.registry.collect()}
    assert "llm_ttft_seconds" in local_names
    assert "llm_itl_seconds" in local_names
    assert "llm_queue_wait_seconds" in local_names
    assert "llm_tokens" in local_names or "llm_tokens_total" in local_names


def test_metrics_http_endpoint_returns_prometheus_exposition_format(
    sdc_t08_s15_lab_result: dict[str, Any],
) -> None:
    text = sdc_t08_s15_lab_result["metrics_text"]
    assert "llm_ttft_seconds_bucket" in text
    assert "llm_itl_seconds_bucket" in text
    assert "llm_queue_wait_seconds_bucket" in text
    assert "llm_tokens_total" in text
    assert "llm_cost_usd_total" in text


def test_prompt_version_regression_detector_flags_p_v2_ttft_spike(
    sdc_t08_s15_lab_result: dict[str, Any],
) -> None:
    reg = sdc_t08_s15_lab_result["regression"]
    assert reg["status"] == "REGRESSION"
    assert reg["candidate_ttft_p95_ms"] > reg["baseline_ttft_p95_ms"]
    assert reg["ttft_change_pct"] > 100.0


def test_tenant_cost_attribution_and_cache_hit_summary(
    sdc_t08_s15_lab_result: dict[str, Any],
) -> None:
    costs = sdc_t08_s15_lab_result["tenant_costs"]
    summary = sdc_t08_s15_lab_result["version_summary"]
    assert costs["riyadh-finops"] > costs["jeddah-logistics"] > 0.0
    assert summary["p-v1.0"]["avg_cache_hit_ratio"] > 0.70
    assert summary["p-v2.0"]["avg_cache_hit_ratio"] == 0.0


def test_virtual_clock_rejects_negative_advance(sdc_t08_s15_mod: Any) -> None:
    vc = sdc_t08_s15_mod.VirtualClock(10.0)
    with pytest.raises(ValueError, match="backwards"):
        vc.advance(-0.5)


def test_run_observability_lab_end_to_end(sdc_t08_s15_lab_result: dict[str, Any]) -> None:
    assert len(sdc_t08_s15_lab_result["records"]) == 5
    assert sdc_t08_s15_lab_result["span_count"] == 15
    assert sdc_t08_s15_lab_result["jsonl_line_count"] == 15
    assert Path(sdc_t08_s15_lab_result["jsonl_path"]).is_file()
