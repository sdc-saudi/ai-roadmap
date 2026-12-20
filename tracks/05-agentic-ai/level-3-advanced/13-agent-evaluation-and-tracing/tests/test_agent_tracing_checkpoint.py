"""Proof-of-Build Checkpoint Tests for Track 05 / Station 13 (Agent Evaluation and Tracing)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest


def test_real_otel_trace_and_span_ids_format(sdc_t05_s13_mod: Any, sdc_t05_s13_clock: Any) -> None:
    """OpenTelemetry SDK produces valid 32-hex trace_id and 16-hex span_id / parent_span_id."""
    harness = sdc_t05_s13_mod.OTelAgentTracerHarness(clock=sdc_t05_s13_clock)
    trace_id = harness.run_parallel_clean_trace()
    spans = harness.exporter.records_for_trace(trace_id)

    assert re.fullmatch(r"[0-9a-f]{32}", trace_id)
    assert len(spans) == 8  # root + 2 llm + parallel_tools + 3 parallel tools + create_ticket
    for span in spans:
        assert span.trace_id == trace_id
        assert re.fullmatch(r"[0-9a-f]{16}", span.span_id)
        if span.parent_span_id is not None:
            assert re.fullmatch(r"[0-9a-f]{16}", span.parent_span_id)


def test_genai_semantic_conventions_attributes_present(
    sdc_t05_s13_mod: Any, sdc_t05_s13_clock: Any
) -> None:
    """Exported spans carry gen_ai.* semantic convention attributes."""
    harness = sdc_t05_s13_mod.OTelAgentTracerHarness(clock=sdc_t05_s13_clock)
    trace_id = harness.run_parallel_clean_trace()
    spans = harness.exporter.records_for_trace(trace_id)

    llm_spans = [s for s in spans if s.kind == "llm"]
    tool_spans = [s for s in spans if s.kind == "tool"]
    assert len(llm_spans) == 2
    assert len(tool_spans) == 4

    for llm in llm_spans:
        assert llm.attributes["gen_ai.system"] == "openai"
        assert llm.attributes["gen_ai.request.model"] == "gpt-4.1-mini"
        assert llm.attributes["gen_ai.operation.name"] == "chat"
        assert llm.attributes["gen_ai.usage.input_tokens"] > 0
        assert llm.attributes["gen_ai.usage.output_tokens"] > 0

    for tool in tool_spans:
        assert tool.attributes["gen_ai.operation.name"] == "execute_tool"
        assert tool.attributes["gen_ai.tool.name"] == tool.name


def test_critical_path_beats_naive_sum_on_parallel_tools(
    sdc_t05_s13_mod: Any, sdc_t05_s13_clock: Any
) -> None:
    """Parallel tool branch (60ms, 140ms, 90ms) adds 140ms to critical path, NOT 290ms."""
    harness = sdc_t05_s13_mod.OTelAgentTracerHarness(clock=sdc_t05_s13_clock)
    trace_id = harness.run_parallel_clean_trace()
    spans = harness.exporter.records_for_trace(trace_id)

    report = sdc_t05_s13_mod.TraceEvaluator.evaluate_trace(
        spans,
        expected_tools={"get_order", "search_kb", "check_inventory", "create_ticket"},
        task_succeeded=True,
        optimal_steps=2,
    )
    # Exact wall-clock critical path: root overhead (15ms) + 240 + max(60, 140, 90) + 210 + 60 = 665ms
    assert report.critical_path_ms == 665.0
    # Leaf sum overcounts parallel tools: 240 + 60 + 140 + 90 + 210 + 60 = 800ms
    assert report.leaf_sum_ms == 800.0
    assert report.naive_sum_ms > report.leaf_sum_ms > report.critical_path_ms
    assert "search_kb" in report.critical_path_spans
    assert "get_order" not in report.critical_path_spans
    assert report.parallelism_speedup == round(800.0 / 665.0, 3)


def test_critical_path_nested_dag_branches(sdc_t05_s13_mod: Any) -> None:
    """Verify DAG critical path handles nested sequential sub-steps inside parallel branches."""
    SR = sdc_t05_s13_mod.SpanRecord
    spans = [
        SR(
            trace_id="a" * 32,
            span_id="0000000000000001",
            parent_span_id=None,
            name="root",
            kind="agent",
            start_ms=0.0,
            end_ms=130.0,
            duration_ms=130.0,
        ),
        # Branch A container [10, 120] = 110ms (sequential 40ms + 70ms)
        SR(
            trace_id="a" * 32,
            span_id="0000000000000002",
            parent_span_id="0000000000000001",
            name="branch_a",
            kind="agent",
            start_ms=10.0,
            end_ms=120.0,
            duration_ms=110.0,
        ),
        SR(
            trace_id="a" * 32,
            span_id="0000000000000003",
            parent_span_id="0000000000000002",
            name="a_step1",
            kind="tool",
            start_ms=10.0,
            end_ms=50.0,
            duration_ms=40.0,
        ),
        SR(
            trace_id="a" * 32,
            span_id="0000000000000004",
            parent_span_id="0000000000000002",
            name="a_step2",
            kind="tool",
            start_ms=50.0,
            end_ms=120.0,
            duration_ms=70.0,
        ),
        # Branch B concurrent [10, 105] = 95ms
        SR(
            trace_id="a" * 32,
            span_id="0000000000000005",
            parent_span_id="0000000000000001",
            name="branch_b",
            kind="tool",
            start_ms=10.0,
            end_ms=105.0,
            duration_ms=95.0,
        ),
    ]
    cp_ms, cp_names = sdc_t05_s13_mod.compute_critical_path_ms(spans)
    # Root overhead (20ms) + max(branch_a=110, branch_b=95) = 130ms
    assert cp_ms == 130.0
    assert cp_names == ["root", "branch_a", "a_step1", "a_step2"]


def test_find_orphan_spans_clean_vs_broken(sdc_t05_s13_mod: Any, sdc_t05_s13_clock: Any) -> None:
    """Clean trace has 0 orphans; broken parent_span_id is returned by find_orphan_spans."""
    harness = sdc_t05_s13_mod.OTelAgentTracerHarness(clock=sdc_t05_s13_clock)
    trace_id = harness.run_parallel_clean_trace()
    clean_spans = harness.exporter.records_for_trace(trace_id)
    assert sdc_t05_s13_mod.find_orphan_spans(clean_spans) == []

    orphan = sdc_t05_s13_mod.SpanRecord(
        trace_id=trace_id,
        span_id="deadbeef00000099",
        parent_span_id="ffffffffffffffff",
        name="dangling_tool",
        kind="tool",
        start_ms=700.0,
        end_ms=725.0,
        duration_ms=25.0,
    )
    broken_spans = [*clean_spans, orphan]
    assert sdc_t05_s13_mod.find_orphan_spans(broken_spans) == ["deadbeef00000099"]


def test_noisy_run_metrics_tool_ok_rate_precision_and_efficiency(
    sdc_t05_s13_mod: Any, sdc_t05_s13_clock: Any
) -> None:
    """Noisy run has tool_ok_rate == 0.667, reduced precision, and reduced step_efficiency."""
    harness = sdc_t05_s13_mod.OTelAgentTracerHarness(clock=sdc_t05_s13_clock)
    noisy_id = harness.run_noisy_trace()
    spans = harness.exporter.records_for_trace(noisy_id)

    report = sdc_t05_s13_mod.TraceEvaluator.evaluate_trace(
        spans,
        expected_tools={"search_kb", "create_ticket"},
        task_succeeded=True,
        optimal_steps=2,
    )
    assert report.tool_ok_rate == 0.667
    assert report.tool_precision == 0.667
    assert report.tool_recall == 1.0
    assert report.step_efficiency == 0.667
    assert report.critical_path_ms == 950.0


def test_pii_redacting_span_processor_redacts_before_export(
    sdc_t05_s13_mod: Any, sdc_t05_s13_clock: Any
) -> None:
    """PIIRedactingSpanProcessor strips Saudi ID/mobile/IBAN/email & API keys while preserving SHA-256."""
    expected_sha256 = "a1b2c3d4e5f61045678912a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6012345"
    harness = sdc_t05_s13_mod.OTelAgentTracerHarness(clock=sdc_t05_s13_clock)
    trace_id = harness.run_parallel_clean_trace(request_sha256=expected_sha256)
    spans = harness.exporter.records_for_trace(trace_id)

    root = next(s for s in spans if s.parent_span_id is None)
    ticket_span = next(s for s in spans if s.name == "create_ticket")

    user_input_exported = str(root.attributes["agent.user.input"])
    ticket_args_exported = str(ticket_span.attributes["agent.tool.args"])
    combined_redacted_fields = f"{user_input_exported}\n{ticket_args_exported}"

    for leaked in (
        "1045678912",
        "+966501234567",
        "ops.lead@example.sa",
        "SA0380000000608010167519",
        "sk-proj-secretValue1234567890",
    ):
        assert leaked not in combined_redacted_fields, f"Sensitive value leaked: {leaked}"

    assert "[REDACTED_SA_ID]" in user_input_exported
    assert "[REDACTED_SA_MOBILE]" in user_input_exported
    assert "[REDACTED_EMAIL]" in user_input_exported
    assert "[REDACTED_SA_IBAN]" in user_input_exported
    assert "[REDACTED_SECRET]" in ticket_args_exported
    # SHA-256 containing '1045678912' inside hex must remain intact
    assert root.attributes["agent.request.sha256"] == expected_sha256
    assert harness.pii_processor.redaction_count == 5


def test_hex_safe_redaction_preserves_trace_id_and_sha256(sdc_t05_s13_mod: Any) -> None:
    """Hex-safe regex boundaries MUST NOT corrupt 32-hex trace_ids or 64-hex SHA-256 digests."""
    trace_hex = "1234567890abcdef1234567890abcdef"
    sha256_hex = "a1b2c3d4e5f61045678912a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6012345"
    payload = (
        f"trace={trace_hex} sha256={sha256_hex} "
        "keys: sk-ant-api03-abcdef1234567890 hf_AbCdEfGhIjKlMnOpQrSt "
        "ghp_1234567890abcdefghij123456 mobile=0512345678"
    )
    cleaned, hits = sdc_t05_s13_mod.redact_pii_and_secrets(payload)
    assert trace_hex in cleaned
    assert sha256_hex in cleaned
    assert "sk-ant-" not in cleaned
    assert "hf_AbCdEf" not in cleaned
    assert "ghp_12345" not in cleaned
    assert "0512345678" not in cleaned
    assert hits == 4


def test_jsonl_langfuse_exporter_writes_valid_jsonl(
    sdc_t05_s13_mod: Any, sdc_t05_s13_clock: Any, tmp_path: Path
) -> None:
    """JsonlLangfuseExporter writes valid Langfuse-compatible JSONL lines with redacted attributes."""
    out_file = tmp_path / "traces.jsonl"
    harness = sdc_t05_s13_mod.OTelAgentTracerHarness(clock=sdc_t05_s13_clock, jsonl_path=out_file)
    trace_id = harness.run_parallel_clean_trace()

    assert out_file.is_file()
    lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 8

    parsed = [json.loads(line) for line in lines]
    assert all(obj["traceId"] == trace_id for obj in parsed)
    gen_types = [obj for obj in parsed if obj["type"] == "GENERATION"]
    assert len(gen_types) == 2
    assert all(obj["usage"]["total"] > 0 for obj in gen_types)
    assert "sk-proj-" not in out_file.read_text(encoding="utf-8")


def test_numpy_p50_p95_batch_summary_accuracy(
    sdc_t05_s13_mod: Any, sdc_t05_s13_clock: Any
) -> None:
    """Batch summary computes exact numpy.percentile p50 and p95 across multiple traced runs."""
    harness = sdc_t05_s13_mod.OTelAgentTracerHarness(clock=sdc_t05_s13_clock)
    scales = (0.8, 1.0, 1.1, 1.2, 1.6)
    reports = []
    for sc in scales:
        tid = harness.run_parallel_clean_trace(scale_factor=sc)
        reports.append(
            sdc_t05_s13_mod.TraceEvaluator.evaluate_trace(
                harness.exporter.records_for_trace(tid),
                expected_tools={"get_order", "search_kb", "check_inventory", "create_ticket"},
                task_succeeded=True,
                optimal_steps=2,
            )
        )
    summary = sdc_t05_s13_mod.TraceEvaluator.summarize_batch(reports)
    expected_cps = np.array([r.critical_path_ms for r in reports], dtype=float)
    assert summary.run_count == 5
    assert summary.critical_path_p50_ms == round(float(np.percentile(expected_cps, 50)), 3)
    assert summary.critical_path_p95_ms == round(float(np.percentile(expected_cps, 95)), 3)
    assert summary.critical_path_p95_ms > summary.critical_path_p50_ms
    assert summary.naive_sum_p95_ms > summary.critical_path_p95_ms


def test_injectable_clock_requires_zero_sleep(sdc_t05_s13_mod: Any) -> None:
    """Custom callable clock controls span start/end nanoseconds deterministically."""
    ticks = iter([100.0, 200.0])
    harness = sdc_t05_s13_mod.OTelAgentTracerHarness(clock=lambda: next(ticks))
    tid1 = harness.run_parallel_clean_trace()
    tid2 = harness.run_parallel_clean_trace()

    spans1 = harness.exporter.records_for_trace(tid1)
    spans2 = harness.exporter.records_for_trace(tid2)
    root1 = next(s for s in spans1 if s.parent_span_id is None)
    root2 = next(s for s in spans2 if s.parent_span_id is None)
    assert root1.start_ms == 100_000.0
    assert root2.start_ms == 200_000.0
    assert root1.duration_ms == 665.0
    assert root2.duration_ms == 665.0


def test_zero_tools_and_empty_validation_edge_cases(sdc_t05_s13_mod: Any) -> None:
    """Empty trace raises ValueError; tool-free trace handles precision/recall/tool_ok_rate cleanly."""
    with pytest.raises(ValueError, match="empty trace"):
        sdc_t05_s13_mod.TraceEvaluator.evaluate_trace([], set(), True, 1)

    with pytest.raises(ValueError, match="empty list"):
        sdc_t05_s13_mod.TraceEvaluator.summarize_batch([])

    root_only = [
        sdc_t05_s13_mod.SpanRecord(
            trace_id="b" * 32,
            span_id="0000000000000001",
            parent_span_id=None,
            name="llm.direct_answer",
            kind="llm",
            start_ms=0.0,
            end_ms=120.0,
            duration_ms=120.0,
            input_tokens=50,
            output_tokens=20,
        )
    ]
    report = sdc_t05_s13_mod.TraceEvaluator.evaluate_trace(
        root_only, expected_tools=set(), task_succeeded=True, optimal_steps=1
    )
    assert report.tool_precision == 1.0
    assert report.tool_recall == 1.0
    assert report.tool_ok_rate == 1.0
    assert report.step_efficiency == 1.0
    assert report.critical_path_ms == 120.0


def test_deterministic_clock_rejects_negative_advance(sdc_t05_s13_mod: Any) -> None:
    clock = sdc_t05_s13_mod.DeterministicClock()
    with pytest.raises(ValueError, match="non-negative"):
        clock.advance_ms(-5.0)
