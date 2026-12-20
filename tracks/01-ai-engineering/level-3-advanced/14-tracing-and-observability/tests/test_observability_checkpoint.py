"""Proof-of-Build test suite for Track 01 / Station 14 (OpenTelemetry GenAI Tracing & Observability)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest


def _assert_openai_strict_schema(node: Any) -> None:
    if isinstance(node, dict):
        assert "default" not in node
        if node.get("type") == "object" or "properties" in node:
            assert node.get("additionalProperties") is False
            props = node.get("properties", {})
            assert set(node.get("required", [])) == set(props.keys())
        for val in node.values():
            _assert_openai_strict_schema(val)
    elif isinstance(node, list):
        for item in node:
            _assert_openai_strict_schema(item)


def test_nested_parent_child_span_tree_preserves_trace_and_parent_ids(sdc_t01_s14_obs: Any) -> None:
    res = sdc_t01_s14_obs.execute_traced_rag(
        user_query="ما هي اتفاقية مستوى الخدمة SLA؟",
        tenant_id="tenant_riyadh",
        cassette_key="policy_sla",
    )
    records = sdc_t01_s14_obs.jsonl_exporter.records
    assert len(records) == 5

    by_name = {r.name: r for r in records}
    assert set(by_name.keys()) == {"rag.request", "rag.retrieve", "rag.rerank", "gen_ai.chat", "rag.verify"}

    root = by_name["rag.request"]
    assert root.parent_span_id is None
    assert root.trace_id == res.trace_id
    assert root.span_id == res.root_span_id

    for child_name in ("rag.retrieve", "rag.rerank", "gen_ai.chat", "rag.verify"):
        child = by_name[child_name]
        assert child.trace_id == root.trace_id
        assert child.parent_span_id == root.span_id
        assert child.span_id != root.span_id


def test_otel_genai_semantic_conventions_present_on_chat_span(sdc_t01_s14_obs: Any) -> None:
    res = sdc_t01_s14_obs.execute_traced_rag(
        user_query="ما هي اتفاقية SLA؟",
        tenant_id="tenant_riyadh",
        cassette_key="policy_sla",
    )
    chat_span = next(s for s in sdc_t01_s14_obs.memory_exporter.get_finished_spans() if s.name == "gen_ai.chat")
    attrs = dict(chat_span.attributes or {})

    assert attrs["gen_ai.system"] == "openai"
    assert attrs["gen_ai.operation.name"] == "chat"
    assert attrs["gen_ai.request.model"] == "gpt-4.1-mini"
    assert attrs["gen_ai.usage.input_tokens"] == 418
    assert attrs["gen_ai.usage.output_tokens"] == 96
    assert list(attrs["gen_ai.response.finish_reasons"]) == ["stop"]
    assert res.input_tokens == 418
    assert res.output_tokens == 96
    assert res.estimated_cost_usd > 0.0


@pytest.mark.parametrize(
    ("secret_sample", "expected_marker"),
    [
        ("sk-1234567890abcdef", "[SECRET_REDACTED]"),
        ("sk-proj-99887766554433221100", "[SECRET_REDACTED]"),
        ("sk-ant-api03-abcdef1234567890", "[SECRET_REDACTED]"),
        ("ghp_1234567890abcdefghij", "[SECRET_REDACTED]"),
        ("hf_AbCdEfGhIjKlMnOpQrStUv", "[SECRET_REDACTED]"),
        ("+966551234567", "[PHONE_REDACTED]"),
        ("0559876543", "[PHONE_REDACTED]"),
        ("SA0380000000608010167519", "[IBAN_REDACTED]"),
        ("1098765432", "[NATIONAL_ID_REDACTED]"),
        ("2198765432", "[NATIONAL_ID_REDACTED]"),
        ("engineer@sdc.sa", "[EMAIL_REDACTED]"),
    ],
)
def test_redactor_scrubs_hyphenated_secrets_and_saudi_pii(
    sdc_t01_s14_mod: Any, secret_sample: str, expected_marker: str
) -> None:
    cleaned = sdc_t01_s14_mod.redact_sensitive_text(f"payload={secret_sample}")
    assert secret_sample not in cleaned
    assert expected_marker in cleaned


def test_span_processor_redacts_before_both_inmemory_and_jsonl_exporters(sdc_t01_s14_obs: Any) -> None:
    sensitive_values = [
        "sara@sdc.sa",
        "+966501112233",
        "0554443322",
        "SA0380000000608010167519",
        "1087654321",
        "sk-proj-secret001122334455",
        "sk-ant-secret9988776655",
        "ghp_99887766554433221100",
        "hf_11223344556677889900",
    ]
    sdc_t01_s14_obs.execute_traced_rag(
        user_query=(
            "عميل sara@sdc.sa جوال +966501112233 بديل 0554443322 "
            "هوية 1087654321 حساب SA0380000000608010167519"
        ),
        tenant_id="tenant_riyadh",
        caller_metadata={
            "api_token_probe": "sk-proj-secret001122334455",
            "anthropic_probe": "sk-ant-secret9988776655",
            "github_probe": "ghp_99887766554433221100",
            "hf_probe": "hf_11223344556677889900",
        },
        cassette_key="pii_echo_probe",
    )

    jsonl_text = sdc_t01_s14_obs.jsonl_exporter.to_jsonl()
    mem_text = json.dumps(
        [
            {
                "name": s.name,
                "attrs": {k: str(v) for k, v in (s.attributes or {}).items()},
                "events": [{k: str(v) for k, v in (e.attributes or {}).items()} for e in s.events],
            }
            for s in sdc_t01_s14_obs.memory_exporter.get_finished_spans()
        ],
        ensure_ascii=False,
    )

    for raw_secret in sensitive_values:
        assert raw_secret not in jsonl_text
        assert raw_secret not in mem_text


def test_jsonl_exporter_writes_valid_station19_schema_to_file(
    sdc_t01_s14_mod: Any, tmp_path: Path
) -> None:
    out_file = tmp_path / "telemetry_spans.jsonl"
    obs = sdc_t01_s14_mod.ObservableRAGTracer(force_offline=True, jsonl_output_path=out_file)
    try:
        obs.execute_traced_rag(user_query="تحقق من SLA", tenant_id="tenant_riyadh", cassette_key="policy_sla")
    finally:
        obs.shutdown()

    lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5
    parsed = [json.loads(line) for line in lines]
    for rec in parsed:
        assert rec["schema_version"] == "otel_genai_jsonl_v1"
        assert len(rec["trace_id"]) == 32
        assert len(rec["span_id"]) == 16
        assert rec["duration_ms"] >= 0.0


def test_error_span_records_exception_and_marks_status_error(sdc_t01_s14_obs: Any) -> None:
    with pytest.raises(ValueError, match="Citation verification failed"):
        sdc_t01_s14_obs.execute_traced_rag(
            user_query="اختبار خطأ التحقق",
            tenant_id="tenant_riyadh",
            simulate_verify_error=True,
        )

    by_name = {r.name: r for r in sdc_t01_s14_obs.jsonl_exporter.records}
    assert by_name["rag.verify"].status == "ERROR"
    assert by_name["rag.request"].status == "ERROR"
    ver_span = next(s for s in sdc_t01_s14_obs.memory_exporter.get_finished_spans() if s.name == "rag.verify")
    assert any(ev.name == "exception" for ev in ver_span.events)


def test_exact_numpy_p50_p95_p99_and_bottleneck_attribution(sdc_t01_s14_mod: Any) -> None:
    report = sdc_t01_s14_mod.analyze_sample_traces_file()
    assert report.total_traces == 20
    assert report.bottleneck_span == "gen_ai.chat"
    assert report.bottleneck_share_pct > 80.0

    # Verify exact numpy.percentile math against fixture
    raw = json.loads(sdc_t01_s14_mod.DEFAULT_TRACES_SAMPLE_PATH.read_text(encoding="utf-8"))
    chat_vals = np.asarray([t["spans"]["gen_ai.chat"] for t in raw["traces"]], dtype=np.float64)
    chat_stats = report.per_span["gen_ai.chat"]
    assert chat_stats.p50_ms == pytest.approx(float(np.percentile(chat_vals, 50)), abs=1e-3)
    assert chat_stats.p95_ms == pytest.approx(float(np.percentile(chat_vals, 95)), abs=1e-3)
    assert chat_stats.p99_ms == pytest.approx(float(np.percentile(chat_vals, 99)), abs=1e-3)
    assert chat_stats.p99_ms > chat_stats.p95_ms > chat_stats.p50_ms


def test_analyze_exported_records_works_on_live_otel_output(sdc_t01_s14_mod: Any, sdc_t01_s14_obs: Any) -> None:
    for idx in range(3):
        sdc_t01_s14_obs.execute_traced_rag(
            user_query=f"استعلام رقم {idx}",
            tenant_id="tenant_riyadh",
            cassette_key="default_traced_reply",
        )
    report = sdc_t01_s14_mod.analyze_exported_records(sdc_t01_s14_obs.jsonl_exporter.records)
    assert report.total_traces == 3
    assert set(report.per_span.keys()) == {"rag.retrieve", "rag.rerank", "gen_ai.chat", "rag.verify"}
    assert all(st.count == 3 for st in report.per_span.values())


def test_openai_strict_schema_and_dual_mode_banner(sdc_t01_s14_mod: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    schema = sdc_t01_s14_mod.to_openai_strict_schema(sdc_t01_s14_mod.TracedAnswerPayload)
    _assert_openai_strict_schema(schema)

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert sdc_t01_s14_mod.build_runtime_mode_banner().startswith("MODE=OFFLINE_VCR_CASSETTE")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-test-000000000000")
    assert sdc_t01_s14_mod.build_runtime_mode_banner().startswith("MODE=LIVE_API")
    assert sdc_t01_s14_mod.build_runtime_mode_banner(force_offline=True).startswith("MODE=OFFLINE_VCR_CASSETTE")
