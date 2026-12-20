"""Strict Proof-of-Build checkpoint tests for Station 19 (Production Eval & Incident Response)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError


def test_strict_pydantic_forbids_unknown_fields(sdc_t01_s19_mod: Any) -> None:
    """OnlineEvalThresholds and ReleaseConfig must enforce Pydantic v2 extra='forbid'."""
    with pytest.raises(ValidationError):
        sdc_t01_s19_mod.OnlineEvalThresholds(unknown_limit=0.5)


def test_healthy_otel_jsonl_window_is_ok_with_no_rollback(
    sdc_t01_s19_mod: Any, sdc_t01_s19_traces_path: Path
) -> None:
    """Baseline OpenTelemetry JSONL window must classify as OK with zero alerts and no rollback."""
    lkg = sdc_t01_s19_mod.ReleaseConfig(prompt_version="prompt_v2.3", model="gpt-4.1-mini")
    records = sdc_t01_s19_mod.load_otel_traces_jsonl(
        sdc_t01_s19_traces_path, window_filter="healthy_baseline"
    )
    assert len(records) == 8
    assert all(r.schema_version == "otel_genai_jsonl_v1" for r in records)

    report = sdc_t01_s19_mod.evaluate_trace_window(
        records, window_label="healthy_baseline", last_known_good=lkg
    )
    assert report.overall_severity == "OK"
    assert report.alerts == []
    assert report.rollback.should_rollback is False
    assert report.rollback.target_config == lkg


def test_incident_canary_window_triggers_sev1_sev2_and_rollback(
    sdc_t01_s19_mod: Any, sdc_t01_s19_traces_path: Path
) -> None:
    """Canary regression window must fire SEV1+SEV2 alerts and revert prompt_v2.4-canary -> prompt_v2.3."""
    lkg = sdc_t01_s19_mod.ReleaseConfig(prompt_version="prompt_v2.3", model="gpt-4.1-mini")
    records = sdc_t01_s19_mod.load_otel_traces_jsonl(
        sdc_t01_s19_traces_path, window_filter="incident_canary_v2_4"
    )
    report = sdc_t01_s19_mod.evaluate_trace_window(
        records, window_label="incident_canary_v2_4", last_known_good=lkg
    )
    codes = {a.code for a in report.alerts}
    assert report.overall_severity == "SEV1"
    assert {
        "HIGH_ERROR_RATE",
        "CITATION_VERIFIER_SURGE",
        "SAFETY_INJECTION_SURGE",
        "TTFT_P95_BREACH",
        "E2E_P95_BREACH",
        "ABSTENTION_SPIKE",
    }.issubset(codes)
    assert report.rollback.should_rollback is True
    assert report.rollback.from_config.prompt_version == "prompt_v2.4-canary"
    assert report.rollback.target_config == lkg


def test_exact_numpy_linear_p95_matches_report(
    sdc_t01_s19_mod: Any, sdc_t01_s19_traces_path: Path
) -> None:
    """TTFT p95 and E2E p95 must exactly match numpy.percentile(..., 95, method='linear')."""
    lkg = sdc_t01_s19_mod.ReleaseConfig(prompt_version="prompt_v2.3", model="gpt-4.1-mini")
    records = sdc_t01_s19_mod.load_otel_traces_jsonl(
        sdc_t01_s19_traces_path, window_filter="incident_canary_v2_4"
    )
    report = sdc_t01_s19_mod.evaluate_trace_window(
        records, window_label="incident_canary_v2_4", last_known_good=lkg
    )
    expected_ttft = round(
        float(np.percentile([r.attributes["gen_ai.response.ttft_ms"] for r in records], 95, method="linear")),
        2,
    )
    expected_e2e = round(
        float(np.percentile([r.duration_ms for r in records], 95, method="linear")),
        2,
    )
    assert report.ttft_p95_ms == expected_ttft
    assert report.e2e_p95_ms == expected_e2e


def test_live_opentelemetry_sdk_emitter_roundtrips_into_detector(sdc_t01_s19_mod: Any) -> None:
    """Real opentelemetry-sdk TracerProvider spans must flow cleanly into evaluate_trace_window."""
    lkg = sdc_t01_s19_mod.ReleaseConfig(prompt_version="prompt_v2.3", model="gpt-4.1-mini")
    live_spans = sdc_t01_s19_mod.emit_live_otel_prod_spans(
        [
            {
                "model": "gpt-4.1-canary",
                "prompt_version": "prompt_v2.5",
                "ttft_ms": 480.0,
                "duration_ms": 1150.0,
                "query": "Live query from user@sdc.sa with sk-proj-AABBCCDDEEFF1122",
                "abstained": True,
                "citation_valid": False,
                "safety_triggered": False,
                "http_status": 200,
                "cost_usd": 0.012,
            },
            {
                "model": "gpt-4.1-canary",
                "prompt_version": "prompt_v2.5",
                "ttft_ms": 110.0,
                "duration_ms": 320.0,
                "query": "Normal live query",
                "abstained": False,
                "citation_valid": True,
                "safety_triggered": False,
                "http_status": 200,
                "cost_usd": 0.002,
            },
        ]
    )
    assert len(live_spans) == 2
    assert all(len(sp.trace_id) == 32 and len(sp.span_id) == 16 for sp in live_spans)

    report = sdc_t01_s19_mod.evaluate_trace_window(
        live_spans, window_label="live_sdk_window", last_known_good=lkg
    )
    assert report.overall_severity == "SEV1"
    assert report.rollback.should_rollback is True
    assert report.rollback.target_config == lkg


def test_sev2_only_window_does_not_trigger_sev1_rollback(sdc_t01_s19_mod: Any) -> None:
    """Latency/abstention SEV2 breaches without SEV1 error/citation failures must NOT force rollback."""
    lkg = sdc_t01_s19_mod.ReleaseConfig(prompt_version="prompt_v2.3", model="gpt-4.1-mini")
    spans = sdc_t01_s19_mod.emit_live_otel_prod_spans(
        [
            {
                "model": "gpt-4.1-mini",
                "prompt_version": "prompt_v2.4-tuned",
                "ttft_ms": 420.0,
                "duration_ms": 980.0,
                "query": "Slow but accurate policy query",
                "abstained": False,
                "citation_valid": True,
                "safety_triggered": False,
                "http_status": 200,
            }
            for _ in range(4)
        ]
    )
    report = sdc_t01_s19_mod.evaluate_trace_window(
        spans, window_label="sev2_latency_only", last_known_good=lkg
    )
    assert report.overall_severity == "SEV2"
    assert report.rollback.should_rollback is False
    assert {a.code for a in report.alerts} == {"TTFT_P95_BREACH", "E2E_P95_BREACH"}


def test_sanitizer_scrubs_hyphenated_secrets_and_saudi_pdpl_pii(sdc_t01_s19_mod: Any) -> None:
    """Sanitizer must scrub sk-, sk-proj-, sk-ant-, sk_, ghp_, hf_, Bearer, email, Saudi phone, IBAN, and ID."""
    dirty = (
        "Contact ahmad@riyadh.sa or +966551234567 / 0509876543, ID 1098765432, "
        "IBAN SA4420000001234567890123, keys: sk-9876543210abcdef, sk-proj-9988776655443322, "
        "sk-ant-api03-ABCDEF123456, sk_legacy_12345678, ghp_AbCdEfGhIjKlMnOpQrStUvWx, "
        "hf_ZzYyXxWwVvUuTtSsRrQq, Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig"
    )
    cleaned = sdc_t01_s19_mod.sanitize_trace_text(dirty)
    assert sdc_t01_s19_mod.contains_unsanitized_sensitive_data(cleaned) == []
    for raw_secret in (
        "ahmad@riyadh.sa",
        "+966551234567",
        "0509876543",
        "1098765432",
        "SA4420000001234567890123",
        "sk-9876543210abcdef",
        "sk-proj-9988776655443322",
        "sk-ant-api03-ABCDEF123456",
        "sk_legacy_12345678",
        "ghp_AbCdEfGhIjKlMnOpQrStUvWx",
        "hf_ZzYyXxWwVvUuTtSsRrQq",
        "eyJhbGciOiJIUzI1NiJ9.payload.sig",
    ):
        assert raw_secret not in cleaned


def test_incident_to_regression_exporter_writes_sanitized_jsonl(
    sdc_t01_s19_mod: Any, sdc_t01_s19_traces_path: Path, tmp_path: Path
) -> None:
    """Exported golden regression JSONL must include all failing traces with zero PII/secret leakage."""
    records = sdc_t01_s19_mod.load_otel_traces_jsonl(
        sdc_t01_s19_traces_path, window_filter="incident_canary_v2_4"
    )
    out_file = tmp_path / "exported_regressions.jsonl"
    cases = sdc_t01_s19_mod.export_sanitized_regression_cases(records, output_jsonl_path=out_file)

    assert len(cases) == 6
    assert out_file.is_file()
    raw_jsonl = out_file.read_text(encoding="utf-8")
    assert sdc_t01_s19_mod.contains_unsanitized_sensitive_data(raw_jsonl) == []
    parsed_lines = [json.loads(line) for line in raw_jsonl.splitlines() if line.strip()]
    assert len(parsed_lines) == 6
    assert all(line["schema_version"] == "golden_regression_case_v1" for line in parsed_lines)


def test_healthy_window_exports_zero_regression_cases(
    sdc_t01_s19_mod: Any, sdc_t01_s19_traces_path: Path
) -> None:
    """A clean healthy baseline window must not pollute the golden regression suite."""
    records = sdc_t01_s19_mod.load_otel_traces_jsonl(
        sdc_t01_s19_traces_path, window_filter="healthy_baseline"
    )
    assert sdc_t01_s19_mod.export_sanitized_regression_cases(records) == []


def test_empty_window_raises_value_error(sdc_t01_s19_mod: Any) -> None:
    """Evaluating an empty trace sequence must fail explicitly rather than dividing by zero."""
    lkg = sdc_t01_s19_mod.ReleaseConfig(prompt_version="prompt_v2.3", model="gpt-4.1-mini")
    with pytest.raises(ValueError, match="empty"):
        sdc_t01_s19_mod.evaluate_trace_window([], window_label="empty", last_known_good=lkg)


def test_cli_json_output_contains_windows_and_regressions(
    sdc_t01_s19_mod: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI --json runner must exit 0 and emit valid JSON with healthy/incident windows and regressions."""
    rc = sdc_t01_s19_mod.main(["--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["healthy_window"]["overall_severity"] == "OK"
    assert payload["incident_window"]["overall_severity"] == "SEV1"
    assert payload["incident_window"]["rollback"]["should_rollback"] is True
    assert len(payload["exported_regressions"]) == 6
