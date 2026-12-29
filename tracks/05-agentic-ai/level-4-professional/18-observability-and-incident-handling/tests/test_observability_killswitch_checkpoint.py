"""Proof-of-Build checkpoint tests for Station 18 (Observability & Incident Handling)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest


def test_otel_pipeline_emits_genai_semconv_and_exports_jsonl(
    sdc_t05_s18_mod: Any, tmp_path: Path
) -> None:
    clock = sdc_t05_s18_mod.DeterministicClock(1_760_000_000.0)
    jsonl_path = tmp_path / "spans.jsonl"
    pipeline = sdc_t05_s18_mod.AgentTelemetryPipeline(jsonl_path=jsonl_path, clock=clock)

    pipeline.record_agent_step_span(
        run_id="run-101",
        tool_name="fetch_ticket",
        model="gpt-5.2-mini",
        system="openai",
        input_tokens=512,
        output_tokens=140,
        cost_usd=0.0032,
        latency_ms=245.5,
        injection_blocked=False,
    )

    spans = pipeline.get_finished_spans()
    assert len(spans) == 1
    attrs = spans[0].attributes or {}
    assert attrs["gen_ai.system"] == "openai"
    assert attrs["gen_ai.request.model"] == "gpt-5.2-mini"
    assert attrs["gen_ai.usage.input_tokens"] == 512
    assert attrs["gen_ai.usage.output_tokens"] == 140
    assert attrs["gen_ai.agent.run_id"] == "run-101"
    assert attrs["gen_ai.agent.tool.name"] == "fetch_ticket"
    assert attrs["gen_ai.agent.cost_usd"] == pytest.approx(0.0032)
    assert attrs["gen_ai.agent.injection_blocked"] is False
    assert attrs["gen_ai.agent.latency_ms"] == pytest.approx(245.5)

    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    assert len(lines[0]["trace_id"]) == 32
    assert len(lines[0]["span_id"]) == 16
    assert lines[0]["attributes"]["gen_ai.agent.tool.name"] == "fetch_ticket"
    pipeline.shutdown()


def test_hex_safe_pii_and_secret_redacting_span_processor(
    sdc_t05_s18_mod: Any, tmp_path: Path
) -> None:
    clock = sdc_t05_s18_mod.DeterministicClock(1_760_000_000.0)
    jsonl_path = tmp_path / "redacted.jsonl"
    pipeline = sdc_t05_s18_mod.AgentTelemetryPipeline(jsonl_path=jsonl_path, clock=clock)

    hex_trace_id = "a1b2c3d41098765432e5f6a7b8c9d0e1"
    sha256_digest = "f0e1d2c3b4a5201234567890abcdef1234567890abcdef1234567890abcdef12"
    raw_note = (
        f"trace={hex_trace_id} sha={sha256_digest} "
        "email=noura@riyadh.sa mobile=+966551234567 alt=0509876543 "
        "nid=1055443322 iqama=2123456789 iban=SA0380000000608010167519 "
        "k1=sk-proj-AbCdEf1234567890 k2=sk-ant-XyZ987654321000 "
        "k3=ghp_1234567890abcdefghij k4=hf_AbCdEfGhIjKlMnOpQr"
    )

    pipeline.record_agent_step_span(
        run_id="run-pii",
        tool_name="audit_note",
        note=raw_note,
    )

    exported_note = str((pipeline.get_finished_spans()[0].attributes or {})["gen_ai.agent.note"])
    # Hex digests containing 10-digit sequences starting with 1 or 2 MUST stay untouched
    assert hex_trace_id in exported_note
    assert sha256_digest in exported_note
    # All PII and secrets MUST be redacted before export
    for sensitive in (
        "noura@riyadh.sa",
        "+966551234567",
        "0509876543",
        "1055443322",
        "2123456789",
        "SA0380000000608010167519",
        "sk-proj-",
        "sk-ant-",
        "ghp_",
        "hf_",
    ):
        assert sensitive not in exported_note
    assert "[REDACTED_EMAIL]" in exported_note
    assert "[REDACTED_SA_PHONE]" in exported_note
    assert "[REDACTED_SA_ID]" in exported_note
    assert "[REDACTED_SA_IBAN]" in exported_note
    assert "[REDACTED_SECRET]" in exported_note
    assert pipeline.redactor.redaction_count >= 10
    pipeline.shutdown()


def test_detects_alternating_tool_oscillation_ab_ab(sdc_t05_s18_mod: Any) -> None:
    clock = sdc_t05_s18_mod.DeterministicClock(1_760_000_000.0)
    pipeline = sdc_t05_s18_mod.AgentTelemetryPipeline(clock=clock)
    analyzer = sdc_t05_s18_mod.AgentTelemetryAnalyzer(clock=clock)

    for tool in ("search_kb", "fetch_ticket", "search_kb", "fetch_ticket"):
        clock.advance(1.0)
        pipeline.record_agent_step_span(run_id="run-alt", tool_name=tool, cost_usd=0.002)

    report = analyzer.analyze_spans(pipeline.get_finished_spans())
    assert report.severity == "SEV1"
    assert report.recommended_mode == "FULL_HALT"
    assert "run-alt" in report.telemetry_snapshot.oscillation_runs
    assert "alternating_cycle:search_kb<->fetch_ticket" in report.telemetry_snapshot.oscillation_details["run-alt"]
    pipeline.shutdown()


def test_detects_repeated_identical_tool_loop_aaa(sdc_t05_s18_mod: Any) -> None:
    clock = sdc_t05_s18_mod.DeterministicClock(1_760_000_000.0)
    pipeline = sdc_t05_s18_mod.AgentTelemetryPipeline(clock=clock)
    analyzer = sdc_t05_s18_mod.AgentTelemetryAnalyzer(clock=clock)

    for _ in range(3):
        clock.advance(1.0)
        pipeline.record_agent_step_span(run_id="run-repeat", tool_name="retry_payment", cost_usd=0.002)

    report = analyzer.analyze_spans(pipeline.get_finished_spans())
    assert report.severity == "SEV1"
    assert "run-repeat" in report.telemetry_snapshot.oscillation_runs
    assert "repeated_tool_loop:retry_payment" in report.telemetry_snapshot.oscillation_details["run-repeat"]
    pipeline.shutdown()


def test_injectable_clock_sliding_window_cost_per_min_spike(sdc_t05_s18_mod: Any) -> None:
    clock = sdc_t05_s18_mod.DeterministicClock(1_760_000_000.0)
    pipeline = sdc_t05_s18_mod.AgentTelemetryPipeline(clock=clock)
    thresholds = sdc_t05_s18_mod.AnomalyThresholds(max_cost_per_min_usd=0.40, cost_window_seconds=60.0)
    analyzer = sdc_t05_s18_mod.AgentTelemetryAnalyzer(thresholds=thresholds, clock=clock)

    # Emit expensive spans inside the active 60s window
    for idx in range(3):
        clock.advance(5.0)
        pipeline.record_agent_step_span(
            run_id=f"run-cost-{idx}", tool_name="deep_research", cost_usd=0.20, latency_ms=300.0
        )

    spike_report = analyzer.analyze_spans(pipeline.get_finished_spans())
    assert spike_report.severity == "SEV1"
    assert spike_report.telemetry_snapshot.cost_per_min_usd == pytest.approx(0.60, rel=1e-4)
    assert any("cost_per_min_spike" in t for t in spike_report.triggers)

    # Advance injectable clock by 90 seconds so old spans slide out of the 60s window (zero sleep!)
    clock.advance(90.0)
    pipeline.record_agent_step_span(
        run_id="run-cost-fresh", tool_name="fetch_ticket", cost_usd=0.01, latency_ms=150.0
    )
    cooled_report = analyzer.analyze_spans(pipeline.get_finished_spans())
    assert cooled_report.telemetry_snapshot.cost_per_min_usd == pytest.approx(0.01, rel=1e-4)
    assert cooled_report.severity == "HEALTHY"
    pipeline.shutdown()


def test_injection_block_surge_triggers_sev1(sdc_t05_s18_mod: Any) -> None:
    clock = sdc_t05_s18_mod.DeterministicClock(1_760_000_000.0)
    pipeline = sdc_t05_s18_mod.AgentTelemetryPipeline(clock=clock)
    analyzer = sdc_t05_s18_mod.AgentTelemetryAnalyzer(clock=clock)

    for idx in range(4):
        clock.advance(1.0)
        pipeline.record_agent_step_span(
            run_id=f"run-inj-{idx}",
            tool_name="read_external_url",
            cost_usd=0.002,
            injection_blocked=(idx < 2),
        )

    report = analyzer.analyze_spans(pipeline.get_finished_spans())
    assert report.severity == "SEV1"
    assert report.telemetry_snapshot.injection_blocks == 2
    assert report.telemetry_snapshot.injection_block_rate == pytest.approx(0.5)
    assert any("injection_block_surge" in t for t in report.triggers)
    pipeline.shutdown()


def test_numpy_percentiles_and_error_rate_breach(sdc_t05_s18_mod: Any) -> None:
    clock = sdc_t05_s18_mod.DeterministicClock(1_760_000_000.0)
    pipeline = sdc_t05_s18_mod.AgentTelemetryPipeline(clock=clock)
    analyzer = sdc_t05_s18_mod.AgentTelemetryAnalyzer(clock=clock)

    latencies = [100.0, 200.0, 300.0, 400.0, 2000.0]
    for idx, lat in enumerate(latencies):
        clock.advance(1.0)
        pipeline.record_agent_step_span(
            run_id=f"run-lat-{idx}",
            tool_name=f"tool_{idx}",
            latency_ms=lat,
            error_message="upstream 503" if idx == 4 else None,
        )

    report = analyzer.analyze_spans(pipeline.get_finished_spans())
    assert report.telemetry_snapshot.p50_latency_ms == pytest.approx(300.0)
    assert report.telemetry_snapshot.p95_latency_ms == pytest.approx(1680.0)
    assert report.telemetry_snapshot.error_rate == pytest.approx(0.20)
    assert report.severity == "SEV1"
    assert any("error_rate_breach" in t for t in report.triggers)
    assert any("p95_latency_breach" in t for t in report.triggers)
    pipeline.shutdown()


def test_sev2_degraded_mode_blocks_writes_but_allows_reads(
    sdc_t05_s18_mod: Any, tmp_path: Path
) -> None:
    clock = sdc_t05_s18_mod.DeterministicClock(1_760_000_000.0)
    pipeline = sdc_t05_s18_mod.AgentTelemetryPipeline(clock=clock)
    analyzer = sdc_t05_s18_mod.AgentTelemetryAnalyzer(clock=clock)
    store = sdc_t05_s18_mod.PersistentKillSwitchStore(tmp_path / "ks.sqlite3")

    for idx, lat in enumerate([200.0, 300.0, 400.0, 2200.0]):
        clock.advance(1.0)
        pipeline.record_agent_step_span(run_id=f"run-s2-{idx}", tool_name=f"read_{idx}", latency_ms=lat)

    sev2_report = analyzer.analyze_spans(pipeline.get_finished_spans())
    assert sev2_report.severity == "SEV2"
    assert sev2_report.recommended_mode == "DEGRADED_READ_ONLY"

    state = store.apply_incident_report(sev2_report)
    assert state.mode == "DEGRADED_READ_ONLY"

    write_decision = store.authorize_tool_execution("transfer_funds", is_write=True)
    read_decision = store.authorize_tool_execution("get_balance", is_write=False)
    assert write_decision.allowed is False
    assert write_decision.route == "blocked_write_degraded_mode"
    assert read_decision.allowed is True
    assert read_decision.route == "read_only_fallback"
    pipeline.shutdown()


def test_full_halt_blocks_both_reads_and_writes(sdc_t05_s18_mod: Any, tmp_path: Path) -> None:
    store = sdc_t05_s18_mod.PersistentKillSwitchStore(tmp_path / "halt.sqlite3")
    store.set_mode("FULL_HALT", reason="SEV1 oscillation confirmed", actor="telemetry-analyzer")

    read_dec = store.authorize_tool_execution("fetch_ticket", is_write=False)
    write_dec = store.authorize_tool_execution("issue_refund", is_write=True)
    assert read_dec.allowed is False and read_dec.route == "static_fallback"
    assert write_dec.allowed is False and write_dec.route == "static_fallback"


def test_sqlite_wal_killswitch_persists_across_fresh_instance_restarts(
    sdc_t05_s18_mod: Any, tmp_path: Path
) -> None:
    db_path = tmp_path / "persistent_ks.sqlite3"
    store1 = sdc_t05_s18_mod.PersistentKillSwitchStore(db_path)
    assert store1.get_journal_mode() == "wal"
    assert store1.get_state().mode == "NORMAL"

    store1.set_mode("DEGRADED_READ_ONLY", reason="p95 latency spike", actor="analyzer")
    store1.set_mode("FULL_HALT", reason="injection surge", actor="analyzer")

    # Instantiate a completely fresh store pointing to the same SQLite file
    store2 = sdc_t05_s18_mod.PersistentKillSwitchStore(db_path)
    reloaded = store2.get_state()
    assert reloaded.mode == "FULL_HALT"
    assert reloaded.reason == "injection surge"
    assert len(store2.get_audit_history()) == 2


def test_human_verified_recovery_requires_operator_id(
    sdc_t05_s18_mod: Any, tmp_path: Path
) -> None:
    store = sdc_t05_s18_mod.PersistentKillSwitchStore(tmp_path / "recovery.sqlite3")
    store.set_mode("FULL_HALT", reason="SEV1 cost spike", actor="analyzer")

    with pytest.raises(ValueError, match="operator_id"):
        store.reset_mode("NORMAL", operator_id="  ", reason="Trying anonymous reset")

    recovered = store.reset_mode(
        "NORMAL",
        operator_id="sre-lead-09",
        reason="Patched oscillating tool and verified canary",
    )
    assert recovered.mode == "NORMAL"
    assert recovered.updated_by == "human:sre-lead-09"
    assert store.authorize_tool_execution("issue_refund", is_write=True).allowed is True


def test_structured_incident_report_json_export(sdc_t05_s18_mod: Any, tmp_path: Path) -> None:
    clock = sdc_t05_s18_mod.DeterministicClock(1_760_000_000.0)
    pipeline = sdc_t05_s18_mod.AgentTelemetryPipeline(clock=clock)
    analyzer = sdc_t05_s18_mod.AgentTelemetryAnalyzer(clock=clock)

    for tool in ("search", "search", "search"):
        clock.advance(1.0)
        pipeline.record_agent_step_span(run_id="run-export", tool_name=tool, cost_usd=0.01)

    report = analyzer.analyze_spans(pipeline.get_finished_spans())
    out_file = sdc_t05_s18_mod.export_incident_report(report, tmp_path / "inc.json")
    loaded = json.loads(out_file.read_text(encoding="utf-8"))

    assert loaded["severity"] == "SEV1"
    assert loaded["recommended_mode"] == "FULL_HALT"
    assert loaded["exported_span_count"] == 3
    assert loaded["telemetry_snapshot"]["oscillation_runs"] == ["run-export"]
    assert len(loaded["runbook_steps"]) >= 3
    pipeline.shutdown()


def test_empty_span_window_returns_clean_healthy_report(sdc_t05_s18_mod: Any) -> None:
    clock = sdc_t05_s18_mod.DeterministicClock(1_760_000_000.0)
    analyzer = sdc_t05_s18_mod.AgentTelemetryAnalyzer(clock=clock)
    report = analyzer.analyze_spans([])

    assert report.severity == "HEALTHY"
    assert report.recommended_mode == "NORMAL"
    assert report.exported_span_count == 0
    assert report.telemetry_snapshot.span_count == 0
    assert report.triggers == []


def test_main_entrypoint_passes_cleanly(sdc_t05_s18_mod: Any) -> None:
    assert sdc_t05_s18_mod.main() == 0
