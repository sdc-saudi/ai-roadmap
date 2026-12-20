"""Proof-of-Build Checkpoint Tests for Station 11 (Multi-Agent Coordination)."""

from __future__ import annotations

import ast
import hashlib
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError


def _assert_recursive_openai_strict(node: Any) -> None:
    """Verify additionalProperties=False, all properties required, and 0 default keys recursively."""
    if isinstance(node, list):
        for item in node:
            _assert_recursive_openai_strict(item)
        return
    if not isinstance(node, dict):
        return
    assert "default" not in node, f"Found forbidden 'default' key in strict schema: {node}"
    if node.get("type") == "object" or "properties" in node:
        assert node.get("additionalProperties") is False
        props = node.get("properties", {})
        assert set(node.get("required", [])) == set(props.keys())
    for val in node.values():
        _assert_recursive_openai_strict(val)


def test_simple_task_single_agent_wins_without_token_waste(
    sdc_t05_s11_mod: Any,
    sdc_t05_s11_cassette_path: Path,
) -> None:
    """Single Agent matches Multi-Agent accuracy (1.0) on simple lookup with far fewer tokens."""
    harness = sdc_t05_s11_mod.MultiAgentBenchmarkHarness(
        force_offline=True,
        cassette_path=sdc_t05_s11_cassette_path,
    )
    simple_task = sdc_t05_s11_mod.build_default_benchmark_tasks()[0]
    sa = harness.run_single_agent(simple_task)
    ma = harness.run_multi_agent(simple_task, handoff_mode="structured")

    assert sa.accuracy == 1.0
    assert ma.accuracy == 1.0
    assert ma.total_tokens > sa.total_tokens
    alpha_tok = sdc_t05_s11_mod.compute_token_amplification(ma.total_tokens, sa.total_tokens)
    assert alpha_tok > 1.3


def test_complex_zatca_evaluator_optimizer_recovers_missing_fact_in_round_2(
    sdc_t05_s11_mod: Any,
    sdc_t05_s11_cassette_path: Path,
) -> None:
    """LangGraph Evaluator-Optimizer catches missing clearance_window_sec in R1 and fixes it in R2."""
    harness = sdc_t05_s11_mod.MultiAgentBenchmarkHarness(
        force_offline=True,
        cassette_path=sdc_t05_s11_cassette_path,
    )
    zatca_task = sdc_t05_s11_mod.build_default_benchmark_tasks()[1]
    sa = harness.run_single_agent(zatca_task)
    ma = harness.run_multi_agent(zatca_task, handoff_mode="structured")

    assert sa.accuracy < 1.0
    assert "clearance_window_sec" in sa.missing_fact_keys
    assert ma.status == "approved"
    assert ma.rounds_used == 2
    assert ma.accuracy == 1.0
    assert ma.context_loss_drift == 0.0
    assert ma.accuracy - sa.accuracy > 0.20


def test_structured_handoff_zero_drift_vs_lossy_prose_drift(
    sdc_t05_s11_mod: Any,
    sdc_t05_s11_cassette_path: Path,
) -> None:
    """Structured Pydantic HandoffPacket preserves 100% of facts while lossy prose suffers severe drift."""
    harness = sdc_t05_s11_mod.MultiAgentBenchmarkHarness(
        force_offline=True,
        cassette_path=sdc_t05_s11_cassette_path,
    )
    pdpl_task = sdc_t05_s11_mod.build_default_benchmark_tasks()[2]
    ma_struct = harness.run_multi_agent(pdpl_task, handoff_mode="structured")
    ma_prose = harness.run_multi_agent(pdpl_task, handoff_mode="unstructured_prose")

    assert ma_struct.context_loss_drift == 0.0
    assert ma_prose.context_loss_drift >= 0.50
    assert len(ma_prose.missing_fact_keys) >= 2
    assert ma_struct.accuracy > ma_prose.accuracy


def test_deterministic_max_rounds_escalation_prevents_infinite_loop(
    sdc_t05_s11_mod: Any,
    sdc_t05_s11_cassette_path: Path,
) -> None:
    """Unresolvable conflicts terminate cleanly at max_rounds=3 with status='escalated_max_rounds'."""
    harness = sdc_t05_s11_mod.MultiAgentBenchmarkHarness(
        force_offline=True,
        cassette_path=sdc_t05_s11_cassette_path,
        max_rounds=3,
    )
    esc_task = sdc_t05_s11_mod.build_escalation_task()
    res = harness.run_multi_agent(esc_task, handoff_mode="structured", max_rounds=3)

    assert res.status == "escalated_max_rounds"
    assert res.rounds_used == 3
    assert res.handoff_count >= 5


def test_full_benchmark_report_metrics_and_decisions(
    sdc_t05_s11_mod: Any,
    sdc_t05_s11_cassette_path: Path,
) -> None:
    """Full Dual-Mode benchmark recommends Single Agent on simple tasks and Multi-Agent on multi-source tasks."""
    harness = sdc_t05_s11_mod.MultiAgentBenchmarkHarness(
        force_offline=True,
        cassette_path=sdc_t05_s11_cassette_path,
    )
    report = harness.run_full_benchmark()
    decisions = {row.task_id: row.recommended_architecture for row in report.per_task}

    assert report.mode == "OFFLINE_VCR_CASSETTE"
    assert decisions["t1_simple_sla_lookup"] == "single_agent"
    assert decisions["t2_zatca_vat_compliance_ar"] == "multi_agent_structured"
    assert decisions["t3_pdpl_cross_border_audit"] == "multi_agent_structured"
    assert report.mean_token_amplification > 1.5
    assert report.mean_accuracy_gain > 0.10
    assert report.mean_structured_drift == 0.0
    assert report.mean_prose_drift > 0.50
    assert report.escalation_verified is True


def test_a2a_agent_cards_and_delegation_contract_validation(sdc_t05_s11_mod: Any) -> None:
    """A2A AgentCards cover all 4 roles and TaskDelegationContract enforces strict boundaries."""
    cards = sdc_t05_s11_mod.build_a2a_agent_cards()
    roles = {c.role for c in cards}
    assert roles == {"orchestrator", "researcher", "synthesizer", "evaluator"}
    assert all(c.protocol_version == "a2a/0.3" for c in cards)

    contract = sdc_t05_s11_mod.TaskDelegationContract(
        contract_id="A2A-TEST-1",
        delegator_id="agent.orchestrator.v1",
        delegatee_id="agent.researcher.v1",
        task_id="t2_zatca_vat_compliance_ar",
        objective="Audit ZATCA rules",
        required_fact_keys=("vat_rate", "qr_tlv_tags"),
        max_rounds=3,
        token_budget=4000,
    )
    assert contract.max_rounds == 3
    with pytest.raises(ValidationError):
        sdc_t05_s11_mod.TaskDelegationContract(
            contract_id="BAD",
            delegator_id="a",
            delegatee_id="b",
            task_id="t",
            objective="x",
            required_fact_keys=(),
            max_rounds=99,
            token_budget=50,
        )


def test_handoff_packet_serialization_isolation(sdc_t05_s11_mod: Any) -> None:
    """Structured rendering includes typed evidence_facts; prose rendering omits them."""
    fact = sdc_t05_s11_mod.EvidenceFact(
        fact_id="F1",
        key="vat_rate",
        value="15%",
        source_ref="policy:zatca_phase2",
    )
    structured_pkt = sdc_t05_s11_mod.HandoffPacket(
        packet_id="PKT-1",
        task_id="t2",
        round_num=1,
        sender="researcher",
        recipient="synthesizer",
        handoff_mode="structured",
        objective="Audit",
        evidence_facts=(fact,),
        constraints=("sar_currency_only",),
        prose_summary="High-level summary without numbers.",
    )
    prose_pkt = structured_pkt.model_copy(update={"handoff_mode": "unstructured_prose"})

    s_out = structured_pkt.render_for_recipient()
    p_out = prose_pkt.render_for_recipient()
    assert "evidence_facts" in s_out and "15%" in s_out
    assert "evidence_facts" not in p_out and "15%" not in p_out


def test_tiktoken_exact_counting_bilingual(sdc_t05_s11_mod: Any) -> None:
    """count_tokens uses tiktoken cl100k_base deterministically on Arabic and English text."""
    en_tokens = sdc_t05_s11_mod.count_tokens("Multi-agent coordination benchmark")
    ar_tokens = sdc_t05_s11_mod.count_tokens("تنسيق الوكلاء المتعددين بالريال السعودي")
    assert en_tokens > 0
    assert ar_tokens > en_tokens  # Arabic UTF-8 scripts expand in cl100k_base BPE
    assert sdc_t05_s11_mod.count_tokens("") == 0


def test_recursive_openai_strict_schema_invariants(sdc_t05_s11_mod: Any) -> None:
    """Exported tools and nested Pydantic models satisfy OpenAI strict=True invariants."""
    tools = sdc_t05_s11_mod.export_strict_openai_tools()
    assert len(tools) == 3
    for tool in tools:
        assert tool["strict"] is True
        _assert_recursive_openai_strict(tool["parameters"])

    nested_schema = sdc_t05_s11_mod.enforce_openai_strict_schema(
        sdc_t05_s11_mod.HandoffPacket.model_json_schema()
    )
    _assert_recursive_openai_strict(nested_schema)


def test_hex_safe_pii_and_multi_prefix_secret_redaction(sdc_t05_s11_mod: Any) -> None:
    """Redacts Saudi IDs, Saudi mobiles, and sk-/sk-proj-/sk-ant-/ghp_/hf_ keys while sparing SHA-256."""
    sha256_digest = hashlib.sha256(b"station-11-safe-digest").hexdigest()
    embedded_hex = f"a1{1098765432}ff{sha256_digest[:20]}"
    raw = (
        f"ID 1098765432 mobile +966512345678 keys sk-proj-AbCdEf1234567890 "
        f"sk-ant-XyZ9876543210987 ghp_1234567890abcdef1234 hf_abcdef1234567890 "
        f"digest={embedded_hex}"
    )
    cleaned, count = sdc_t05_s11_mod.redact_sensitive_pii(raw)

    assert count == 6
    assert "1098765432" not in cleaned.split("digest=")[0]
    assert "+966512345678" not in cleaned
    assert "sk-proj-" not in cleaned
    assert "sk-ant-" not in cleaned
    assert "ghp_" not in cleaned
    assert "hf_" not in cleaned
    assert embedded_hex in cleaned


def test_injectable_deterministic_clock_zero_sleep(
    sdc_t05_s11_mod: Any,
    sdc_t05_s11_cassette_path: Path,
) -> None:
    """Injectable clock produces deterministic elapsed_ms without any time.sleep calls."""
    ticks = iter([100.0, 100.25, 100.5, 100.75, 101.0, 101.25, 101.5, 101.75])
    harness = sdc_t05_s11_mod.MultiAgentBenchmarkHarness(
        force_offline=True,
        cassette_path=sdc_t05_s11_cassette_path,
        clock=lambda: next(ticks),
    )
    simple_task = sdc_t05_s11_mod.build_default_benchmark_tasks()[0]
    sa = harness.run_single_agent(simple_task)
    assert sa.elapsed_ms == pytest.approx(250.0, abs=1e-3)


def test_resolve_api_key_prefers_colab_userdata_then_env(
    sdc_t05_s11_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """resolve_api_key checks google.colab.userdata before os.environ."""
    fake_userdata = types.ModuleType("google.colab.userdata")
    fake_userdata.get = lambda name: "sk-proj-colab-secret-123456" if name == "OPENAI_API_KEY" else None
    fake_colab = types.ModuleType("google.colab")
    fake_colab.userdata = fake_userdata
    fake_google = types.ModuleType("google")
    fake_google.colab = fake_colab

    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-env-fallback-999999")
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
    monkeypatch.setitem(sys.modules, "google.colab.userdata", fake_userdata)

    assert sdc_t05_s11_mod.resolve_api_key("OPENAI_API_KEY") == "sk-proj-colab-secret-123456"
    assert "LIVE_API" in sdc_t05_s11_mod.build_runtime_mode_banner(force_offline=False)
    assert "OFFLINE_VCR_CASSETTE" in sdc_t05_s11_mod.build_runtime_mode_banner(force_offline=True)


def test_no_exec_or_keyword_llm_fake_in_source(sdc_t05_s11_mod: Any) -> None:
    """Verify legacy exec() calls and 2-string validation toggle are completely eliminated."""
    src_path = Path(sdc_t05_s11_mod.__file__)
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    called_names = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "exec" not in called_names
    assert "eval" not in called_names
    assert '"validation" in feedback' not in source
    assert "StateGraph" in source
    assert "respx" in source


def test_vcr_router_rejects_unknown_task_with_http_404(
    sdc_t05_s11_mod: Any,
    sdc_t05_s11_cassette_path: Path,
) -> None:
    """respx VCR transport fails loudly with HTTP 404 on unrecorded (task_id, role_key) pairs."""
    with sdc_t05_s11_mod.mount_multi_agent_vcr(sdc_t05_s11_cassette_path), httpx.Client() as client:
        resp = client.post(
            sdc_t05_s11_mod.OPENAI_RESPONSES_URL,
            json={"metadata": {"task_id": "nonexistent", "role_key": "single_agent"}},
        )
    assert resp.status_code == 404
