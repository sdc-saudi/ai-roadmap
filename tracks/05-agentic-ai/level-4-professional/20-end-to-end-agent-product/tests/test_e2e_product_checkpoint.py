"""Proof-of-Build Checkpoint for Track 05 / Station 20 (End-to-End Agent Product).

Verifies:
- Real `FastMCP` `stdio` subprocess discovery, flat schemas, `ToolAnnotations`, and `ops://policies/refunds`
- Dual-Mode `httpx` + `respx` VCR planning with recursive OpenAI `strict: true` JSON Schema
- FastAPI ASGI endpoints (`/health`, `/v1/agent/run`, `/v1/approvals/{approval_id}/decision`)
- Durable `SQLite WAL` HITL approval gate with SHA-256 TOCTOU binding & monotonic clock TTL
- `tiktoken` (`o200k_base`) cached + reasoning token cost & latency circuit-breaking
- Real `opentelemetry-sdk` GenAI parent-child tracing with hex-safe Saudi PDPL PII & secret redaction
- Persisted `HMAC-SHA256` signed JSONL audit ledger with attribution chain & tamper detection
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest


def _assert_recursive_strict_schema(node: Any) -> None:
    if isinstance(node, list):
        for item in node:
            _assert_recursive_strict_schema(item)
        return
    if not isinstance(node, dict):
        return
    assert "default" not in node
    if node.get("type") == "object" or "properties" in node:
        assert node.get("additionalProperties") is False
        assert set(node.get("required", [])) == set(node.get("properties", {}).keys())
    for val in node.values():
        _assert_recursive_strict_schema(val)


def test_recursive_openai_strict_schema_for_agent_plan(sdc_t05_s20_mod: Any) -> None:
    fmt = sdc_t05_s20_mod.build_openai_strict_schema(sdc_t05_s20_mod.AgentPlan, "e2e_agent_plan")
    assert fmt["strict"] is True
    _assert_recursive_strict_schema(fmt["schema"])


async def test_real_fastmcp_stdio_discovery_annotations_and_resource(sdc_t05_s20_mod: Any) -> None:
    bridge = sdc_t05_s20_mod.FastMCPStdioBridge()
    caps = await bridge.discover_capabilities()
    tools = caps["tools"]
    assert "get_order_status" in tools
    assert "issue_customer_refund" in tools
    assert tools["get_order_status"]["read_only"] is True
    assert tools["get_order_status"]["destructive"] is False
    assert tools["issue_customer_refund"]["destructive"] is True
    # Flat top-level schema (no nested `params` wrapper)
    assert "order_id" in tools["get_order_status"]["input_schema"]["properties"]
    assert "params" not in tools["get_order_status"]["input_schema"]["properties"]
    assert "14 days" in caps["refund_policy"]


async def test_fastapi_read_only_bilingual_flow_and_otel_pii_redaction(
    sdc_t05_s20_mod: Any, tmp_path: Path
) -> None:
    clock = sdc_t05_s20_mod.DeterministicClock(1_000.0)
    app = sdc_t05_s20_mod.create_app(state_dir=tmp_path, mode="VCR", clock=clock)
    await app.state.service.startup()
    transport = httpx.ASGITransport(app=app)

    raw_pii_msg = (
        "استعلم عن ORD-9001 للهوية 1098765432 والجوال +966551234567 "
        "والآيبان SA4420000001234567891234 والمفتاح sk-proj-AbCdEf1234567890"
    )
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        h = await client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        resp = await client.post(
            "/v1/agent/run",
            json={
                "acting_human_id": "ops-analyst-01",
                "user_message": raw_pii_msg,
                "vcr_turn_key": "read_order_ar",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "COMPLETED"
        assert body["tool_name"] == "get_order_status"
        assert body["tool_result"]["found"] is True
        assert body["tool_result"]["amount_sar"] == 450.0
        assert len(body["trace_id"]) == 32

    # Verify OTel parent-child spans & zero raw PII/secrets
    spans = app.state.service.telemetry.finished_spans()
    assert len(spans) >= 3
    names = {s.name for s in spans}
    assert {"agent.run", "gen_ai.plan", "mcp.tool_call"}.issubset(names)
    root = next(s for s in spans if s.name == "agent.run")
    children = [s for s in spans if s.name in {"gen_ai.plan", "mcp.tool_call"}]
    for child in children:
        assert child.parent is not None
        assert child.parent.span_id == root.context.span_id

    all_attr_text = json.dumps({s.name: dict(s.attributes or {}) for s in spans}, ensure_ascii=False)
    for forbidden in ("1098765432", "+966551234567", "SA4420000001234567891234", "sk-proj-AbCdEf1234567890"):
        assert forbidden not in all_attr_text
    assert "[REDACTED_SECRET]" in all_attr_text
    assert "[REDACTED_NATIONAL_ID]" in all_attr_text


async def test_destructive_mcp_tool_pauses_at_sqlite_hitl_and_executes_after_approval(
    sdc_t05_s20_mod: Any, tmp_path: Path
) -> None:
    clock = sdc_t05_s20_mod.DeterministicClock(2_000.0)
    app = sdc_t05_s20_mod.create_app(state_dir=tmp_path, mode="VCR", clock=clock)
    await app.state.service.startup()
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        r1 = await client.post(
            "/v1/agent/run",
            json={
                "acting_human_id": "ops-analyst-01",
                "user_message": "Issue refund for ORD-9001",
                "vcr_turn_key": "refund_order_en",
            },
        )
        assert r1.status_code == 200
        pending = r1.json()
        assert pending["status"] == "PENDING_APPROVAL"
        approval_id = pending["approval_id"]

        # Verify persistence across a fresh SQLiteHITLApprovalStore instance
        reopened = sdc_t05_s20_mod.SQLiteHITLApprovalStore(
            tmp_path / "hitl_approvals.sqlite3", clock=clock
        )
        assert reopened.get(approval_id)["status"] == "PENDING"

        r2 = await client.post(
            f"/v1/approvals/{approval_id}/decision",
            json={"approver_id": "finance-lead-07", "decision": "APPROVE", "note": "Approved"},
        )
        assert r2.status_code == 200
        exec_body = r2.json()
        assert exec_body["status"] == "EXECUTED"
        assert exec_body["tool_result"]["refunded"] is True
        assert exec_body["tool_result"]["approval_id"] == approval_id


async def test_hitl_blocks_toctou_tampering_and_monotonic_ttl_expiry(
    sdc_t05_s20_mod: Any, tmp_path: Path
) -> None:
    clock = sdc_t05_s20_mod.DeterministicClock(3_000.0)
    app = sdc_t05_s20_mod.create_app(
        state_dir=tmp_path, mode="VCR", clock=clock, hitl_ttl_seconds=60.0
    )
    await app.state.service.startup()
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        p1 = (
            await client.post(
                "/v1/agent/run",
                json={
                    "acting_human_id": "ops-01",
                    "user_message": "Refund ORD-9001",
                    "vcr_turn_key": "refund_order_en",
                },
            )
        ).json()
        # Attempt TOCTOU amount override -> 409 Conflict
        toctou_resp = await client.post(
            f"/v1/approvals/{p1['approval_id']}/decision",
            json={
                "approver_id": "mgr-01",
                "decision": "APPROVE",
                "override_amount_sar": 9999.0,
            },
        )
        assert toctou_resp.status_code == 409
        assert "HITL_TOCTOU_MISMATCH" in toctou_resp.text

        # Advance deterministic clock past TTL -> 410 Gone (zero wall-clock sleep)
        clock.advance(61.0)
        exp_resp = await client.post(
            f"/v1/approvals/{p1['approval_id']}/decision",
            json={"approver_id": "mgr-01", "decision": "APPROVE"},
        )
        assert exp_resp.status_code == 410


async def test_hitl_rejection_records_audited_rejection_without_executing_tool(
    sdc_t05_s20_mod: Any, tmp_path: Path
) -> None:
    clock = sdc_t05_s20_mod.DeterministicClock(4_000.0)
    app = sdc_t05_s20_mod.create_app(state_dir=tmp_path, mode="VCR", clock=clock)
    await app.state.service.startup()
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        p1 = (
            await client.post(
                "/v1/agent/run",
                json={
                    "acting_human_id": "ops-01",
                    "user_message": "Refund ORD-9001",
                    "vcr_turn_key": "refund_order_en",
                },
            )
        ).json()
        rej = await client.post(
            f"/v1/approvals/{p1['approval_id']}/decision",
            json={"approver_id": "finance-lead-07", "decision": "REJECT", "note": "Out of policy"},
        )
        assert rej.status_code == 200
        assert rej.json()["status"] == "REJECTED"

    ok, err, count = app.state.service.audit.verify()
    assert ok is True and err is None and count == 2


async def test_tiktoken_budget_governor_trips_hard_circuit_breaker(
    sdc_t05_s20_mod: Any, tmp_path: Path
) -> None:
    clock = sdc_t05_s20_mod.DeterministicClock(5_000.0)
    app = sdc_t05_s20_mod.create_app(
        state_dir=tmp_path, mode="VCR", clock=clock, max_cost_usd=0.005
    )
    await app.state.service.startup()
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.post(
            "/v1/agent/run",
            json={
                "acting_human_id": "ops-01",
                "user_message": "Heavy reasoning audit",
                "vcr_turn_key": "heavy_reasoning_budget_blowout",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "BLOCKED"
        assert body["code"] == "BUDGET_CIRCUIT_OPEN"


def test_hmac_signed_jsonl_audit_ledger_detects_tampering_and_preserves_hex_ids(
    sdc_t05_s20_mod: Any, tmp_path: Path
) -> None:
    clock = sdc_t05_s20_mod.DeterministicClock(6_000.0)
    ledger_file = tmp_path / "audit.jsonl"
    ledger = sdc_t05_s20_mod.SignedProductAuditLedger(ledger_file, clock=clock)
    trace_hex = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
    rec = ledger.append(
        acting_human_id="user-01",
        delegating_agent_id="agent-01",
        tool_name="get_order_status",
        outcome="EXECUTED",
        summary=f"trace={trace_hex} key=sk-ant-SecretToken9999 phone=0551234567",
        trace_id=trace_hex,
    )
    assert trace_hex in rec["summary"]
    assert "sk-ant-SecretToken9999" not in rec["summary"]
    assert "0551234567" not in rec["summary"]
    assert ledger.verify() == (True, None, 1)

    # Tamper with summary on disk -> HASH_MISMATCH
    raw = ledger_file.read_text(encoding="utf-8").replace("EXECUTED", "FORGED")
    ledger_file.write_text(raw, encoding="utf-8")
    ok, err, _ = ledger.verify()
    assert ok is False
    assert err == "HASH_MISMATCH"


def test_hex_safe_redaction_preserves_sha256_and_redacts_all_secret_prefixes(
    sdc_t05_s20_mod: Any,
) -> None:
    sha_val = "1055443322abcdef0123456789abcdef1055443322abcdef0123456789abcdef"
    sample = (
        f"sha={sha_val} openai=sk-proj-Test12345678 anth=sk-ant-Test12345678 "
        f"gh=ghp_Test12345678 hf=hf_Test12345678 mail=ops@sdc.sa"
    )
    out = sdc_t05_s20_mod.redact_pii_and_secrets(sample)
    assert sha_val in out
    assert "sk-proj-Test12345678" not in out
    assert "sk-ant-Test12345678" not in out
    assert "ghp_Test12345678" not in out
    assert "hf_Test12345678" not in out
    assert "ops@sdc.sa" not in out


async def test_dual_mode_live_api_fails_cleanly_without_key(
    sdc_t05_s20_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    planner = sdc_t05_s20_mod.DualModeProductPlanner(mode="LIVE_API", api_key=None)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        await planner.plan(
            user_message="Check ORD-9001",
            policy_context="",
            vcr_turn_key="read_order_ar",
        )


def test_fixtures_directory_contains_zero_markdown_files(sdc_t05_s20_fixtures_dir: Path) -> None:
    assert list(sdc_t05_s20_fixtures_dir.glob("*.md")) == []
    assert (sdc_t05_s20_fixtures_dir / "recorded_e2e_agent_cassette.json").is_file()


async def test_end_to_end_demo_runs_cleanly(sdc_t05_s20_mod: Any) -> None:
    summary = await sdc_t05_s20_mod.run_demo()
    assert summary["read_status"] == "COMPLETED"
    assert summary["refund_paused_status"] == "PENDING_APPROVAL"
    assert summary["refund_approved_status"] == "EXECUTED"
    assert summary["audit_verified"] is True
    assert summary["audit_entries"] == 3
    assert summary["otel_spans"] >= 5
