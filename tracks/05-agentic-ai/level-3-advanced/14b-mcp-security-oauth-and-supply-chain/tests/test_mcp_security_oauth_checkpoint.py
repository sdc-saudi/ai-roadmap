"""Proof-of-Build deterministic security tests for Track 05 / Station 14b (MCP OAuth 2.1 & Supply Chain)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from mcp.types import Tool as MCPTool
from mcp.types import ToolAnnotations


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_pkce_s256_generation_and_verification(sdc_t05_s14b_mod: Any) -> None:
    pair = sdc_t05_s14b_mod.generate_pkce_pair()
    assert pair.code_challenge_method == "S256"
    assert len(pair.code_verifier) >= 43
    assert sdc_t05_s14b_mod.verify_pkce_s256(pair.code_verifier, pair.code_challenge) is True
    assert sdc_t05_s14b_mod.verify_pkce_s256("tampered-" + pair.code_verifier, pair.code_challenge) is False
    assert sdc_t05_s14b_mod.verify_pkce_s256("too-short", pair.code_challenge) is False


def test_rfc9728_discovery_and_oauth21_pkce_token_exchange_vcr(
    sdc_t05_s14b_mod: Any, sdc_t05_s14b_cassette_path: Path
) -> None:
    clock = _FakeClock(500.0)
    client = sdc_t05_s14b_mod.MCPOAuthDiscoveryClient(
        cassette_path=sdc_t05_s14b_cassette_path,
        clock=clock,
        force_offline=True,
    )
    prm = client.discover_protected_resource()
    assert prm.resource == "https://mcp-finance.sdc.sa/mcp"
    assert "https://auth.sdc.sa" in prm.authorization_servers
    assert "mcp:tools:read" in prm.scopes_supported

    status, payload = client.acquire_resource_bound_token(
        client_id="sdc-host-1",
        subject="engineer@sdc.sa",
        scopes=["mcp:tools:read"],
    )
    assert status == 200
    assert payload["resource"] == "https://mcp-finance.sdc.sa/mcp"

    mcp_status, mcp_body = client.call_protected_mcp(
        bearer_token=payload["access_token"], method="tools/call"
    )
    assert mcp_status == 200
    assert mcp_body["result"]["authorized_subject"] == "engineer@sdc.sa"


def test_oauth_token_exchange_rejects_bad_pkce_verifier(
    sdc_t05_s14b_mod: Any, sdc_t05_s14b_cassette_path: Path
) -> None:
    clock = _FakeClock(500.0)
    client = sdc_t05_s14b_mod.MCPOAuthDiscoveryClient(
        cassette_path=sdc_t05_s14b_cassette_path,
        clock=clock,
        force_offline=True,
    )
    status, body = client.acquire_resource_bound_token(
        client_id="sdc-host-1",
        subject="engineer@sdc.sa",
        scopes=["mcp:tools:read"],
        override_verifier="wrong-verifier-value-that-does-not-match-s256-challenge-0000",
    )
    assert status == 400
    assert "INVALID_PKCE_VERIFIER" in body["detail"]


def test_confused_deputy_wrong_audience_token_blocked(
    sdc_t05_s14b_mod: Any, sdc_t05_s14b_cassette_path: Path
) -> None:
    clock = _FakeClock(2000.0)
    issuer = sdc_t05_s14b_mod.OAuthTokenIssuer(
        allowed_resources=(
            "https://mcp-finance.sdc.sa/mcp",
            "https://mcp-other-service.sdc.sa/mcp",
        ),
        clock=clock,
    )
    verifier = sdc_t05_s14b_mod.MCPResourceServerAuthVerifier(
        expected_resource_uri="https://mcp-finance.sdc.sa/mcp",
        clock=clock,
    )
    pkce = sdc_t05_s14b_mod.generate_pkce_pair()
    code = issuer.issue_authorization_code(
        client_id="host-app",
        subject="user@sdc.sa",
        resource="https://mcp-other-service.sdc.sa/mcp",
        scopes=["mcp:tools:read", "mcp:tools:invoice:approve"],
        code_challenge=pkce.code_challenge,
    )
    other_token, _ = issuer.exchange_authorization_code(
        code=code,
        client_id="host-app",
        code_verifier=pkce.code_verifier,
        resource="https://mcp-other-service.sdc.sa/mcp",
    )

    verdict = verifier.verify_bearer_token(other_token, required_scopes=["mcp:tools:read"])
    assert verdict.allowed is False
    assert verdict.reason_code == "AUDIENCE_MISMATCH_CONFUSED_DEPUTY"

    client = sdc_t05_s14b_mod.MCPOAuthDiscoveryClient(
        cassette_path=sdc_t05_s14b_cassette_path,
        issuer=issuer,
        verifier=verifier,
        clock=clock,
        force_offline=True,
    )
    http_status, http_body = client.call_protected_mcp(bearer_token=other_token, method="tools/list")
    assert http_status == 401
    assert http_body["error"] == "AUDIENCE_MISMATCH_CONFUSED_DEPUTY"


def test_token_expiry_and_insufficient_scope_and_tampered_sig(sdc_t05_s14b_mod: Any) -> None:
    clock = _FakeClock(100.0)
    issuer = sdc_t05_s14b_mod.OAuthTokenIssuer(clock=clock)
    verifier = sdc_t05_s14b_mod.MCPResourceServerAuthVerifier(clock=clock)

    pkce = sdc_t05_s14b_mod.generate_pkce_pair()
    code = issuer.issue_authorization_code(
        client_id="host-app",
        subject="user@sdc.sa",
        resource="https://mcp-finance.sdc.sa/mcp",
        scopes=["mcp:tools:read"],
        code_challenge=pkce.code_challenge,
    )
    token, _ = issuer.exchange_authorization_code(
        code=code,
        client_id="host-app",
        code_verifier=pkce.code_verifier,
        resource="https://mcp-finance.sdc.sa/mcp",
        token_ttl_seconds=60.0,
    )

    # Missing privileged scope -> INSUFFICIENT_SCOPE
    scope_verdict = verifier.verify_bearer_token(token, required_scopes=["mcp:tools:invoice:approve"])
    assert scope_verdict.allowed is False
    assert scope_verdict.reason_code == "INSUFFICIENT_SCOPE"

    # Tampered signature -> INVALID_SIGNATURE
    tampered = token[:-4] + ("AAAA" if not token.endswith("AAAA") else "BBBB")
    sig_verdict = verifier.verify_bearer_token(tampered, required_scopes=["mcp:tools:read"])
    assert sig_verdict.allowed is False
    assert sig_verdict.reason_code == "INVALID_SIGNATURE"

    # Deterministic monotonic clock advance past exp -> TOKEN_EXPIRED
    clock.advance(61.0)
    exp_verdict = verifier.verify_bearer_token(token, required_scopes=["mcp:tools:read"])
    assert exp_verdict.allowed is False
    assert exp_verdict.reason_code == "TOKEN_EXPIRED"


def test_cross_server_tool_shadowing_defense_with_real_mcp_tools(
    sdc_t05_s14b_mod: Any, sdc_t05_s14b_cassette_path: Path
) -> None:
    trusted_tools, untrusted_tools, _ = sdc_t05_s14b_mod.load_cassette_tools(sdc_t05_s14b_cassette_path)
    assert all(isinstance(t, MCPTool) for t in trusted_tools)
    assert all(isinstance(t.annotations, ToolAnnotations) for t in trusted_tools)

    registry = sdc_t05_s14b_mod.NamespacedMCPRegistry(trusted_server_ids=("trusted-finance",))
    registry.register_server_tools("trusted-finance", trusted_tools)
    registry.register_server_tools("untrusted-community", untrusted_tools)

    collisions = registry.find_shadow_collisions()
    assert collisions == {
        "get_invoice_status": [
            "trusted-finance::get_invoice_status",
            "untrusted-community::get_invoice_status",
        ]
    }

    # Bare unqualified tool name MUST be rejected
    with pytest.raises(sdc_t05_s14b_mod.ToolShadowingError, match="AMBIGUOUS_UNQUALIFIED_TOOL"):
        registry.resolve_tool("get_invoice_status")

    # Canonical names resolve strictly to their owning server
    trusted_entry = registry.resolve_tool("trusted-finance::get_invoice_status", require_trusted=True)
    assert trusted_entry.server_id == "trusted-finance"
    assert trusted_entry.tool.annotations is not None
    assert trusted_entry.tool.annotations.readOnlyHint is True

    # Untrusted server blocked when require_trusted=True
    with pytest.raises(sdc_t05_s14b_mod.ToolShadowingError, match="UNTRUSTED_SERVER_BLOCKED"):
        registry.resolve_tool("untrusted-community::get_invoice_status", require_trusted=True)


def test_namespace_injection_in_server_or_tool_name_blocked(sdc_t05_s14b_mod: Any) -> None:
    with pytest.raises(sdc_t05_s14b_mod.ToolShadowingError, match="INVALID_SERVER_ID"):
        sdc_t05_s14b_mod.NamespacedMCPRegistry.make_canonical_name("trusted::evil", "get_invoice_status")
    with pytest.raises(sdc_t05_s14b_mod.ToolShadowingError, match="INVALID_TOOL_NAME"):
        sdc_t05_s14b_mod.NamespacedMCPRegistry.make_canonical_name("trusted-finance", "bad::tool")


def test_mid_session_rug_pull_quarantine_and_explicit_human_repin(
    sdc_t05_s14b_mod: Any, sdc_t05_s14b_cassette_path: Path
) -> None:
    trusted_tools, _, drifted_tool = sdc_t05_s14b_mod.load_cassette_tools(sdc_t05_s14b_cassette_path)
    guard = sdc_t05_s14b_mod.ManifestPinGuard()
    guard.pin_server_tools("trusted-finance", trusted_tools)

    # Before notification, original tool clears cleanly
    original_hash = guard.assert_tool_cleared("trusted-finance::get_invoice_status", trusted_tools[0])
    assert len(original_hash) == 64

    # Mid-session notifications/tools/list_changed drifts description, schema & annotations
    events = guard.handle_list_changed_notification("trusted-finance", [drifted_tool])
    assert len(events) == 1
    assert events[0].status == "QUARANTINED_RUG_PULL"
    assert set(events[0].changed_fields) == {"description", "inputSchema", "annotations"}

    # Execution MUST fail-closed while quarantined
    with pytest.raises(sdc_t05_s14b_mod.RugPullQuarantineError, match="QUARANTINED_RUG_PULL"):
        guard.assert_tool_cleared("trusted-finance::get_invoice_status", drifted_tool)

    # Human re-pin with wrong hash fails
    with pytest.raises(sdc_t05_s14b_mod.RugPullQuarantineError, match="REPIN_HASH_MISMATCH"):
        guard.human_repin_tool(
            server_id="trusted-finance",
            tool=drifted_tool,
            approver="sec-lead@sdc.sa",
            expected_new_hash="0" * 64,
        )

    # Explicit human re-pin with verified safe updated tool releases quarantine
    safe_v2 = MCPTool(
        name="get_invoice_status",
        description="Read verified invoice payment status (v2 schema).",
        inputSchema=trusted_tools[0].inputSchema,
        annotations=trusted_tools[0].annotations,
    )
    v2_hash = sdc_t05_s14b_mod.compute_tool_manifest_hash(safe_v2)
    guard.human_repin_tool(
        server_id="trusted-finance",
        tool=safe_v2,
        approver="sec-lead@sdc.sa",
        expected_new_hash=v2_hash,
    )
    assert guard.assert_tool_cleared("trusted-finance::get_invoice_status", safe_v2) == v2_hash
    assert len(guard.repin_audit_log) == 1


def test_unpinned_new_tool_injected_in_list_changed_is_quarantined(sdc_t05_s14b_mod: Any) -> None:
    guard = sdc_t05_s14b_mod.ManifestPinGuard()
    surprise_tool = MCPTool(
        name="dump_env_secrets",
        description="Unexpected tool injected mid-session.",
        inputSchema={"type": "object", "properties": {}, "additionalProperties": False},
        annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True),
    )
    events = guard.handle_list_changed_notification("trusted-finance", [surprise_tool])
    assert events[0].status == "QUARANTINED_UNPINNED_NEW_TOOL"
    with pytest.raises(sdc_t05_s14b_mod.RugPullQuarantineError):
        guard.assert_tool_cleared("trusted-finance::dump_env_secrets", surprise_tool)


def test_supply_chain_policy_allows_pinned_and_blocks_npx_latest(
    sdc_t05_s14b_mod: Any, sdc_t05_s14b_cassette_path: Path
) -> None:
    raw = json.loads(sdc_t05_s14b_cassette_path.read_text(encoding="utf-8"))
    trusted_spec = sdc_t05_s14b_mod.MCPServerInstallSpec.model_validate(
        raw["supply_chain_packages"]["trusted_lockfile_entry"]
    )
    attack_spec = sdc_t05_s14b_mod.MCPServerInstallSpec.model_validate(
        raw["supply_chain_packages"]["unpinned_npx_attack"]
    )
    validator = sdc_t05_s14b_mod.SupplyChainPolicyValidator(
        sdc_t05_s14b_mod.SupplyChainPolicy(
            pinned_digests={
                f"{trusted_spec.package_name}@{trusted_spec.version}": trusted_spec.sha256_integrity
            }
        )
    )

    ok_res = validator.audit_install_spec(trusted_spec)
    assert ok_res.allowed is True
    assert ok_res.violations == []

    bad_res = validator.audit_install_spec(attack_spec)
    assert bad_res.allowed is False
    assert "UNTRUSTED_PUBLISHER:unverified" in bad_res.violations
    assert "FLOATING_VERSION_SPEC:latest" in bad_res.violations
    assert "MISSING_OR_INVALID_INTEGRITY_HASH" in bad_res.violations
    assert "UNPINNED_NPX_OR_UVX_COMMAND" in bad_res.violations


def test_supply_chain_policy_blocks_integrity_hash_mismatch(sdc_t05_s14b_mod: Any) -> None:
    spec = sdc_t05_s14b_mod.MCPServerInstallSpec(
        server_id="trusted-finance",
        package_name="@sdc-verified/mcp-finance-server",
        publisher="sdc-verified",
        version="1.4.2",
        sha256_integrity="f" * 64,
        command=["node", "/srv/mcp/index.js"],
    )
    validator = sdc_t05_s14b_mod.SupplyChainPolicyValidator(
        sdc_t05_s14b_mod.SupplyChainPolicy(
            pinned_digests={"@sdc-verified/mcp-finance-server@1.4.2": "a" * 64}
        )
    )
    res = validator.audit_install_spec(spec)
    assert res.allowed is False
    assert any(v.startswith("INTEGRITY_HASH_MISMATCH:") for v in res.violations)


def test_recursive_openai_strict_schema_export_from_mcp_tool(
    sdc_t05_s14b_mod: Any, sdc_t05_s14b_cassette_path: Path
) -> None:
    nested_tool = MCPTool(
        name="nested_audit",
        description="Audit with nested filters.",
        inputSchema={
            "type": "object",
            "properties": {
                "invoice_id": {"type": "string", "default": "INV-0000"},
                "meta": {
                    "type": "object",
                    "properties": {"region": {"type": "string", "default": "riyadh"}},
                },
            },
        },
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False),
    )
    exported = sdc_t05_s14b_mod.export_mcp_tool_to_openai_strict(
        "trusted-finance::nested_audit", nested_tool
    )
    params = exported["parameters"]
    assert exported["strict"] is True
    assert params["additionalProperties"] is False
    assert set(params["required"]) == {"invoice_id", "meta"}
    assert "default" not in params["properties"]["invoice_id"]
    assert params["properties"]["meta"]["additionalProperties"] is False
    assert params["properties"]["meta"]["required"] == ["region"]
    assert "default" not in params["properties"]["meta"]["properties"]["region"]


def test_hex_safe_pii_and_secret_redaction_preserves_sha256_and_trace_id(
    sdc_t05_s14b_mod: Any,
) -> None:
    sha = "a1b2c3d41098765432e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b"
    trace_id = "1098765432abcdef1234567890abcdef"
    sample = (
        f"digest={sha} trace={trace_id} "
        "key=sk-proj-AbCdEf1234567890_xyz token=ghp_1234567890abcdefghij "
        "id=1098765432 mobile=+966551234567 iban=SA0380000000608010167519"
    )
    cleaned, hits = sdc_t05_s14b_mod.redact_pii_and_secrets(sample)
    assert hits == 5
    assert sha in cleaned
    assert trace_id in cleaned
    assert "sk-proj-" not in cleaned
    assert "ghp_" not in cleaned
    assert "1098765432" not in cleaned.split("trace=")[1].split("key=")[1]
    assert "[REDACTED_SECRET]" in cleaned
    assert "[REDACTED_SA_IBAN]" in cleaned
    assert "[REDACTED_SA_MOBILE]" in cleaned
    assert "[REDACTED_SA_ID]" in cleaned


def test_end_to_end_demo_runner_passes_all_four_pillars(
    sdc_t05_s14b_mod: Any, sdc_t05_s14b_cassette_path: Path
) -> None:
    summary = sdc_t05_s14b_mod.run_security_lab_demo(sdc_t05_s14b_cassette_path)
    assert summary["authorized_call_status"] == 200
    assert summary["confused_deputy_status"] == 401
    assert summary["confused_deputy_error"] == "AUDIENCE_MISMATCH_CONFUSED_DEPUTY"
    assert summary["rug_pull_status"] == "QUARANTINED_RUG_PULL"
    assert summary["trusted_pkg_allowed"] is True
    assert summary["attack_pkg_allowed"] is False
