"""Proof-of-Build checkpoint tests for Station 17 (Permissions and Sandboxing)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from pydantic import ValidationError


def test_rbac_least_privilege_matrix(sdc_t05_s17_mod: Any, tmp_path: Path) -> None:
    guard = sdc_t05_s17_mod.ToolSandbox(tmp_path)

    assert guard.check_rbac("viewer", "read_doc").allowed is True
    assert guard.check_rbac("viewer", "write_report").allowed is False
    assert guard.check_rbac("viewer", "run_python_snippet").allowed is False
    assert guard.check_rbac("operator", "write_report").allowed is True
    assert guard.check_rbac("operator", "rotate_key").allowed is False
    assert guard.check_rbac("admin", "rotate_key").allowed is True
    assert guard.check_rbac("unknown_role", "read_doc").allowed is False


def test_workspace_blocks_traversal_nul_absolute_and_disallowed_write_ext(
    sdc_t05_s17_mod: Any,
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    guard = sdc_t05_s17_mod.ToolSandbox(ws)

    assert guard.authorize("operator", "read_doc", "../../etc/passwd").allowed is False
    assert guard.authorize("operator", "read_doc", "/etc/hosts").allowed is False
    assert guard.authorize("operator", "read_doc", "notes/a\x00.md").allowed is False
    assert guard.authorize("operator", "write_report", "reports/exploit.py").allowed is False
    assert guard.authorize("operator", "write_report", "reports/summary.md").allowed is True


def test_workspace_blocks_real_on_disk_symlink_escape(
    sdc_t05_s17_mod: Any,
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("do-not-read", encoding="utf-8")

    escape_link = ws / "harmless.md"
    escape_link.symlink_to(secret)

    safe_file = ws / "allowed.md"
    safe_file.write_text("safe", encoding="utf-8")

    guard = sdc_t05_s17_mod.ToolSandbox(ws)
    blocked = guard.authorize("operator", "read_doc", "harmless.md")
    allowed = guard.authorize("operator", "read_doc", "allowed.md")

    assert blocked.allowed is False and blocked.layer == "WORKSPACE_FS"
    assert "symlink" in blocked.reason.lower() or "escape" in blocked.reason.lower()
    assert allowed.allowed is True


@pytest.mark.parametrize(
    "blocked_ip",
    [
        "10.0.0.1",
        "172.16.0.10",
        "192.168.1.5",
        "127.0.0.1",
        "169.254.169.254",
        "0.0.0.0",
        "::1",
        "fc00::1",
        "fd12:3456:789a::1",
        "fe80::1",
        "::ffff:169.254.169.254",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
    ],
)
def test_ssrf_blocks_private_loopback_imds_ula_and_ipv4_mapped_ipv6(
    sdc_t05_s17_mod: Any,
    blocked_ip: str,
) -> None:
    is_blocked, _category = sdc_t05_s17_mod.is_blocked_ip(blocked_ip)
    assert is_blocked is True

    decision = sdc_t05_s17_mod.validate_and_pin_url(
        "https://api.sdc.sa/v1/data",
        dns_resolver=lambda _h, _p: [blocked_ip],
    )
    assert decision.allowed is False and decision.layer == "SSRF_DNS"


def test_ssrf_blocks_mixed_dns_records_and_stateful_toctou_rebinding(
    sdc_t05_s17_mod: Any,
) -> None:
    # Case 1: Mixed DNS response containing one public IP and one private IMDS IP
    mixed = sdc_t05_s17_mod.validate_and_pin_url(
        "https://api.sdc.sa/v1/info",
        dns_resolver=lambda _h, _p: ["93.184.216.34", "169.254.169.254"],
    )
    assert mixed.allowed is False and mixed.layer == "SSRF_DNS"

    # Case 2: Stateful TOCTOU DNS rebinding switching from public IP to loopback on 2nd lookup
    lookups = 0

    def _rebinding_dns(_h: str, _p: int) -> list[str]:
        nonlocal lookups
        lookups += 1
        return ["93.184.216.34"] if lookups == 1 else ["127.0.0.1"]

    client = sdc_t05_s17_mod.SSRFSafeHttpClient(dns_resolver=_rebinding_dns)
    dec, body = client.fetch_get("https://api.sdc.sa/v1/rebind")
    assert dec.allowed is False and dec.layer == "SSRF_DNS" and body is None


@pytest.mark.parametrize("redirect_code", [301, 302, 303, 307, 308])
def test_respx_blocks_http_redirects_with_follow_redirects_false(
    sdc_t05_s17_mod: Any,
    redirect_code: int,
) -> None:
    http_guard = sdc_t05_s17_mod.SSRFSafeHttpClient(
        dns_resolver=lambda _h, _p: ["93.184.216.34"]
    )
    with respx.mock(assert_all_called=True) as router:
        router.get("https://api.sdc.sa/v1/bounce").mock(
            return_value=httpx.Response(
                redirect_code,
                headers={"Location": "http://169.254.169.254/latest/meta-data/"},
            )
        )
        decision, body = http_guard.fetch_get("https://api.sdc.sa/v1/bounce")

    assert decision.allowed is False
    assert decision.layer == "HTTP_REDIRECT"
    assert decision.http_status == redirect_code
    assert body is None


def test_respx_allows_pinned_public_https_fetch(sdc_t05_s17_mod: Any) -> None:
    http_guard = sdc_t05_s17_mod.SSRFSafeHttpClient(
        dns_resolver=lambda _h, _p: ["93.184.216.34"]
    )
    with respx.mock(assert_all_called=True) as router:
        route = router.get("https://api.sdc.sa/v1/status").mock(
            return_value=httpx.Response(200, json={"service": "ok"})
        )
        decision, body = http_guard.fetch_get("https://api.sdc.sa/v1/status")

    assert decision.allowed is True
    assert decision.pinned_ip == "93.184.216.34"
    assert decision.http_status == 200
    assert body is not None and '"service"' in body
    assert route.calls.last.request.headers["X-Pinned-Resolved-IP"] == "93.184.216.34"


def test_isolated_subprocess_strips_host_secret_env_vars(
    sdc_t05_s17_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TOP_SECRET_AGENT_KEY", "sk-proj-ShouldNeverReachChild999")
    sb = sdc_t05_s17_mod.IsolatedSubprocessSandbox(timeout_s=2.0, cpu_limit_s=2)
    res = sb.run_python(
        "import os, json\n"
        "print(json.dumps({'keys': sorted(os.environ.keys()), 'has_key': 'TOP_SECRET_AGENT_KEY' in os.environ}))"
    )
    assert res.ok is True and res.timed_out is False and res.returncode == 0
    payload = json.loads(res.stdout.strip())
    assert payload["has_key"] is False
    # Python PEP 538 UTF-8 coercion may set only LC_CTYPE on Linux; zero host secrets/HOME/PATH leak.
    assert set(payload["keys"]) <= {"LC_CTYPE"}
    assert "RLIMIT_CPU" in res.applied_rlimits and "RLIMIT_FSIZE" in res.applied_rlimits


def test_isolated_subprocess_kills_infinite_cpu_loop_on_timeout(
    sdc_t05_s17_mod: Any,
) -> None:
    sb = sdc_t05_s17_mod.IsolatedSubprocessSandbox(timeout_s=0.25, cpu_limit_s=2)
    res = sb.run_python("while True:\n    pass\n")
    assert res.ok is False
    assert res.timed_out is True
    assert res.returncode is None


def test_production_isolation_specs_docker_gvisor_and_microvm(sdc_t05_s17_mod: Any) -> None:
    docker_args = sdc_t05_s17_mod.DockerSandboxSpec().to_docker_args(["python", "-I", "job.py"])
    assert "--network=none" in docker_args
    assert "--read-only" in docker_args
    assert "--cap-drop=ALL" in docker_args
    assert "--pids-limit=64" in docker_args
    assert "--security-opt=no-new-privileges:true" in docker_args

    gvisor_args = sdc_t05_s17_mod.GVisorSandboxSpec().to_docker_args(["python", "-I", "job.py"])
    assert "--runtime=runsc" in gvisor_args
    assert "--network=none" in gvisor_args

    vm = sdc_t05_s17_mod.MicroVMSandboxSpec(vcpu_count=2, mem_size_mib=512, egress_policy="deny_all")
    cfg = vm.to_machine_config()
    assert cfg["machine-config"]["vcpu_count"] == 2
    assert cfg["machine-config"]["mem_size_mib"] == 512
    assert cfg["drives"][0]["is_read_only"] is True
    assert cfg["network_policy"] == "deny_all"

    with pytest.raises(ValidationError):
        sdc_t05_s17_mod.DockerSandboxSpec(network_mode="host")


def test_hex_safe_redaction_and_strict_schema_on_sandbox_decision(
    sdc_t05_s17_mod: Any,
) -> None:
    trace_hex = "4bf92f3577b34da6a3ce929d0e0e4736"
    sha_hex = "f" * 20 + "1098765432" + "e" * 34
    raw = (
        f"trace={trace_hex} digest={sha_hex} key=sk-ant-SecretToken987654321 "
        f"gh=ghp_1234567890abcdefghij nid=1098765432 mob=0512345678 "
        f"iban=SA1234567890123456789012"
    )
    cleaned, hits = sdc_t05_s17_mod.redact_audit_text(raw)
    assert hits == 5
    assert trace_hex in cleaned and sha_hex in cleaned
    assert "sk-ant-" not in cleaned and "ghp_" not in cleaned
    assert "nid=[REDACTED_NATIONAL_ID]" in cleaned
    assert "mob=[REDACTED_PHONE]" in cleaned
    assert "iban=[REDACTED_IBAN]" in cleaned

    schema = sdc_t05_s17_mod.enforce_openai_strict_schema(
        sdc_t05_s17_mod.SandboxDecision.model_json_schema()
    )
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"].keys())


def test_main_entrypoint_passes_cleanly(sdc_t05_s17_mod: Any) -> None:
    assert sdc_t05_s17_mod.main() == 0
