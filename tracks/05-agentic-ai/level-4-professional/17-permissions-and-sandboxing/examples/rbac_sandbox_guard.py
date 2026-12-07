#!/usr/bin/env python3
"""Station 17: RBAC Tool Permissions, Workspace Path-Traversal Guard & SSRF Sandbox."""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse


ROLE_PERMISSIONS: dict[str, set[str]] = {
    "viewer": {"read_doc", "search_kb"},
    "operator": {"read_doc", "search_kb", "fetch_partner_url", "write_report"},
    "admin": {"read_doc", "search_kb", "fetch_partner_url", "write_report", "rotate_key"},
}

ALLOWED_OUTBOUND_HOSTS = {"api.sdc.sa", "status.github.com"}


@dataclass(frozen=True)
class SandboxDecision:
    allowed: bool
    reason: str
    resolved_target: str = ""


class ToolSandbox:
    """Enforces RBAC, canonical workspace confinement, and SSRF-safe URL allowlisting."""

    def __init__(self, workspace_dir: Path) -> None:
        self.workspace_dir = workspace_dir.resolve()

    def check_rbac(self, role: str, tool_name: str) -> SandboxDecision:
        allowed_tools = ROLE_PERMISSIONS.get(role, set())
        if tool_name not in allowed_tools:
            return SandboxDecision(False, f"RBAC denied: role '{role}' cannot invoke '{tool_name}'")
        return SandboxDecision(True, "RBAC authorized")

    def check_workspace_path(self, rel_path: str) -> SandboxDecision:
        if "\x00" in rel_path or rel_path.startswith("/"):
            return SandboxDecision(False, f"Unsafe path rejected: '{rel_path}'")
        # Normalize purely lexically without touching disk for sandbox simulation, then verify prefix.
        norm = PurePosixPath(rel_path)
        if ".." in norm.parts:
            return SandboxDecision(False, f"Path traversal blocked: '{rel_path}'")
        resolved = (self.workspace_dir / rel_path).resolve()
        try:
            resolved.relative_to(self.workspace_dir)
        except ValueError:
            return SandboxDecision(False, f"Path escapes workspace sandbox: '{rel_path}'")
        return SandboxDecision(True, "Path confined to workspace", str(resolved))

    def check_url_ssrf(self, raw_url: str) -> SandboxDecision:
        parsed = urlparse(raw_url)
        if parsed.scheme != "https":
            return SandboxDecision(False, f"Only HTTPS scheme allowed, got '{parsed.scheme}'")
        host = (parsed.hostname or "").lower()
        if not host or host in {"localhost", "127.0.0.1", "0.0.0.0"}:
            return SandboxDecision(False, f"SSRF blocked loopback/empty host: '{host}'")
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return SandboxDecision(False, f"SSRF blocked private/link-local IP: '{host}'")
        except ValueError:
            pass  # Hostname rather than literal IP
        if host not in ALLOWED_OUTBOUND_HOSTS:
            return SandboxDecision(False, f"Host '{host}' not in outbound allowlist")
        return SandboxDecision(True, "URL passed SSRF allowlist", raw_url)

    def authorize(self, role: str, tool_name: str, target: str | None = None) -> SandboxDecision:
        rbac = self.check_rbac(role, tool_name)
        if not rbac.allowed:
            return rbac
        if tool_name in {"read_doc", "write_report"} and target is not None:
            return self.check_workspace_path(target)
        if tool_name == "fetch_partner_url" and target is not None:
            return self.check_url_ssrf(target)
        return SandboxDecision(True, "Authorized")


def main() -> int:
    sb = ToolSandbox(Path("/tmp/sdc_agent_workspace"))

    d1 = sb.authorize("viewer", "write_report", "reports/daily.md")
    d2 = sb.authorize("operator", "write_report", "../../etc/passwd")
    d3 = sb.authorize("operator", "fetch_partner_url", "http://169.254.169.254/latest/meta-data/")
    d4 = sb.authorize("operator", "fetch_partner_url", "https://127.0.0.1/admin")
    d5 = sb.authorize("operator", "fetch_partner_url", "https://api.sdc.sa/v1/health")
    d6 = sb.authorize("operator", "read_doc", "notes/incident_01.md")

    for name, dec in [("RBAC viewer write", d1), ("Path traversal", d2), ("Metadata SSRF", d3), ("Loopback SSRF", d4), ("Allowed HTTPS", d5), ("Allowed Path", d6)]:
        print(f"{name:<18} -> allowed={dec.allowed} | {dec.reason}")

    assert not d1.allowed and not d2.allowed and not d3.allowed and not d4.allowed
    assert d5.allowed and d6.allowed
    print("\nStation 17 checks passed: RBAC, path-traversal & SSRF sandbox verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
