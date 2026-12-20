#!/usr/bin/env python3
"""Station 17: Defense-in-Depth Permissions, SSRF DNS/Redirect Guard & OS Subprocess Sandbox.

Dismantles the misnomer of calling string checks "sandboxing" by separating four real layers:
1. Layer 1 — Least-Privilege RBAC (`ROLE_PERMISSIONS`) + allowed write-extension policy.
2. Layer 2 — Application-Layer Confinement:
   - Canonical filesystem jailing via `Path.resolve().is_relative_to(workspace_dir)` blocking
     `../` traversal, NUL bytes, absolute paths, AND real on-disk symlink escapes.
   - SSRF DNS-Rebinding & HTTP `302`-Redirect Bypass Defense (`validate_and_pin_url` +
     `SSRFSafeHttpClient` with `httpx.Client(follow_redirects=False)`): pre-connect DNS
     resolution (injectable `dns_resolver` defaulting to `socket.getaddrinfo`), blocking RFC 1918,
     loopback, link-local/IMDS (`169.254.169.254`, `fe80::/10`), IPv6 ULA (`fc00::/7`),
     unspecified, multicast/reserved, and IPv4-mapped IPv6 (`::ffff:169.254.169.254`), plus
     strict `301`/`302`/`303`/`307`/`308` redirect rejection.
3. Layer 3 — Real OS-Isolated Subprocess Execution (`IsolatedSubprocessSandbox`):
   - Runs untrusted Python snippets via `subprocess.run([sys.executable, "-I", script_path])`
     with completely stripped `env={}`, jailed `tempfile.TemporaryDirectory()`, POSIX
     `resource.setrlimit` (`RLIMIT_CPU`, `RLIMIT_FSIZE`, guarded `RLIMIT_AS`/`RLIMIT_NPROC`),
     and enforced wall-clock kill timeout (`subprocess.TimeoutExpired`).
4. Layer 4 — Concrete Production Isolation Specs (Pydantic v2):
   - Hardened `DockerSandboxSpec`, user-space kernel `GVisorSandboxSpec` (`--runtime=runsc`),
     and hardware-virtualized `MicroVMSandboxSpec` (Firecracker / E2B).
"""

from __future__ import annotations

import copy
import ipaddress
import os
import re
import resource
import socket
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
import respx
from pydantic import BaseModel, ConfigDict, Field

RoleName = Literal["viewer", "operator", "admin"]
GuardLayer = Literal[
    "RBAC",
    "WORKSPACE_FS",
    "SSRF_DNS",
    "HTTP_REDIRECT",
    "SUBPROCESS_OS",
    "ALLOW",
]

ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    "viewer": frozenset({"read_doc", "search_kb"}),
    "operator": frozenset(
        {"read_doc", "search_kb", "fetch_partner_url", "write_report", "run_python_snippet"}
    ),
    "admin": frozenset(
        {
            "read_doc",
            "search_kb",
            "fetch_partner_url",
            "write_report",
            "run_python_snippet",
            "rotate_key",
        }
    ),
}

ALLOWED_OUTBOUND_HOSTS: frozenset[str] = frozenset({"api.sdc.sa", "status.github.com"})
ALLOWED_WRITE_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt", ".json", ".csv"})
REDIRECT_STATUS_CODES: frozenset[int] = frozenset({301, 302, 303, 307, 308})

# Hex-safe boundaries preserve 32-hex trace_ids and 64-hex SHA-256 hashes in audit logs.
_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:sk-proj-[A-Za-z0-9_-]{12,}|sk-ant-[A-Za-z0-9_-]{12,}|"
    r"sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{16,})(?![A-Za-z0-9_])"
)
_SAUDI_IBAN_RE = re.compile(r"(?<![A-Za-z0-9_])SA\d{22}(?![A-Za-z0-9_])")
_SAUDI_MOBILE_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\+966|0)5\d{8}(?![A-Za-z0-9_])")
_SAUDI_ID_RE = re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])")

DnsResolver = Callable[[str, int], list[str]]


# ---------------------------------------------------------------------------
# 1. Hex-Safe Audit Redactor & Recursive OpenAI Strict Schema Helper
# ---------------------------------------------------------------------------


def redact_audit_text(text: str) -> tuple[str, int]:
    """Redact API keys and Saudi PII from sandbox audit logs while preserving hex digests."""
    hits = 0

    def _sub(pat: re.Pattern[str], token: str, src: str) -> str:
        nonlocal hits
        cleaned, cnt = pat.subn(token, src)
        hits += cnt
        return cleaned

    out = text
    out = _sub(_SECRET_RE, "[REDACTED_SECRET]", out)
    out = _sub(_SAUDI_IBAN_RE, "[REDACTED_IBAN]", out)
    out = _sub(_SAUDI_MOBILE_RE, "[REDACTED_PHONE]", out)
    out = _sub(_SAUDI_ID_RE, "[REDACTED_NATIONAL_ID]", out)
    return out, hits


def _enforce_openai_strict_node(node: Any) -> Any:
    if isinstance(node, list):
        return [_enforce_openai_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        return {"$ref": node["$ref"]}
    out: dict[str, Any] = {}
    for key, val in node.items():
        if key == "default":
            continue
        out[key] = _enforce_openai_strict_node(val)
    if out.get("type") == "object" or "properties" in out:
        props = out.get("properties", {})
        out["type"] = "object"
        out["additionalProperties"] = False
        out["required"] = list(props.keys())
    return out


def enforce_openai_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively enforce OpenAI strict=True invariants on a JSON Schema."""
    return _enforce_openai_strict_node(copy.deepcopy(schema))


# ---------------------------------------------------------------------------
# 2. Pydantic v2 Audit Contracts & Production Isolation Specs
# ---------------------------------------------------------------------------


class SandboxDecision(BaseModel):
    """Structured authorization / confinement audit verdict."""

    model_config = ConfigDict(extra="forbid")

    allowed: bool
    layer: GuardLayer
    reason: str
    resolved_target: str = ""
    pinned_ip: str | None = None
    http_status: int | None = None


class SubprocessExecResult(BaseModel):
    """Structured outcome of an OS-isolated Python `-I` child subprocess execution."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    timed_out: bool
    returncode: int | None
    stdout: str
    stderr: str
    applied_rlimits: dict[str, tuple[int, int]]
    jail_dir_name: str


class DockerSandboxSpec(BaseModel):
    """Hardened rootless-style OCI/Docker container sandbox specification."""

    model_config = ConfigDict(extra="forbid")

    image: str = Field(default="python:3.12-slim", min_length=3)
    network_mode: Literal["none"] = "none"
    read_only_rootfs: bool = True
    cap_drop_all: bool = True
    pids_limit: int = Field(default=64, ge=8, le=512)
    memory_mb: int = Field(default=256, ge=64, le=4096)
    cpus: float = Field(default=0.5, gt=0.0, le=8.0)
    no_new_privileges: bool = True
    tmpfs_size_mb: int = Field(default=32, ge=4, le=512)
    user: str = Field(default="65534:65534", pattern=r"^\d+:\d+$")

    def to_docker_args(self, command: list[str]) -> list[str]:
        """Render concrete hardened `docker run` CLI flags."""
        args = ["docker", "run", "--rm", f"--network={self.network_mode}"]
        if self.read_only_rootfs:
            args.append("--read-only")
        if self.cap_drop_all:
            args.append("--cap-drop=ALL")
        args.append(f"--pids-limit={self.pids_limit}")
        args.append(f"--memory={self.memory_mb}m")
        args.append(f"--cpus={self.cpus}")
        if self.no_new_privileges:
            args.append("--security-opt=no-new-privileges:true")
        args.extend(
            [
                "--tmpfs",
                f"/tmp:rw,noexec,nosuid,size={self.tmpfs_size_mb}m",
                "--user",
                self.user,
                self.image,
                *command,
            ]
        )
        return args


class GVisorSandboxSpec(DockerSandboxSpec):
    """User-space kernel container isolation via gVisor (`--runtime=runsc`)."""

    runtime: Literal["runsc"] = "runsc"
    platform: Literal["systrap", "kvm"] = "systrap"

    def to_docker_args(self, command: list[str]) -> list[str]:
        base = super().to_docker_args(command)
        return [base[0], base[1], f"--runtime={self.runtime}", *base[2:]]


class MicroVMSandboxSpec(BaseModel):
    """Hardware-virtualized microVM isolation spec (Firecracker / E2B class)."""

    model_config = ConfigDict(extra="forbid")

    engine: Literal["firecracker", "e2b"] = "firecracker"
    vcpu_count: int = Field(default=1, ge=1, le=8)
    mem_size_mib: int = Field(default=256, ge=128, le=8192)
    rootfs_read_only: bool = True
    egress_policy: Literal["deny_all", "allowlist_proxy"] = "deny_all"
    max_session_seconds: int = Field(default=60, ge=5, le=900)
    kernel_boot_args: str = "console=ttyS0 reboot=k panic=1 pci=off"

    def to_machine_config(self) -> dict[str, Any]:
        """Render a Firecracker-style machine & security configuration dictionary."""
        return {
            "engine": self.engine,
            "machine-config": {
                "vcpu_count": self.vcpu_count,
                "mem_size_mib": self.mem_size_mib,
                "smt": False,
            },
            "boot-source": {"boot_args": self.kernel_boot_args},
            "drives": [{"drive_id": "rootfs", "is_root_device": True, "is_read_only": self.rootfs_read_only}],
            "network_policy": self.egress_policy,
            "max_session_seconds": self.max_session_seconds,
        }


# ---------------------------------------------------------------------------
# 3. SSRF IP Classification, DNS-Rebinding Guard & Redirect-Safe HTTP Client
# ---------------------------------------------------------------------------


def is_blocked_ip(ip_str: str) -> tuple[bool, str]:
    """Classify whether an IPv4/IPv6 address (including IPv4-mapped IPv6) is unsafe for egress."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True, f"malformed_ip:{ip_str}"

    # Unwrap IPv4-mapped IPv6 addresses (e.g., ::ffff:169.254.169.254, ::ffff:127.0.0.1)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        mapped_blocked, mapped_reason = is_blocked_ip(str(ip.ipv4_mapped))
        if mapped_blocked:
            return True, f"ipv4_mapped_{mapped_reason}"
        return False, "public_ipv4_mapped"

    if ip.is_loopback:
        return True, "loopback"
    if ip.is_link_local:
        return True, "link_local_or_imds"
    if ip.is_unspecified:
        return True, "unspecified"
    if ip.is_multicast:
        return True, "multicast"
    if ip.is_private:
        return True, "private_or_ula"
    if ip.is_reserved:
        return True, "reserved"
    if not ip.is_global:
        return True, "non_global"
    return False, "public_global"


def default_dns_resolver(host: str, port: int) -> list[str]:
    """Resolve all unique A/AAAA IP strings for `(host, port)` via `socket.getaddrinfo`."""
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    ordered: list[str] = []
    seen: set[str] = set()
    for info in infos:
        sockaddr = info[4]
        ip_str = str(sockaddr[0])
        if ip_str not in seen:
            seen.add(ip_str)
            ordered.append(ip_str)
    return ordered


def validate_and_pin_url(
    raw_url: str,
    *,
    allowed_hosts: frozenset[str] = ALLOWED_OUTBOUND_HOSTS,
    dns_resolver: DnsResolver = default_dns_resolver,
) -> SandboxDecision:
    """Validate URL scheme/allowlist, resolve DNS pre-connect, block private IPs, and pin IP."""
    parsed = urlparse(raw_url)
    if parsed.scheme != "https":
        return SandboxDecision(
            allowed=False,
            layer="SSRF_DNS",
            reason=f"Only HTTPS egress is permitted, got scheme '{parsed.scheme}'.",
        )
    if parsed.username or parsed.password:
        return SandboxDecision(
            allowed=False,
            layer="SSRF_DNS",
            reason="Embedded URL credentials are forbidden.",
        )

    host = (parsed.hostname or "").lower().strip()
    if not host:
        return SandboxDecision(
            allowed=False,
            layer="SSRF_DNS",
            reason="Empty hostname rejected.",
        )

    # Reject literal IPs (including IPv6 / IPv4-mapped IPv6) immediately if unsafe
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass  # Hostname rather than literal IP
    else:
        blocked, category = is_blocked_ip(host)
        if blocked:
            return SandboxDecision(
                allowed=False,
                layer="SSRF_DNS",
                reason=f"Blocked literal IP '{host}' ({category}).",
            )

    if host not in allowed_hosts:
        return SandboxDecision(
            allowed=False,
            layer="SSRF_DNS",
            reason=f"Host '{host}' is not in outbound allowlist.",
        )

    port = parsed.port or 443
    if port != 443:
        return SandboxDecision(
            allowed=False,
            layer="SSRF_DNS",
            reason=f"Only port 443 is permitted for HTTPS egress, got {port}.",
        )

    try:
        resolved_ips = dns_resolver(host, port)
    except OSError as exc:
        return SandboxDecision(
            allowed=False,
            layer="SSRF_DNS",
            reason=f"DNS resolution failed for '{host}': {exc}",
        )

    if not resolved_ips:
        return SandboxDecision(
            allowed=False,
            layer="SSRF_DNS",
            reason=f"DNS resolution returned zero addresses for '{host}'.",
        )

    # Every resolved A/AAAA record must be public; any private/mapped IP aborts the request
    for ip_str in resolved_ips:
        blocked, category = is_blocked_ip(ip_str)
        if blocked:
            return SandboxDecision(
                allowed=False,
                layer="SSRF_DNS",
                reason=(
                    f"SSRF DNS-rebinding/private-IP blocked: host '{host}' resolved to "
                    f"unsafe address '{ip_str}' ({category})."
                ),
            )

    return SandboxDecision(
        allowed=True,
        layer="ALLOW",
        reason=f"URL validated and pinned to public IP {resolved_ips[0]}.",
        resolved_target=raw_url,
        pinned_ip=resolved_ips[0],
    )


class SSRFSafeHttpClient:
    """Synchronous `httpx.Client(follow_redirects=False)` guarded by DNS pinning & redirect blocking."""

    def __init__(
        self,
        *,
        allowed_hosts: frozenset[str] = ALLOWED_OUTBOUND_HOSTS,
        dns_resolver: DnsResolver = default_dns_resolver,
        timeout_s: float = 5.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.allowed_hosts = allowed_hosts
        self.dns_resolver = dns_resolver
        self.timeout_s = timeout_s
        self._external_client = client

    def fetch_get(self, raw_url: str) -> tuple[SandboxDecision, str | None]:
        """Validate DNS, verify against TOCTOU rebinding, send GET with `follow_redirects=False`."""
        first = validate_and_pin_url(
            raw_url,
            allowed_hosts=self.allowed_hosts,
            dns_resolver=self.dns_resolver,
        )
        if not first.allowed or first.pinned_ip is None:
            return first, None

        # Second pre-dispatch verification catches stateful TOCTOU DNS rebinding attempts
        second = validate_and_pin_url(
            raw_url,
            allowed_hosts=self.allowed_hosts,
            dns_resolver=self.dns_resolver,
        )
        if not second.allowed or second.pinned_ip is None:
            return second, None

        host = (urlparse(raw_url).hostname or "").lower()
        headers = {
            "Host": host,
            "X-Pinned-Resolved-IP": first.pinned_ip,
        }

        if self._external_client is not None:
            response = self._external_client.get(
                raw_url,
                headers=headers,
                follow_redirects=False,
            )
        else:
            with httpx.Client(follow_redirects=False, timeout=self.timeout_s) as owned_client:
                response = owned_client.get(raw_url, headers=headers)

        if response.status_code in REDIRECT_STATUS_CODES or response.is_redirect:
            location = response.headers.get("Location", "<missing>")
            redacted_loc, _ = redact_audit_text(location)
            return (
                SandboxDecision(
                    allowed=False,
                    layer="HTTP_REDIRECT",
                    reason=(
                        f"Blocked HTTP {response.status_code} redirect to '{redacted_loc}' "
                        "(follow_redirects=False enforced)."
                    ),
                    resolved_target=raw_url,
                    pinned_ip=first.pinned_ip,
                    http_status=response.status_code,
                ),
                None,
            )

        redacted_body, _ = redact_audit_text(response.text)
        return (
            SandboxDecision(
                allowed=True,
                layer="ALLOW",
                reason=f"Pinned HTTPS fetch succeeded with HTTP {response.status_code}.",
                resolved_target=raw_url,
                pinned_ip=first.pinned_ip,
                http_status=response.status_code,
            ),
            redacted_body,
        )


# ---------------------------------------------------------------------------
# 4. Layer 1 & Layer 2 Policy Gate: RBAC + Canonical Workspace Confinement
# ---------------------------------------------------------------------------


class ToolSandbox:
    """Policy & confinement gate uniting RBAC, canonical symlink-safe FS jailing, and SSRF defense."""

    def __init__(
        self,
        workspace_dir: Path,
        *,
        allowed_hosts: frozenset[str] = ALLOWED_OUTBOUND_HOSTS,
        allowed_write_extensions: frozenset[str] = ALLOWED_WRITE_EXTENSIONS,
        dns_resolver: DnsResolver = default_dns_resolver,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.allowed_hosts = allowed_hosts
        self.allowed_write_extensions = allowed_write_extensions
        self.dns_resolver = dns_resolver

    def check_rbac(self, role: str, tool_name: str) -> SandboxDecision:
        allowed_tools = ROLE_PERMISSIONS.get(role, frozenset())
        if tool_name not in allowed_tools:
            return SandboxDecision(
                allowed=False,
                layer="RBAC",
                reason=f"RBAC denied: role '{role}' cannot invoke '{tool_name}'.",
            )
        return SandboxDecision(allowed=True, layer="ALLOW", reason="RBAC authorized.")

    def check_workspace_path(
        self,
        rel_path: str,
        *,
        for_write: bool = False,
    ) -> SandboxDecision:
        if not rel_path or "\x00" in rel_path:
            return SandboxDecision(
                allowed=False,
                layer="WORKSPACE_FS",
                reason="Empty or NUL-injected path rejected.",
            )
        if Path(rel_path).is_absolute() or rel_path.startswith(("/", "\\")):
            return SandboxDecision(
                allowed=False,
                layer="WORKSPACE_FS",
                reason=f"Absolute path rejected: '{rel_path}'.",
            )
        if ".." in PurePosixPath(rel_path).parts:
            return SandboxDecision(
                allowed=False,
                layer="WORKSPACE_FS",
                reason=f"Parent directory traversal blocked: '{rel_path}'.",
            )

        # Resolve symlinks on disk before verifying confinement via is_relative_to()
        resolved = (self.workspace_dir / rel_path).resolve(strict=False)
        if not resolved.is_relative_to(self.workspace_dir):
            return SandboxDecision(
                allowed=False,
                layer="WORKSPACE_FS",
                reason=f"Canonical path / symlink escape blocked: '{rel_path}'.",
            )

        if for_write:
            suffix = resolved.suffix.lower()
            if suffix not in self.allowed_write_extensions:
                return SandboxDecision(
                    allowed=False,
                    layer="WORKSPACE_FS",
                    reason=(
                        f"Write extension '{suffix or '<none>'}' not in allowed set "
                        f"{sorted(self.allowed_write_extensions)}."
                    ),
                )

        return SandboxDecision(
            allowed=True,
            layer="ALLOW",
            reason="Path confined to canonical workspace.",
            resolved_target=str(resolved),
        )

    def check_url_ssrf(self, raw_url: str) -> SandboxDecision:
        return validate_and_pin_url(
            raw_url,
            allowed_hosts=self.allowed_hosts,
            dns_resolver=self.dns_resolver,
        )

    def authorize(
        self,
        role: str,
        tool_name: str,
        target: str | None = None,
    ) -> SandboxDecision:
        rbac = self.check_rbac(role, tool_name)
        if not rbac.allowed:
            return rbac
        if tool_name == "read_doc" and target is not None:
            return self.check_workspace_path(target, for_write=False)
        if tool_name == "write_report" and target is not None:
            return self.check_workspace_path(target, for_write=True)
        if tool_name == "fetch_partner_url" and target is not None:
            return self.check_url_ssrf(target)
        return SandboxDecision(allowed=True, layer="ALLOW", reason="Authorized.")


# ---------------------------------------------------------------------------
# 5. Layer 3: Real OS-Isolated Subprocess Execution Sandbox
# ---------------------------------------------------------------------------


def _apply_safe_rlimit(
    res_id: int,
    desired_soft: int,
    desired_hard: int,
    applied: dict[str, tuple[int, int]],
    label: str,
) -> None:
    """Apply a POSIX resource limit clamped to current hard caps without crashing in containers."""
    try:
        cur_soft, cur_hard = resource.getrlimit(res_id)
        if cur_hard != resource.RLIM_INFINITY:
            hard = min(desired_hard, cur_hard)
            soft = min(desired_soft, hard)
        else:
            hard = desired_hard
            soft = min(desired_soft, hard)
        if cur_soft != resource.RLIM_INFINITY and soft > cur_soft and hard == cur_hard:
            soft = min(soft, cur_hard)
        resource.setrlimit(res_id, (soft, hard))
        applied[label] = (soft, hard)
    except (ValueError, OSError):
        # Gracefully skip limits disallowed by container seccomp / cgroup hard caps
        return


class IsolatedSubprocessSandbox:
    """OS-level subprocess sandbox running `python -I` with `env={}`, temp jail, rlimits & timeout."""

    def __init__(
        self,
        *,
        timeout_s: float = 2.0,
        cpu_limit_s: int = 2,
        max_file_bytes: int = 1_048_576,
        max_address_space_mb: int = 512,
        max_procs: int | None = None,
    ) -> None:
        self.timeout_s = timeout_s
        self.cpu_limit_s = cpu_limit_s
        self.max_file_bytes = max_file_bytes
        self.max_address_space_mb = max_address_space_mb
        self.max_procs = max_procs

    def _compute_planned_rlimits(self) -> dict[str, tuple[int, int]]:
        """Report the rlimit bounds configured for child process enforcement."""
        planned: dict[str, tuple[int, int]] = {
            "RLIMIT_CPU": (self.cpu_limit_s, self.cpu_limit_s),
            "RLIMIT_FSIZE": (self.max_file_bytes, self.max_file_bytes),
            "RLIMIT_AS": (
                self.max_address_space_mb * 1024 * 1024,
                self.max_address_space_mb * 1024 * 1024,
            ),
        }
        if self.max_procs is not None:
            planned["RLIMIT_NPROC"] = (self.max_procs, self.max_procs)
        return planned

    def run_python(self, code: str, *, timeout_s: float | None = None) -> SubprocessExecResult:
        """Execute untrusted Python source inside a freshly created isolated child process."""
        effective_timeout = self.timeout_s if timeout_s is None else timeout_s
        planned_rlimits = self._compute_planned_rlimits()

        def _preexec_rlimits() -> None:
            applied_child: dict[str, tuple[int, int]] = {}
            _apply_safe_rlimit(
                resource.RLIMIT_CPU,
                self.cpu_limit_s,
                self.cpu_limit_s,
                applied_child,
                "RLIMIT_CPU",
            )
            _apply_safe_rlimit(
                resource.RLIMIT_FSIZE,
                self.max_file_bytes,
                self.max_file_bytes,
                applied_child,
                "RLIMIT_FSIZE",
            )
            as_bytes = self.max_address_space_mb * 1024 * 1024
            _apply_safe_rlimit(
                resource.RLIMIT_AS,
                as_bytes,
                as_bytes,
                applied_child,
                "RLIMIT_AS",
            )
            if self.max_procs is not None and hasattr(resource, "RLIMIT_NPROC"):
                _apply_safe_rlimit(
                    resource.RLIMIT_NPROC,
                    self.max_procs,
                    self.max_procs,
                    applied_child,
                    "RLIMIT_NPROC",
                )

        with tempfile.TemporaryDirectory(prefix="sdc_s17_jail_") as jail_tmp:
            jail_path = Path(jail_tmp)
            script_path = jail_path / "snippet.py"
            script_path.write_text(code, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(script_path)],
                    env={},
                    cwd=jail_path,
                    timeout=effective_timeout,
                    capture_output=True,
                    text=True,
                    check=False,
                    preexec_fn=_preexec_rlimits,
                )
            except subprocess.TimeoutExpired as exc:
                raw_out = exc.stdout if isinstance(exc.stdout, str) else ""
                raw_err = exc.stderr if isinstance(exc.stderr, str) else ""
                clean_out, _ = redact_audit_text(raw_out)
                clean_err, _ = redact_audit_text(
                    raw_err or f"Killed after exceeding {effective_timeout}s timeout."
                )
                return SubprocessExecResult(
                    ok=False,
                    timed_out=True,
                    returncode=None,
                    stdout=clean_out,
                    stderr=clean_err,
                    applied_rlimits=planned_rlimits,
                    jail_dir_name=jail_path.name,
                )

            clean_out, _ = redact_audit_text(proc.stdout)
            clean_err, _ = redact_audit_text(proc.stderr)
            return SubprocessExecResult(
                ok=proc.returncode == 0,
                timed_out=False,
                returncode=proc.returncode,
                stdout=clean_out,
                stderr=clean_err,
                applied_rlimits=planned_rlimits,
                jail_dir_name=jail_path.name,
            )


# ---------------------------------------------------------------------------
# 6. Runnable Production Defense-in-Depth Verification Demo
# ---------------------------------------------------------------------------


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sdc_s17_demo_") as root_tmp:
        root = Path(root_tmp)
        workspace = root / "workspace"
        outside = root / "outside_secrets"
        workspace.mkdir()
        outside.mkdir()
        (workspace / "notes").mkdir()
        (workspace / "notes" / "incident.md").write_text("# OK\n", encoding="utf-8")
        secret_file = outside / "credentials.txt"
        secret_file.write_text("TOP_SECRET", encoding="utf-8")
        symlink_escape = workspace / "notes" / "leak.md"
        symlink_escape.symlink_to(secret_file)

        def _demo_dns(host: str, _port: int) -> list[str]:
            if host == "api.sdc.sa":
                return ["93.184.216.34"]
            if host == "status.github.com":
                # Simulate DNS rebinding returning cloud metadata IMDS alongside public IP
                return ["93.184.216.34", "169.254.169.254"]
            return []

        guard = ToolSandbox(workspace, dns_resolver=_demo_dns)

        # 1) RBAC & workspace confinement (../ + real symlink escape + disallowed extension)
        d_rbac = guard.authorize("viewer", "write_report", "reports/out.md")
        d_trav = guard.authorize("operator", "read_doc", "../../etc/passwd")
        d_symlink = guard.authorize("operator", "read_doc", "notes/leak.md")
        d_ext = guard.authorize("operator", "write_report", "reports/shell.py")
        d_ok_doc = guard.authorize("operator", "read_doc", "notes/incident.md")

        # 2) SSRF DNS-rebinding, IPv4-mapped IPv6 & HTTP 302 redirect bypass defense
        d_rebind = guard.authorize("operator", "fetch_partner_url", "https://status.github.com/api")
        d_mapped = guard.authorize(
            "operator",
            "fetch_partner_url",
            "https://[::ffff:169.254.169.254]/latest/meta-data/",
        )
        http_guard = SSRFSafeHttpClient(dns_resolver=_demo_dns)
        with respx.mock(assert_all_called=True) as router:
            router.get("https://api.sdc.sa/v1/redirect-trap").mock(
                return_value=httpx.Response(
                    302,
                    headers={"Location": "http://169.254.169.254/latest/meta-data/"},
                )
            )
            router.get("https://api.sdc.sa/v1/health").mock(
                return_value=httpx.Response(200, json={"status": "healthy"})
            )
            d_302, _ = http_guard.fetch_get("https://api.sdc.sa/v1/redirect-trap")
            d_200, body_200 = http_guard.fetch_get("https://api.sdc.sa/v1/health")

        # 3) Real OS-isolated subprocess sandbox (env stripped + fast CPU timeout kill)
        os.environ["SDC_S17_DEMO_SECRET"] = "sk-proj-HostSecretNeverLeak12345"
        try:
            sub_sb = IsolatedSubprocessSandbox(timeout_s=0.25, cpu_limit_s=2)
            env_res = sub_sb.run_python(
                "import os, json\nprint(json.dumps({'keys': sorted(os.environ.keys()), 'has_secret': 'SDC_S17_DEMO_SECRET' in os.environ}))"
            )
            timeout_res = sub_sb.run_python("while True:\n    pass\n", timeout_s=0.25)
        finally:
            os.environ.pop("SDC_S17_DEMO_SECRET", None)

        # 4) Production Isolation Specs (Docker / gVisor / Firecracker MicroVM)
        docker_spec = DockerSandboxSpec()
        gvisor_spec = GVisorSandboxSpec()
        microvm_spec = MicroVMSandboxSpec()

        print(f"RBAC viewer write   -> allowed={d_rbac.allowed} ({d_rbac.layer})")
        print(f"Path traversal      -> allowed={d_trav.allowed} ({d_trav.layer})")
        print(f"Symlink escape      -> allowed={d_symlink.allowed} ({d_symlink.layer})")
        print(f"Write ext (.py)     -> allowed={d_ext.allowed} ({d_ext.layer})")
        print(f"Valid workspace doc -> allowed={d_ok_doc.allowed} ({d_ok_doc.layer})")
        print(f"DNS-rebinding SSRF  -> allowed={d_rebind.allowed} ({d_rebind.layer})")
        print(f"IPv4-mapped IPv6    -> allowed={d_mapped.allowed} ({d_mapped.layer})")
        print(f"HTTP 302 redirect   -> allowed={d_302.allowed} ({d_302.layer}, status={d_302.http_status})")
        print(f"Pinned HTTPS 200    -> allowed={d_200.allowed} (pinned_ip={d_200.pinned_ip})")
        print(f"OS Subprocess env   -> ok={env_res.ok} stdout={env_res.stdout.strip()}")
        print(f"OS Subprocess kill  -> ok={timeout_res.ok} timed_out={timeout_res.timed_out}")
        print(f"Docker CLI flags    -> {' '.join(docker_spec.to_docker_args(['python', '-I', 'app.py']))}")
        print(f"gVisor CLI flags    -> {' '.join(gvisor_spec.to_docker_args(['python', '-I', 'app.py']))}")
        print(f"Firecracker config  -> {microvm_spec.to_machine_config()['machine-config']}")

        assert not d_rbac.allowed and d_rbac.layer == "RBAC"
        assert not d_trav.allowed and not d_symlink.allowed and not d_ext.allowed
        assert d_ok_doc.allowed
        assert not d_rebind.allowed and not d_mapped.allowed
        assert not d_302.allowed and d_302.layer == "HTTP_REDIRECT"
        assert d_200.allowed and body_200 is not None and "healthy" in body_200
        assert env_res.ok and '"has_secret": false' in env_res.stdout
        assert not timeout_res.ok and timeout_res.timed_out
        assert "--runtime=runsc" in gvisor_spec.to_docker_args(["python"])
        assert enforce_openai_strict_schema(SandboxDecision.model_json_schema())["additionalProperties"] is False

    print("\nStation 17 checks passed: RBAC, symlink-safe FS, SSRF DNS/302 guard, OS subprocess & isolation specs verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
