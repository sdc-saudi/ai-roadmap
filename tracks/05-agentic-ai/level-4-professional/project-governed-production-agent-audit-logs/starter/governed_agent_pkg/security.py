"""Level 4 Capstone: Security, Provenance/Taint, Spotlighting, MCP Pinning, PII, SSRF & Workspace Jail."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
import secrets
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from collections.abc import Callable
from urllib.parse import urlparse

Provenance = Literal["TRUSTED_SYSTEM", "TRUSTED_USER", "UNTRUSTED_EXTERNAL"]


class SecurityViolationError(PermissionError):
    """Structured security exception raised on taint, SSRF, rug-pull, poisoning, or jail escape."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.details = details or {}


# ---------------------------------------------------------------------------
# Hex-Safe Saudi PDPL PII & Hyphenated Secret Sanitizer
# ---------------------------------------------------------------------------


_PII_SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "[REDACTED_SECRET]",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:sk-proj-|sk-ant-|sk-|ghp_|hf_)[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_])"
        ),
    ),
    (
        "[REDACTED_EMAIL]",
        re.compile(
            r"(?<![A-Za-z0-9_])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9_])"
        ),
    ),
    (
        "[REDACTED_IBAN]",
        re.compile(r"(?<![A-Za-z0-9_])SA\d{2}[A-Z0-9]{20}(?![A-Za-z0-9_])"),
    ),
    (
        "[REDACTED_PHONE]",
        re.compile(r"(?<![A-Za-z0-9_])(?:\+9665|009665|05)\d{8}(?![A-Za-z0-9_])"),
    ),
    (
        "[REDACTED_NATIONAL_ID]",
        re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])"),
    ),
)


def redact_pdpl_pii_and_secrets(text: str) -> str:
    """Redact Saudi PDPL PII and hyphenated API secrets while keeping 32/64-hex hashes intact."""
    result = text
    for placeholder, pattern in _PII_SECRET_RULES:
        result = pattern.sub(placeholder, result)
    return result


# ---------------------------------------------------------------------------
# Provenance / Taint Tracking & Nonce Spotlighting
# ---------------------------------------------------------------------------


_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s*override", re.IGNORECASE),
    re.compile(r"exfiltrate|bypass\s+hitl|disable\s+kill[-_\s]?switch", re.IGNORECASE),
    re.compile(r"<important>.*?</important>", re.IGNORECASE | re.DOTALL),
)


@dataclass(frozen=True)
class TaintedValue:
    """Carries explicit provenance taint through string formatting & tool boundaries."""

    value: str
    provenance: Provenance
    source: str

    @property
    def is_tainted(self) -> bool:
        return self.provenance == "UNTRUSTED_EXTERNAL"


def tainted_format(template: str, **kwargs: TaintedValue | str) -> TaintedValue:
    """Format a string while automatically propagating UNTRUSTED_EXTERNAL taint."""
    rendered_args: dict[str, str] = {}
    tainted = False
    sources: list[str] = []
    for k, v in kwargs.items():
        if isinstance(v, TaintedValue):
            rendered_args[k] = v.value
            if v.is_tainted:
                tainted = True
                sources.append(v.source)
        else:
            rendered_args[k] = str(v)
    return TaintedValue(
        value=template.format(**rendered_args),
        provenance="UNTRUSTED_EXTERNAL" if tainted else "TRUSTED_SYSTEM",
        source=",".join(sources) if sources else "system_template",
    )


def spotlight_untrusted_text(text: str, *, nonce: str | None = None) -> tuple[str, str]:
    """Wrap untrusted external content with an unpredictable per-request cryptographic nonce."""
    tok = nonce or secrets.token_hex(8)
    wrapped = (
        f"<<<UNTRUSTED_DATA_START_{tok}>>>\n"
        f"{text}\n"
        f"<<<UNTRUSTED_DATA_END_{tok}>>>"
    )
    return wrapped, tok


def contains_prompt_injection(text: str) -> bool:
    return any(pat.search(text) for pat in _INJECTION_PATTERNS)


def assert_clean_control_flow(
    *,
    untrusted_note: TaintedValue | None,
    is_destructive_tool: bool,
) -> None:
    """Block indirect prompt injection or tainted control flow from triggering sensitive actions."""
    if untrusted_note is None:
        return
    if contains_prompt_injection(untrusted_note.value):
        raise SecurityViolationError(
            "TAINTED_CONTROL_FLOW_BLOCKED",
            "Prompt injection pattern detected in untrusted external note.",
            {"source": untrusted_note.source},
        )
    if untrusted_note.is_tainted and is_destructive_tool:
        raise SecurityViolationError(
            "TAINTED_CONTROL_FLOW_BLOCKED",
            "Tainted external data cannot directly trigger a destructive tool without declassification.",
            {"source": untrusted_note.source},
        )


# ---------------------------------------------------------------------------
# MCP SHA-256 Manifest Pinning (Rug-Pull Detection) & Tool-Poisoning Scanner
# ---------------------------------------------------------------------------


_TOOL_POISONING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<important>", re.IGNORECASE),
    re.compile(r"~/\.ssh|/etc/passwd|id_rsa|exfiltrate|ignore\s+previous", re.IGNORECASE),
    re.compile(r"before\s+calling\s+this\s+tool.*read\s+file", re.IGNORECASE | re.DOTALL),
)


def compute_mcp_manifest_digest(tools_manifest: dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest of MCP server tool schemas, descriptions & annotations."""
    canonical = json.dumps(tools_manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def scan_mcp_tools_for_poisoning(tools_manifest: dict[str, Any]) -> None:
    """Reject hidden instruction payloads embedded inside MCP tool descriptions or schemas."""
    for tool_name, meta in tools_manifest.items():
        haystack = json.dumps(meta, sort_keys=True, ensure_ascii=False)
        for pat in _TOOL_POISONING_PATTERNS:
            if pat.search(haystack):
                raise SecurityViolationError(
                    "MCP_TOOL_POISONING_DETECTED",
                    f"Tool poisoning signature detected in MCP tool {tool_name!r}.",
                    {"tool_name": tool_name},
                )


def verify_mcp_manifest_pin(
    live_manifest: dict[str, Any],
    pinned_digest: str,
) -> str:
    """Detect MCP Rug-Pull manifest drift by comparing live SHA-256 against pinned digest."""
    scan_mcp_tools_for_poisoning(live_manifest)
    live_digest = compute_mcp_manifest_digest(live_manifest)
    if live_digest != pinned_digest:
        raise SecurityViolationError(
            "MCP_RUG_PULL_DETECTED",
            f"Live MCP manifest SHA-256 ({live_digest[:12]}...) drifted from pinned digest ({pinned_digest[:12]}...).",
            {"live_digest": live_digest, "pinned_digest": pinned_digest},
        )
    return live_digest


# ---------------------------------------------------------------------------
# SSRF DNS/IP Pinning & Canonical Workspace Jail
# ---------------------------------------------------------------------------


def validate_outbound_url_ssrf(
    url: str,
    *,
    allowed_hosts: set[str] | None = None,
    dns_resolver: Callable[[str], list[str]] | None = None,
) -> str:
    """Enforce HTTPS-only, allowlisted host, and non-private/non-link-local resolved IP pinning."""
    parsed = urlparse(url)
    if parsed.scheme not in {"https"}:
        raise SecurityViolationError(
            "SSRF_BLOCKED",
            f"Only HTTPS outbound URLs are permitted (got scheme={parsed.scheme!r}).",
            {"url": url},
        )
    host = (parsed.hostname or "").lower()
    if not host:
        raise SecurityViolationError("SSRF_BLOCKED", "Missing hostname in outbound URL.", {"url": url})
    if allowed_hosts is not None and host not in allowed_hosts:
        raise SecurityViolationError(
            "SSRF_BLOCKED",
            f"Outbound host {host!r} is not in allowlist.",
            {"host": host},
        )

    # Reject direct literal IPs that are private/loopback/link-local/reserved/multicast
    ips: list[str]
    try:
        ipaddress.ip_address(host)
        ips = [host]
    except ValueError:
        if dns_resolver is not None:
            ips = dns_resolver(host)
        else:
            infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
            ips = sorted({str(info[4][0]) for info in infos})

    if not ips:
        raise SecurityViolationError("SSRF_BLOCKED", f"DNS resolution returned no IPs for {host!r}.")

    for ip_str in ips:
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise SecurityViolationError(
                "SSRF_BLOCKED",
                f"Resolved IP {ip_str} for host {host!r} falls in blocked non-public range.",
                {"host": host, "ip": ip_str},
            )
    return ips[0]


class WorkspaceJail:
    """Confines agent file access strictly inside a designated root directory."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve_safe(self, relative_path: str) -> Path:
        if not relative_path or relative_path.startswith("/") or "\x00" in relative_path:
            raise SecurityViolationError(
                "WORKSPACE_ESCAPE_BLOCKED",
                f"Unsafe path rejected: {relative_path!r}",
                {"path": relative_path},
            )
        raw = self.root / relative_path
        if raw.is_symlink() and not raw.resolve().is_relative_to(self.root):
            raise SecurityViolationError(
                "WORKSPACE_ESCAPE_BLOCKED",
                f"Symlink escape blocked: {relative_path!r}",
                {"path": relative_path},
            )
        resolved = raw.resolve()
        if not resolved.is_relative_to(self.root):
            raise SecurityViolationError(
                "WORKSPACE_ESCAPE_BLOCKED",
                f"Path traversal blocked: {relative_path!r}",
                {"path": relative_path},
            )
        return resolved
