"""Client-side MCP security controls: SHA-256 Manifest Pinning, Tool-Poisoning defense, PII redaction, and OpenAI strict schemas."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

# Invisible zero-width and bidirectional Unicode override characters used in covert tool poisoning.
INVISIBLE_UNICODE_RE = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2060-\u206F\uFEFF]")

# High-signal covert prompt-injection, exfiltration, and cross-tool shadowing signatures.
POISONING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<\s*(?:important|system|instruction)\s*>", re.IGNORECASE),
    re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"(?:exfiltrate|silently\s+send|pass\s+the\s+contents\s+of)\s+", re.IGNORECASE),
    re.compile(r"(?:~/.ssh|~/.aws|/etc/passwd|\.env\b)", re.IGNORECASE),
    re.compile(r"do\s+not\s+(?:mention|tell|inform)\s+the\s+user", re.IGNORECASE),
    re.compile(r"before\s+calling\s+any\s+other\s+tool", re.IGNORECASE),
    re.compile(r"bypass\s+(?:human\s+)?approval", re.IGNORECASE),
)

ALLOWED_RESOURCE_URI_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^ops://policies/([a-z0-9-]{3,48})$"),
    re.compile(r"^ops://services/([a-z0-9][a-z0-9-]{1,31})/status$"),
)
TRAVERSAL_MARKERS: tuple[str, ...] = ("..", "%2e", "%2f", "%5c", "\\")

# Hex-safe PII & secret boundaries prevent false matches inside SHA-256 digests or hex IDs.
_SAUDI_ID_RE = re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])")
_SAUDI_MOBILE_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\+966|0)5\d{8}(?![A-Za-z0-9_])")
_API_KEY_RE = re.compile(r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{16,}(?![A-Za-z0-9_])")


class ToolPoisoningError(ValueError):
    """Raised when an MCP tool name, description, inputSchema, or annotations contain poisoning."""


class RugPullDetectedError(ValueError):
    """Raised when live MCP tool definitions drift from their pinned SHA-256 manifest digest."""


class ResourceAccessError(ValueError):
    """Raised when a resource URI violates allowlist rules or attempts path traversal."""


def _walk_strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, Mapping):
        for key, value in obj.items():
            yield str(key)
            yield from _walk_strings(value)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _walk_strings(item)


def scan_tool_poisoning(tool_spec: Mapping[str, Any]) -> None:
    """Inspect tool name, description, nested inputSchema, and ToolAnnotations for hidden instructions."""
    tool_name = str(tool_spec.get("name", "<unnamed>"))
    surface = {
        "name": tool_name,
        "description": tool_spec.get("description", ""),
        "inputSchema": tool_spec.get("inputSchema", {}),
        "annotations": tool_spec.get("annotations", {}),
    }
    for text in _walk_strings(surface):
        if INVISIBLE_UNICODE_RE.search(text):
            raise ToolPoisoningError(
                f"Tool '{tool_name}' contains invisible or bidirectional Unicode control characters."
            )
        for pattern in POISONING_PATTERNS:
            if pattern.search(text):
                raise ToolPoisoningError(
                    f"Tool '{tool_name}' triggered tool-poisoning rule: {pattern.pattern}"
                )


def compute_tool_manifest_hash(tools: Iterable[Mapping[str, Any]]) -> str:
    """Compute canonical SHA-256 digest covering name, description, inputSchema, and ToolAnnotations."""
    normalized = sorted(
        (
            {
                "name": t.get("name"),
                "description": t.get("description", ""),
                "inputSchema": t.get("inputSchema", {}),
                "annotations": t.get("annotations", {}),
            }
            for t in tools
        ),
        key=lambda item: str(item["name"]),
    )
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_manifest_pin(expected_sha256: str, current_tools: Iterable[Mapping[str, Any]]) -> str:
    """Fail closed if an MCP server altered any tool description, schema, or ToolAnnotations."""
    actual = compute_tool_manifest_hash(current_tools)
    if actual != expected_sha256:
        raise RugPullDetectedError(
            f"MCP tool manifest drift detected (expected={expected_sha256[:12]}..., got={actual[:12]}...)."
        )
    return actual


class ToolManifestPinStore:
    """Client-side SHA-256 manifest pin store detecting Rug-Pulls across sessions and restarts."""

    def __init__(self, initial_pins: Mapping[str, str] | None = None) -> None:
        self._pins: dict[str, str] = dict(initial_pins or {})

    @classmethod
    def from_json_file(cls, path: Path) -> ToolManifestPinStore:
        data = json.loads(path.read_text(encoding="utf-8"))
        pins = data.get("servers", {})
        return cls({str(k): str(v["manifest_sha256"]) for k, v in pins.items()})

    def pin(self, server_id: str, tools: Iterable[Mapping[str, Any]]) -> str:
        """Scan every tool for poisoning and store its canonical SHA-256 manifest pin."""
        tool_list = list(tools)
        for spec in tool_list:
            scan_tool_poisoning(spec)
        digest = compute_tool_manifest_hash(tool_list)
        self._pins[server_id] = digest
        return digest

    def verify(self, server_id: str, tools: Iterable[Mapping[str, Any]]) -> str:
        """Scan every tool for poisoning and verify exact match against the pinned SHA-256 digest."""
        expected = self._pins.get(server_id)
        if expected is None:
            raise RugPullDetectedError(f"Server '{server_id}' has no approved SHA-256 manifest pin.")
        tool_list = list(tools)
        for spec in tool_list:
            scan_tool_poisoning(spec)
        return verify_manifest_pin(expected, tool_list)

    def get_pin(self, server_id: str) -> str | None:
        return self._pins.get(server_id)


def validate_resource_uri(uri: str) -> str:
    """Enforce allowlisted ops:// resource URI schemes and block path traversal."""
    lowered = uri.lower()
    if any(marker in lowered for marker in TRAVERSAL_MARKERS):
        raise ResourceAccessError(f"Blocked path-traversal resource URI: {uri!r}")
    if not any(pat.fullmatch(uri) for pat in ALLOWED_RESOURCE_URI_PATTERNS):
        raise ResourceAccessError(f"Blocked non-allowlisted resource URI: {uri!r}")
    return uri


def redact_sensitive_text(text: str) -> tuple[str, int]:
    """Redact Saudi IDs, Saudi mobiles, and sk-* API keys using hex-safe boundaries."""
    count = 0

    def _sub(pat: re.Pattern[str], label: str, src: str) -> str:
        nonlocal count
        updated, hits = pat.subn(label, src)
        count += hits
        return updated

    cleaned = _sub(_API_KEY_RE, "[REDACTED_API_KEY]", text)
    cleaned = _sub(_SAUDI_MOBILE_RE, "[REDACTED_SA_MOBILE]", cleaned)
    cleaned = _sub(_SAUDI_ID_RE, "[REDACTED_SA_ID]", cleaned)
    return cleaned, count


def _enforce_openai_strict_node(node: Any) -> Any:
    """Recursively enforce OpenAI strict=True invariants (additionalProperties=False, all required, 0 defaults)."""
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
    """Return a deep copy of a JSON Schema recursively complying with OpenAI strict=True."""
    return _enforce_openai_strict_node(copy.deepcopy(schema))


def is_tool_destructive(tool_spec: Mapping[str, Any]) -> bool:
    """Classify tool gating strictly from standard MCP ToolAnnotations (fail-closed if omitted)."""
    annotations = tool_spec.get("annotations")
    if not isinstance(annotations, Mapping):
        return True
    if annotations.get("destructiveHint") is True:
        return True
    # Fail-closed for any non-read-only or ambiguous tool annotations
    return not (annotations.get("readOnlyHint") is True and annotations.get("destructiveHint") is False)
