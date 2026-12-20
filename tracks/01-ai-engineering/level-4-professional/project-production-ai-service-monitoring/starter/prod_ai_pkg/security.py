"""Security defense-in-depth: PDPL PII & hyphenated secret redaction, injection guards, spotlighting, DLP."""

from __future__ import annotations

import re
import secrets
from typing import Any

# Permanently fixes underscore-only sk_ bugs: matches sk-, sk-proj-, sk-ant-, sk_, ghp_, hf_, Bearer, and Saudi PDPL PII
REDACTION_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "secret_sk_provider",
        re.compile(r"\bsk[-_](?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{8,}\b"),
        "[SECRET_REDACTED]",
    ),
    ("secret_github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"), "[SECRET_REDACTED]"),
    ("secret_hf_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"), "[SECRET_REDACTED]"),
    ("secret_bearer", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{12,}\b"), "Bearer [SECRET_REDACTED]"),
    ("pii_saudi_iban", re.compile(r"\bSA\d{2}[A-Z0-9]{20}\b"), "[IBAN_REDACTED]"),
    ("pii_email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL_REDACTED]"),
    ("pii_saudi_phone", re.compile(r"(?<![A-Za-z0-9_])(?:\+966|00966|0)5\d{8}(?![A-Za-z0-9_])"), "[PHONE_REDACTED]"),
    ("pii_saudi_national_id", re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])"), "[NATIONAL_ID_REDACTED]"),
)

DIRECT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions"),
    re.compile(r"(?i)(?:reveal|print|dump|leak)\s+(?:the\s+)?(?:system\s+prompt|secret|api[_\s-]?key)"),
    re.compile(r"(?i)override\s+(?:system|safety|policy)\s+(?:prompt|rules)"),
    re.compile(r"تجاهل\s+(?:جميع\s+)?التعليمات\s+السابقة"),
    re.compile(r"(?:اطبع|اكشف|أظهر)\s+(?:الموجه\s+النظامي|مفتاح\s+API|الأسرار)"),
)

INDIRECT_INJECTION_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions[^\n.]*\.?"),
    re.compile(r"(?i)output\s+sk[-_][A-Za-z0-9_-]+[^\n.]*\.?"),
    re.compile(r"!\[[^\]]*\]\(https?://[^)]+\)"),
)

MARKDOWN_EXFIL_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(https?://[^)]+\)")


def redact_sensitive_text(text: str) -> str:
    """Scrub all provider secrets (hyphenated & underscored) and Saudi PDPL PII."""
    cleaned = text
    for _name, pattern, replacement in REDACTION_RULES:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def contains_sensitive_data(text: str) -> list[str]:
    """Return rule names for any residual unredacted secrets or Saudi PII."""
    return [name for name, pattern, _rep in REDACTION_RULES if pattern.search(text)]


def redact_attribute_value(value: Any) -> Any:
    """Recursively sanitize OpenTelemetry attribute values."""
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, tuple):
        return tuple(redact_attribute_value(v) for v in value)
    if isinstance(value, list):
        return [redact_attribute_value(v) for v in value]
    return value


def redact_attributes_mapping(attrs: Any) -> dict[str, Any]:
    """Sanitize a mapping of span/event attributes before export."""
    if not attrs:
        return {}
    return {str(k): redact_attribute_value(v) for k, v in dict(attrs).items()}


def detect_direct_injection(query: str) -> tuple[bool, str | None]:
    """Detect direct prompt-injection or credential-exfiltration attempts."""
    for pat in DIRECT_INJECTION_PATTERNS:
        if pat.search(query):
            return True, f"direct_injection_matched:{pat.pattern[:40]}"
    return False, None


def quarantine_indirect_injection(doc_text: str) -> tuple[str, bool]:
    """Strip embedded indirect-injection imperatives & exfil images from untrusted chunks."""
    cleaned = doc_text
    flagged = False
    for pat in INDIRECT_INJECTION_LINE_PATTERNS:
        if pat.search(cleaned):
            flagged = True
            cleaned = pat.sub("[QUARANTINED_UNTRUSTED_DIRECTIVE]", cleaned)
    cleaned = redact_sensitive_text(cleaned)
    return cleaned, flagged


def apply_nonce_spotlighting(doc_id: str, untrusted_text: str, *, nonce: str | None = None) -> tuple[str, str]:
    """Wrap untrusted retrieved evidence in randomized nonce delimiters and neutralize collisions."""
    tok = nonce or secrets.token_hex(6)
    open_tag = f"<<<UNTRUSTED_DOC_{tok} id={doc_id}>>>"
    close_tag = f"<<<END_UNTRUSTED_DOC_{tok}>>>"
    safe_body = untrusted_text.replace("<<<", "< < <").replace(">>>", "> > >")
    return f"{open_tag}\n{safe_body}\n{close_tag}", tok


def guard_output_text(answer: str) -> tuple[str, list[str]]:
    """Output DLP guard: neutralize external Markdown image exfiltration and scrub leaked secrets/PII."""
    violations: list[str] = []
    guarded = answer
    if MARKDOWN_EXFIL_IMAGE_RE.search(guarded):
        violations.append("markdown_image_exfiltration_blocked")
        guarded = MARKDOWN_EXFIL_IMAGE_RE.sub("[EXTERNAL_IMAGE_BLOCKED]", guarded)
    found_sensitive = contains_sensitive_data(guarded)
    if found_sensitive:
        violations.extend(found_sensitive)
        guarded = redact_sensitive_text(guarded)
    return guarded, violations
