#!/usr/bin/env python3
"""Station 14 Example: Secret Leak Scanner (Regex + Entropy), Vault Rotation & Log Redaction."""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("api_token", re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b")),
    ("github_pat", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
    ("db_uri_creds", re.compile(r"\b(?:postgres|mysql|mongodb)://[^:\s]+:[^@\s]+@")),
]

SENSITIVE_KEYS = {"password", "secret", "api_key", "token", "authorization", "private_key"}


def shannon_entropy(text: str) -> float:
    """Calculate Shannon entropy in bits per character."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = float(len(text))
    return round(-sum((c / length) * math.log2(c / length) for c in counts.values()), 4)


def scan_for_secrets(text: str, entropy_threshold: float = 3.5) -> list[dict[str, object]]:
    """Detect leaked credentials via known regex rules and high-entropy token checks."""
    findings: list[dict[str, object]] = []
    matched_spans: set[str] = set()

    for rule_name, pattern in SECRET_PATTERNS:
        for match in pattern.finditer(text):
            val = match.group(0)
            matched_spans.add(val)
            findings.append({"type": rule_name, "preview": val[:6] + "***", "entropy": shannon_entropy(val)})

    for token in re.findall(r"[A-Za-z0-9_/+=-]{20,}", text):
        if token in matched_spans:
            continue
        ent = shannon_entropy(token)
        if ent >= entropy_threshold:
            findings.append({"type": "high_entropy_token", "preview": token[:6] + "***", "entropy": ent})

    return findings


@dataclass
class SecretRecord:
    """Versioned secret entry with rotation timestamp."""

    value: str
    rotated_at: datetime


@dataclass
class SecretVault:
    """In-memory / environment secret loader enforcing rotation age limits."""

    max_age_days: int = 90
    secrets: dict[str, SecretRecord] = field(default_factory=dict)

    def put_secret(self, name: str, value: str, rotated_at: datetime) -> None:
        self.secrets[name] = SecretRecord(value=value, rotated_at=rotated_at)

    def get_secret(self, name: str, now: datetime) -> str:
        if name in self.secrets:
            rec = self.secrets[name]
            age_days = (now - rec.rotated_at).days
            if age_days > self.max_age_days:
                raise PermissionError(f"Secret '{name}' expired ({age_days}d > {self.max_age_days}d)")
            return rec.value
        env_val = os.getenv(name)
        if env_val:
            return env_val
        raise KeyError(f"Missing required secret: {name}")

    def audit_rotation(self, now: datetime) -> list[str]:
        return [
            name for name, rec in self.secrets.items()
            if (now - rec.rotated_at).days > self.max_age_days
        ]


def redact_text(text: str) -> str:
    """Mask known secrets and high-entropy tokens inside free-form strings."""
    cleaned = text
    for _, pattern in SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    for token in re.findall(r"[A-Za-z0-9_/+=-]{20,}", cleaned):
        if shannon_entropy(token) >= 3.5:
            cleaned = cleaned.replace(token, "[REDACTED]")
    return cleaned


def redact_log_record(record: object) -> object:
    """Recursively redact sensitive dict keys and leaked secrets from structured logs."""
    if isinstance(record, dict):
        sanitized: dict[str, object] = {}
        for k, v in record.items():
            if str(k).lower() in SENSITIVE_KEYS:
                sanitized[str(k)] = "[REDACTED]"
            else:
                sanitized[str(k)] = redact_log_record(v)
        return sanitized
    if isinstance(record, list):
        return [redact_log_record(item) for item in record]
    if isinstance(record, str):
        return redact_text(record)
    return record


def main() -> int:
    sample_config = (
        "db_url=postgres://mluser:S3cretPass!@db.internal:5432/prod\n"
        "openai=sk-prod9988776655443322\n"
        "custom_hmac=xK9mP2vQ8zR4wL7nJ3bT6cY5dF1gH0sA"
    )
    leaks = scan_for_secrets(sample_config)
    print("Secret Scan Findings:", leaks)

    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    vault = SecretVault(max_age_days=90)
    vault.put_secret("MODEL_SIGNING_KEY", "k9X#2mQp8Rz4vW7n", datetime(2026, 4, 15, tzinfo=timezone.utc))
    vault.put_secret("LEGACY_TOKEN", "old-token-val", datetime(2026, 1, 1, tzinfo=timezone.utc))

    active_key = vault.get_secret("MODEL_SIGNING_KEY", now)
    expired = vault.audit_rotation(now)
    print("Active Secret Loaded (masked):", active_key[:3] + "***", "| Expired Keys:", expired)

    raw_log = {
        "event": "inference_request",
        "headers": {"Authorization": "Bearer sk-prod9988776655443322", "trace_id": "tr-109"},
        "message": "Failed connecting postgres://mluser:S3cretPass!@db.internal:5432/prod",
    }
    safe_log = redact_log_record(raw_log)
    print("Redacted Log:", safe_log)

    assert len(leaks) >= 3
    assert expired == ["LEGACY_TOKEN"]
    assert safe_log["headers"]["Authorization"] == "[REDACTED]"  # type: ignore[index]
    assert "S3cretPass" not in str(safe_log)
    print("Station 14 security & secrets checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
