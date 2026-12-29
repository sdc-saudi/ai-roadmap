"""Structure-aware secret/PDPL scrubbing and severity-routed alert dispatcher with dedup."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import httpx

from .schemas import AlertRecord

# Hex-boundary safe patterns (ZERO Shannon-entropy mangling!)
ALERT_REDACTION_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"Bearer\s+eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"), "Bearer [REDACTED_JWT]"),
    (re.compile(r"(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis)://[^:\s/@]+:[^@\s/]+@"), "[REDACTED_DB_URI]@"),
    (re.compile(r"(?<![A-Za-z0-9_])sk-(?:proj-|ant-api\d+-|ant-)?[A-Za-z0-9_-]{12,}(?![A-Za-z0-9_])"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?<![A-Za-z0-9_])(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})(?![A-Za-z0-9_])"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"(?<![A-Za-z0-9_])AKIA[0-9A-Z]{16}(?![A-Za-z0-9_])"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"(?<![A-Za-z0-9_])SA\d{2}[A-Z0-9]{20}(?![A-Za-z0-9_])"), "[REDACTED_SA_IBAN]"),
    (re.compile(r"(?<![A-Za-z0-9_+])(?:\+966|00966|0)5\d{8}(?![A-Za-z0-9_])"), "[REDACTED_SA_PHONE]"),
    (re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])"), "[REDACTED_SA_ID]"),
    (re.compile(r"(?<![A-Za-z0-9_.+-])[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?![A-Za-z0-9_])"), "[REDACTED_EMAIL]"),
)


def scrub_alert_text(text: str) -> str:
    """Scrub secrets and Saudi PDPL PII while preserving file paths, UUIDs, and 32-hex OTel trace IDs."""
    cleaned = text
    for pattern, replacement in ALERT_REDACTION_RULES:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def route_for_severity(
    severity: Literal["HEALTHY", "WARNING", "CRITICAL"],
) -> Literal["log_only", "slack_ticket", "pagerduty_and_retrain"]:
    if severity == "CRITICAL":
        return "pagerduty_and_retrain"
    if severity == "WARNING":
        return "slack_ticket"
    return "log_only"


class AlertDispatcher:
    """Severity-routed, deduplicated, secret-scrubbed JSONL + optional webhook alert dispatcher."""

    def __init__(
        self,
        jsonl_path: Path,
        *,
        dedup_window_seconds: float = 300.0,
        webhook_url: str | None = None,
        webhook_transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.jsonl_path = jsonl_path
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.dedup_window_seconds = dedup_window_seconds
        self.webhook_url = webhook_url
        self.webhook_transport = webhook_transport
        self._clock: Callable[[], float] = clock or time.time
        self._last_sent: dict[tuple[str, str, str], float] = {}
        self.emitted_count = 0

    def dispatch(
        self,
        model_id: str,
        severity: Literal["HEALTHY", "WARNING", "CRITICAL"],
        reason: str,
        debug_note: str = "",
    ) -> AlertRecord:
        now = float(self._clock())
        dedup_key = (model_id, severity, reason)
        prev_ts = self._last_sent.get(dedup_key)
        is_dedup = (
            severity != "HEALTHY"
            and prev_ts is not None
            and (now - prev_ts) < self.dedup_window_seconds
        )
        scrubbed_note = scrub_alert_text(debug_note)
        self.emitted_count += 1
        record = AlertRecord(
            alert_id=f"alert-{model_id}-{self.emitted_count}",
            model_id=model_id,
            severity=severity,
            route=route_for_severity(severity),
            reason=reason,
            deduplicated=is_dedup,
            scrubbed_note=scrubbed_note,
            emitted_at=now,
        )
        if not is_dedup:
            self._last_sent[dedup_key] = now
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record.model_dump(), ensure_ascii=False) + "\n")
            if self.webhook_url and severity in {"WARNING", "CRITICAL"}:
                with httpx.Client(transport=self.webhook_transport, timeout=5.0) as client:
                    client.post(self.webhook_url, json=record.model_dump())
        return record
