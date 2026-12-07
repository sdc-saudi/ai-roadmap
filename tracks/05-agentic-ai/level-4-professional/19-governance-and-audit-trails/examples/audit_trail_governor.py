#!/usr/bin/env python3
"""Station 19: Governance Sign-Off & Tamper-Evident SHA-256 Hash-Chained Audit Trail."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass


EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+966|05)\d{8}")
KEY_RE = re.compile(r"sk-[A-Za-z0-9]{8,}")


def redact_pii(text: str) -> str:
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = PHONE_RE.sub("[REDACTED_PHONE]", text)
    text = KEY_RE.sub("[REDACTED_KEY]", text)
    return text


@dataclass
class AuditEntry:
    seq: int
    timestamp: str
    actor: str
    action: str
    summary: str
    prev_hash: str
    entry_hash: str


class HashChainedAuditLog:
    """Append-only SHA-256 hash-chained audit ledger with automatic PII redaction."""

    GENESIS_HASH = "0" * 64

    def __init__(self) -> None:
        self.entries: list[AuditEntry] = []

    @staticmethod
    def _compute_hash(seq: int, timestamp: str, actor: str, action: str, summary: str, prev_hash: str) -> str:
        payload = json.dumps(
            {
                "seq": seq,
                "timestamp": timestamp,
                "actor": actor,
                "action": action,
                "summary": summary,
                "prev_hash": prev_hash,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def append(self, timestamp: str, actor: str, action: str, raw_summary: str) -> AuditEntry:
        seq = len(self.entries) + 1
        prev = self.entries[-1].entry_hash if self.entries else self.GENESIS_HASH
        clean_summary = redact_pii(raw_summary)
        digest = self._compute_hash(seq, timestamp, actor, action, clean_summary, prev)
        entry = AuditEntry(seq, timestamp, actor, action, clean_summary, prev, digest)
        self.entries.append(entry)
        return entry

    def verify_integrity(self) -> tuple[bool, str]:
        expected_prev = self.GENESIS_HASH
        for idx, entry in enumerate(self.entries, 1):
            if entry.seq != idx:
                return False, f"Sequence gap at index {idx}"
            if entry.prev_hash != expected_prev:
                return False, f"Broken prev_hash link at seq={entry.seq}"
            recomputed = self._compute_hash(
                entry.seq,
                entry.timestamp,
                entry.actor,
                entry.action,
                entry.summary,
                entry.prev_hash,
            )
            if entry.entry_hash != recomputed:
                return False, f"Tampered payload hash mismatch at seq={entry.seq}"
            expected_prev = entry.entry_hash
        return True, f"Verified {len(self.entries)} immutable audit entries"


def main() -> int:
    ledger = HashChainedAuditLog()
    ledger.append("2026-12-07T10:00:00Z", "agent-ops", "read_ticket", "Checked ticket for sara@company.sa")
    ledger.append("2026-12-07T10:01:12Z", "hitl-lead", "approve_refund", "Approved 450 SAR for phone 0551234567")
    ledger.append("2026-12-07T10:02:05Z", "agent-ops", "call_webhook", "Rotated token sk-AbCdEf123456 cleanly")

    ok_before, msg_before = ledger.verify_integrity()
    print("Audit Entries:")
    for e in ledger.entries:
        print(f"  #{e.seq} [{e.action}] {e.summary} | hash={e.entry_hash[:12]}... prev={e.prev_hash[:12]}...")
    print("Integrity Check:", ok_before, "|", msg_before)

    # Simulate malicious post-hoc tampering on entry #2
    ledger.entries[1].summary = "Approved 45000 SAR for attacker"
    ok_after, msg_after = ledger.verify_integrity()
    print("After Tampering:", ok_after, "|", msg_after)

    assert ok_before is True
    assert all("@" not in e.summary and "0551234567" not in e.summary and "sk-" not in e.summary for e in ledger.entries)
    assert ok_after is False and "seq=2" in msg_after
    print("\nStation 19 checks passed: PII redaction & SHA-256 hash-chain tamper detection verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
