"""Level 4 Capstone: Real OpenTelemetry GenAI Tracing & HMAC-SHA256 Audit Ledger with Key Rotation."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from collections.abc import Callable

from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from .security import redact_pdpl_pii_and_secrets

GENESIS_HASH = "0" * 64


# ---------------------------------------------------------------------------
# OpenTelemetry GenAI Tracing with Pre-Export Hex-Safe PDPL Redaction
# ---------------------------------------------------------------------------


class PDPLRedactingSpanProcessor(SpanProcessor):
    """Sanitizes every span attribute for Saudi PDPL PII & hyphenated secrets BEFORE export."""

    def __init__(self, next_processor: SpanProcessor) -> None:
        self._next = next_processor

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        self._next.on_start(span, parent_context)

    def on_end(self, span: ReadableSpan) -> None:
        clean_attrs: dict[str, Any] = {}
        for k, v in (span.attributes or {}).items():
            clean_attrs[k] = redact_pdpl_pii_and_secrets(v) if isinstance(v, str) else v
        sanitized = ReadableSpan(
            name=span.name,
            context=span.context,
            parent=span.parent,
            resource=span.resource,
            attributes=clean_attrs,
            events=span.events,
            links=span.links,
            kind=span.kind,
            instrumentation_scope=span.instrumentation_scope,
            status=span.status,
            start_time=span.start_time,
            end_time=span.end_time,
        )
        self._next.on_end(sanitized)

    def shutdown(self) -> None:
        self._next.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self._next.force_flush(timeout_millis)


class GovernedTelemetry:
    """Self-contained OpenTelemetry SDK pipeline emitting parent-child `gen_ai.*` spans."""

    def __init__(self) -> None:
        _ = otel_trace
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(
            PDPLRedactingSpanProcessor(SimpleSpanProcessor(self.exporter))
        )
        self.tracer = self.provider.get_tracer("sdc.t05.p4.governed_agent", "1.0.0")

    def finished_spans(self) -> list[ReadableSpan]:
        return list(self.exporter.get_finished_spans())

    def clear(self) -> None:
        self.exporter.clear()


# ---------------------------------------------------------------------------
# Persisted Append-Only `HMAC-SHA256` Signed JSONL Audit Ledger + Key Rotation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LedgerCheckpoint:
    """Detached signed checkpoint preventing silent tail truncation."""

    seq: int
    head_hash: str
    key_id: str
    signature: str


class SignedGovernedAuditLedger:
    """Persisted JSONL audit ledger with SHA-256 chain, HMAC-SHA256 key rotation & attribution."""

    def __init__(
        self,
        ledger_path: Path,
        *,
        key_ring: dict[str, bytes] | None = None,
        active_key_id: str = "k-2026-q1",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ledger_path = ledger_path
        self.key_ring: dict[str, bytes] = dict(
            key_ring
            or {
                "k-2026-q1": b"sdc-p4-hmac-key-2026-q1-secret",
            }
        )
        if active_key_id not in self.key_ring:
            raise ValueError(f"active_key_id {active_key_id!r} missing from key_ring")
        self.active_key_id = active_key_id
        self.clock = clock
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)

    def rotate_key(self, new_key_id: str, new_secret: bytes) -> None:
        """Rotate signing key mid-ledger while preserving older keys for historical verification."""
        if not new_key_id or not new_secret:
            raise ValueError("new_key_id and new_secret must be non-empty")
        self.key_ring[new_key_id] = new_secret
        self.active_key_id = new_key_id

    def _read_records(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        lines = [ln for ln in self.ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [json.loads(ln) for ln in lines]

    @staticmethod
    def _canonical_body(record: dict[str, Any]) -> str:
        body = {k: v for k, v in record.items() if k not in {"entry_hash", "hmac_sig"}}
        return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def append(
        self,
        *,
        acting_human_id: str,
        delegating_agent_id: str,
        tool_name: str,
        outcome: str,
        summary: str,
        trace_id: str,
    ) -> dict[str, Any]:
        records = self._read_records()
        seq = len(records) + 1
        prev_hash = records[-1]["entry_hash"] if records else GENESIS_HASH
        key_id = self.active_key_id
        secret = self.key_ring[key_id]

        record: dict[str, Any] = {
            "seq": seq,
            "timestamp": round(self.clock(), 3),
            "acting_human_id": acting_human_id,
            "delegating_agent_id": delegating_agent_id,
            "tool_name": tool_name,
            "outcome": outcome,
            "summary": redact_pdpl_pii_and_secrets(summary),
            "trace_id": trace_id,
            "key_id": key_id,
            "prev_hash": prev_hash,
        }
        canonical = self._canonical_body(record)
        entry_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        sig = hmac.new(
            secret, f"{canonical}|{entry_hash}".encode(), hashlib.sha256
        ).hexdigest()
        record["entry_hash"] = entry_hash
        record["hmac_sig"] = sig

        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
        return record

    def create_checkpoint(self) -> LedgerCheckpoint:
        records = self._read_records()
        seq = len(records)
        head_hash = records[-1]["entry_hash"] if records else GENESIS_HASH
        key_id = self.active_key_id
        sig = hmac.new(
            self.key_ring[key_id],
            f"checkpoint|{seq}|{head_hash}".encode(),
            hashlib.sha256,
        ).hexdigest()
        return LedgerCheckpoint(seq=seq, head_hash=head_hash, key_id=key_id, signature=sig)

    def verify(
        self, *, checkpoint: LedgerCheckpoint | None = None
    ) -> tuple[bool, str | None, int]:
        records = self._read_records()
        prev_hash = GENESIS_HASH

        for idx, rec in enumerate(records, start=1):
            if rec.get("seq") != idx:
                return False, "SEQUENCE_GAP", len(records)
            if rec.get("prev_hash") != prev_hash:
                return False, "PREV_HASH_MISMATCH", len(records)
            key_id = str(rec.get("key_id", ""))
            if key_id not in self.key_ring:
                return False, "UNKNOWN_KEY_ID", len(records)

            canonical = self._canonical_body(rec)
            expected_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            if not hmac.compare_digest(expected_hash, str(rec.get("entry_hash", ""))):
                return False, "HASH_MISMATCH", len(records)

            expected_sig = hmac.new(
                self.key_ring[key_id],
                f"{canonical}|{expected_hash}".encode(),
                hashlib.sha256,
            ).hexdigest()
            if not hmac.compare_digest(expected_sig, str(rec.get("hmac_sig", ""))):
                return False, "HMAC_MISMATCH", len(records)

            prev_hash = expected_hash

        if checkpoint is not None:
            if checkpoint.key_id not in self.key_ring:
                return False, "UNKNOWN_CHECKPOINT_KEY_ID", len(records)
            expected_cp_sig = hmac.new(
                self.key_ring[checkpoint.key_id],
                f"checkpoint|{checkpoint.seq}|{checkpoint.head_hash}".encode(),
                hashlib.sha256,
            ).hexdigest()
            if not hmac.compare_digest(expected_cp_sig, checkpoint.signature):
                return False, "CHECKPOINT_SIGNATURE_INVALID", len(records)
            if len(records) < checkpoint.seq:
                return False, "TAIL_TRUNCATION_DETECTED", len(records)
            if checkpoint.seq > 0 and records[checkpoint.seq - 1]["entry_hash"] != checkpoint.head_hash:
                return False, "CHECKPOINT_HASH_MISMATCH", len(records)

        return True, None, len(records)
