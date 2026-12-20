#!/usr/bin/env python3
"""Station 19: Governance, Compliance Mapping & Signed Append-Only JSONL Audit Ledger.

Production-grade governance and tamper-evident audit ledger implementing:
1. Persisted append-only `.jsonl` audit ledger (`SignedAuditLedger`) surviving process restarts.
2. Dual cryptographic integrity:
   - Sequential `SHA-256` hash chain (`GENESIS_HASH` -> `prev_hash` -> `entry_hash`)
   - Keyed `HMAC-SHA256` signatures (`hmac.new(..., hashlib.sha256)`) verified in constant time
     via `hmac.compare_digest`
   - Multi-key `key_ring` with mid-ledger `key_id` rotation (`k-2026-q1` -> `k-2026-q2`)
3. Tamper, deletion, and tail-truncation detection (`verify_ledger`) using signed detached
   checkpoints (`LedgerCheckpoint`), `checkpoint_head_hash`, and `expected_min_count`.
4. Explicit accountability attribution chain on every `AuditRecord`:
   `acting_human_id -> delegating_agent_id -> tool_name`.
5. Pre-hash / pre-storage Saudi SDAIA PDPL hex-safe PII and hyphenated secret redaction
   (emails, Saudi mobile `+9665`/`009665`/`05`, National/Iqama IDs `[12]\\d{9}`, Saudi IBAN,
   and `sk-proj-`/`sk-ant-`/`sk-`/`ghp_`/`hf_` secrets) preserving 32/64-hex digests intact.
6. Structured multi-framework `ComplianceControlMapping` tying controls to Saudi SDAIA / PDPL,
   EU AI Act (Articles 12 & 14), and NIST AI RMF (Govern, Map, Measure, Manage).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

# ---------------------------------------------------------------------------
# 1. Saudi SDAIA / PDPL Hex-Safe PII & Hyphenated Secret Redaction
# ---------------------------------------------------------------------------

_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:sk-proj-[A-Za-z0-9_-]{12,}|sk-ant-[A-Za-z0-9_-]{12,}|"
    r"sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{16,})(?![A-Za-z0-9_])"
)
_SAUDI_IBAN_RE = re.compile(r"(?<![A-Za-z0-9_])SA\d{2}[A-Z0-9]{20}(?![A-Za-z0-9_])")
_SAUDI_PHONE_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\+9665|009665|05)\d{8}(?![A-Za-z0-9_])")
_SAUDI_ID_RE = re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])")
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9_])"
)


def redact_pdpl_pii_and_secrets(text: str) -> tuple[str, int]:
    """Redact secrets and Saudi PDPL PII without corrupting 32-hex trace IDs or 64-hex SHA-256."""
    total_hits = 0

    def _sub(pattern: re.Pattern[str], token: str, src: str) -> str:
        nonlocal total_hits
        cleaned, count = pattern.subn(token, src)
        total_hits += count
        return cleaned

    out = _sub(_SECRET_RE, "[REDACTED_SECRET]", text)
    out = _sub(_SAUDI_IBAN_RE, "[REDACTED_SA_IBAN]", out)
    out = _sub(_SAUDI_PHONE_RE, "[REDACTED_SA_PHONE]", out)
    out = _sub(_SAUDI_ID_RE, "[REDACTED_SA_ID]", out)
    out = _sub(_EMAIL_RE, "[REDACTED_EMAIL]", out)
    return out, total_hits


# ---------------------------------------------------------------------------
# 2. Pydantic v2 Audit, Checkpoint & Multi-Framework Compliance Models
# ---------------------------------------------------------------------------

ComplianceFramework = Literal["SDAIA_PDPL", "EU_AI_ACT", "NIST_AI_RMF"]
DEFAULT_FRAMEWORKS: tuple[ComplianceFramework, ...] = (
    "SDAIA_PDPL",
    "EU_AI_ACT",
    "NIST_AI_RMF",
)
GENESIS_HASH = "0" * 64


class AuditRecord(BaseModel):
    """Cryptographically chained and HMAC-SHA256 signed audit record with full attribution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seq: int = Field(ge=1)
    timestamp: str = Field(min_length=1)
    acting_human_id: str = Field(min_length=1)
    delegating_agent_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    action: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    compliance_frameworks: list[ComplianceFramework] = Field(
        default_factory=lambda: list(DEFAULT_FRAMEWORKS)
    )
    key_id: str = Field(min_length=1)
    prev_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    entry_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    hmac_signature: str = Field(pattern=r"^[0-9a-f]{64}$")


class LedgerCheckpoint(BaseModel):
    """Signed detached checkpoint pinning the ledger head to defeat silent tail truncation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    record_count: int = Field(ge=0)
    head_seq: int = Field(ge=0)
    head_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    key_id: str = Field(min_length=1)
    created_at: str = Field(min_length=1)
    checkpoint_hmac: str = Field(pattern=r"^[0-9a-f]{64}$")


class VerificationResult(BaseModel):
    """Structured outcome of full ledger verification (hash chain + HMAC + checkpoint)."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    verified_count: int = Field(ge=0)
    head_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    failure_code: Literal[
        "OK",
        "MALFORMED_RECORD",
        "SEQUENCE_GAP",
        "BROKEN_HASH_LINK",
        "HASH_MISMATCH",
        "UNKNOWN_KEY_ID",
        "HMAC_MISMATCH",
        "CHECKPOINT_HMAC_INVALID",
        "TAIL_TRUNCATION_DETECTED",
    ] = "OK"
    failed_seq: int | None = None
    message: str


class ComplianceControlMapping(BaseModel):
    """Maps concrete audit ledger controls to Saudi SDAIA PDPL, EU AI Act, and NIST AI RMF."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    control_id: str = Field(min_length=1)
    framework: ComplianceFramework
    clause_reference: str = Field(min_length=1)
    control_objective: str = Field(min_length=1)
    technical_mechanism: str = Field(min_length=1)
    verification_evidence: str = Field(min_length=1)


def build_default_compliance_mappings() -> list[ComplianceControlMapping]:
    """Return structured governance mappings across SDAIA PDPL, EU AI Act, and NIST AI RMF."""
    return [
        ComplianceControlMapping(
            control_id="GOV-PDPL-01",
            framework="SDAIA_PDPL",
            clause_reference="PDPL Art. 10, Art. 19 & Art. 29 (Data Minimization & Safeguards)",
            control_objective="Prevent personal data and credential leakage inside immutable audit logs.",
            technical_mechanism=(
                "Pre-hash hex-safe redaction of Saudi National/Iqama IDs, +9665/05 mobiles, "
                "SA IBANs, emails, and hyphenated API keys before hashing or writing to JSONL."
            ),
            verification_evidence="Zero raw PII/secrets in JSONL ledger while preserving 32/64-hex IDs.",
        ),
        ComplianceControlMapping(
            control_id="GOV-EUAI-12",
            framework="EU_AI_ACT",
            clause_reference="EU AI Act Article 12 (Record-Keeping & Automatic Event Logging)",
            control_objective="Maintain chronological, tamper-evident logs of high-risk autonomous actions.",
            technical_mechanism=(
                "Append-only JSONL ledger chaining SHA-256 prev_hash -> entry_hash with "
                "HMAC-SHA256 signatures and detached signed checkpoints against tail truncation."
            ),
            verification_evidence="verify_ledger() passes hash-chain, HMAC, and checkpoint validation.",
        ),
        ComplianceControlMapping(
            control_id="GOV-EUAI-14",
            framework="EU_AI_ACT",
            clause_reference="EU AI Act Article 14 (Human Oversight & Accountability)",
            control_objective="Guarantee clear human-to-agent-to-tool attribution for every action.",
            technical_mechanism=(
                "Mandatory acting_human_id -> delegating_agent_id -> tool_name fields enforced "
                "by Pydantic v2 AuditRecord schema and covered by SHA-256 and HMAC-SHA256."
            ),
            verification_evidence="Every persisted AuditRecord contains verified attribution triad.",
        ),
        ComplianceControlMapping(
            control_id="GOV-NIST-01",
            framework="NIST_AI_RMF",
            clause_reference="NIST AI RMF 1.0 (Govern 1.4, Map 5.1, Measure 2.7, Manage 4.1)",
            control_objective="Enforce cryptographic auditability, key rotation hygiene, and incident readiness.",
            technical_mechanism=(
                "Versioned key_ring supporting mid-ledger key_id rotation without invalidating "
                "historical records, verified via constant-time hmac.compare_digest."
            ),
            verification_evidence="Multi-key verification across rotated keys and instant forgery rejection.",
        ),
    ]


# ---------------------------------------------------------------------------
# 3. Persisted Append-Only JSONL Signed Audit Ledger
# ---------------------------------------------------------------------------


def _canonical_record_payload(
    *,
    seq: int,
    timestamp: str,
    acting_human_id: str,
    delegating_agent_id: str,
    tool_name: str,
    action: str,
    summary: str,
    compliance_frameworks: Sequence[ComplianceFramework],
    key_id: str,
    prev_hash: str,
) -> bytes:
    """Serialize deterministic canonical JSON bytes covered by SHA-256 and HMAC-SHA256."""
    body = {
        "seq": seq,
        "timestamp": timestamp,
        "acting_human_id": acting_human_id,
        "delegating_agent_id": delegating_agent_id,
        "tool_name": tool_name,
        "action": action,
        "summary": summary,
        "compliance_frameworks": list(compliance_frameworks),
        "key_id": key_id,
        "prev_hash": prev_hash,
    }
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _compute_entry_hash(canonical_payload: bytes) -> str:
    return hashlib.sha256(canonical_payload).hexdigest()


def _compute_hmac_signature(secret_key: bytes, canonical_payload: bytes, entry_hash: str) -> str:
    mac_input = canonical_payload + b"|" + entry_hash.encode("ascii")
    return hmac.new(secret_key, mac_input, hashlib.sha256).hexdigest()


def _compute_checkpoint_hmac(
    secret_key: bytes,
    *,
    record_count: int,
    head_seq: int,
    head_hash: str,
    key_id: str,
    created_at: str,
) -> str:
    payload = json.dumps(
        {
            "record_count": record_count,
            "head_seq": head_seq,
            "head_hash": head_hash,
            "key_id": key_id,
            "created_at": created_at,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hmac.new(secret_key, payload, hashlib.sha256).hexdigest()


class SignedAuditLedger:
    """Persisted append-only JSONL ledger with SHA-256 hash-chaining, HMAC-SHA256, and key rotation."""

    GENESIS_HASH = GENESIS_HASH

    def __init__(
        self,
        ledger_path: Path | str,
        key_ring: Mapping[str, bytes],
        active_key_id: str,
    ) -> None:
        if not key_ring:
            raise ValueError("key_ring must contain at least one signing key")
        for kid, secret in key_ring.items():
            if not kid.strip() or not isinstance(secret, (bytes, bytearray)) or len(secret) < 16:
                raise ValueError(f"Signing key {kid!r} must be bytes of length >= 16")
        if active_key_id not in key_ring:
            raise ValueError(f"active_key_id {active_key_id!r} not found in key_ring")

        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.key_ring: dict[str, bytes] = {k: bytes(v) for k, v in key_ring.items()}
        self.active_key_id: str = active_key_id
        self.total_redactions: int = 0
        self._records: list[AuditRecord] = self._load_from_disk()

    def _load_from_disk(self) -> list[AuditRecord]:
        if not self.ledger_path.is_file():
            return []
        loaded: list[AuditRecord] = []
        raw_lines = self.ledger_path.read_text(encoding="utf-8").splitlines()
        for line in raw_lines:
            if not line.strip():
                continue
            loaded.append(AuditRecord.model_validate_json(line))
        return loaded

    @property
    def records(self) -> list[AuditRecord]:
        """Return a shallow copy of loaded records (always re-read disk in verify_ledger)."""
        return list(self._records)

    def rotate_key(self, new_key_id: str, new_secret: bytes | None = None) -> str:
        """Rotate active signing key_id mid-ledger while retaining older keys for verification."""
        if not new_key_id.strip():
            raise ValueError("new_key_id must be non-empty")
        if new_secret is not None:
            if not isinstance(new_secret, (bytes, bytearray)) or len(new_secret) < 16:
                raise ValueError("new_secret must be bytes of length >= 16")
            self.key_ring[new_key_id] = bytes(new_secret)
        elif new_key_id not in self.key_ring:
            raise ValueError(f"Unknown key_id {new_key_id!r}; provide new_secret to register it")
        self.active_key_id = new_key_id
        return self.active_key_id

    def append(
        self,
        *,
        timestamp: str,
        acting_human_id: str,
        delegating_agent_id: str,
        tool_name: str,
        action: str,
        raw_summary: str,
        compliance_frameworks: Sequence[ComplianceFramework] = DEFAULT_FRAMEWORKS,
    ) -> AuditRecord:
        """Redact PII/secrets, chain SHA-256, sign with active HMAC-SHA256 key, and persist to JSONL."""
        if not acting_human_id.strip():
            raise ValueError("acting_human_id must be non-empty")
        if not delegating_agent_id.strip():
            raise ValueError("delegating_agent_id must be non-empty")
        if not tool_name.strip():
            raise ValueError("tool_name must be non-empty")
        if not action.strip():
            raise ValueError("action must be non-empty")

        clean_summary, summary_hits = redact_pdpl_pii_and_secrets(raw_summary)
        clean_action, action_hits = redact_pdpl_pii_and_secrets(action)
        self.total_redactions += summary_hits + action_hits

        seq = len(self._records) + 1
        prev_hash = self._records[-1].entry_hash if self._records else self.GENESIS_HASH
        frameworks_list = list(compliance_frameworks) or list(DEFAULT_FRAMEWORKS)

        canonical = _canonical_record_payload(
            seq=seq,
            timestamp=timestamp,
            acting_human_id=acting_human_id.strip(),
            delegating_agent_id=delegating_agent_id.strip(),
            tool_name=tool_name.strip(),
            action=clean_action.strip(),
            summary=clean_summary.strip() or "[EMPTY]",
            compliance_frameworks=frameworks_list,
            key_id=self.active_key_id,
            prev_hash=prev_hash,
        )
        entry_hash = _compute_entry_hash(canonical)
        signature = _compute_hmac_signature(self.key_ring[self.active_key_id], canonical, entry_hash)

        record = AuditRecord(
            seq=seq,
            timestamp=timestamp,
            acting_human_id=acting_human_id.strip(),
            delegating_agent_id=delegating_agent_id.strip(),
            tool_name=tool_name.strip(),
            action=clean_action.strip(),
            summary=clean_summary.strip() or "[EMPTY]",
            compliance_frameworks=frameworks_list,
            key_id=self.active_key_id,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            hmac_signature=signature,
        )

        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")
            fh.flush()

        self._records.append(record)
        return record

    def create_checkpoint(
        self,
        checkpoint_path: Path | str | None = None,
    ) -> LedgerCheckpoint:
        """Create an HMAC-signed checkpoint pinning current head_hash and record_count."""
        head_seq = self._records[-1].seq if self._records else 0
        head_hash = self._records[-1].entry_hash if self._records else self.GENESIS_HASH
        created_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        cp_hmac = _compute_checkpoint_hmac(
            self.key_ring[self.active_key_id],
            record_count=len(self._records),
            head_seq=head_seq,
            head_hash=head_hash,
            key_id=self.active_key_id,
            created_at=created_at,
        )
        cp = LedgerCheckpoint(
            record_count=len(self._records),
            head_seq=head_seq,
            head_hash=head_hash,
            key_id=self.active_key_id,
            created_at=created_at,
            checkpoint_hmac=cp_hmac,
        )
        if checkpoint_path is not None:
            dest = Path(checkpoint_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(
                json.dumps(cp.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return cp

    def verify_ledger(
        self,
        *,
        expected_min_count: int | None = None,
        checkpoint_head_hash: str | None = None,
        checkpoint: LedgerCheckpoint | None = None,
    ) -> VerificationResult:
        """Re-read JSONL from disk and verify SHA-256 chain, HMAC-SHA256 signatures, and tail integrity."""
        if not self.ledger_path.is_file():
            records_raw: list[str] = []
        else:
            records_raw = [
                line for line in self.ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()
            ]

        parsed: list[AuditRecord] = []
        expected_prev = self.GENESIS_HASH

        for idx, line in enumerate(records_raw, start=1):
            try:
                rec = AuditRecord.model_validate_json(line)
            except (ValidationError, ValueError) as exc:
                return VerificationResult(
                    valid=False,
                    verified_count=idx - 1,
                    head_hash=expected_prev,
                    failure_code="MALFORMED_RECORD",
                    failed_seq=idx,
                    message=f"Malformed JSONL audit record at line {idx}: {exc}",
                )

            if rec.seq != idx:
                return VerificationResult(
                    valid=False,
                    verified_count=idx - 1,
                    head_hash=expected_prev,
                    failure_code="SEQUENCE_GAP",
                    failed_seq=idx,
                    message=f"Sequence gap or mid-chain deletion at line {idx} (found seq={rec.seq})",
                )

            if rec.prev_hash != expected_prev:
                return VerificationResult(
                    valid=False,
                    verified_count=idx - 1,
                    head_hash=expected_prev,
                    failure_code="BROKEN_HASH_LINK",
                    failed_seq=rec.seq,
                    message=f"Broken prev_hash link at seq={rec.seq}",
                )

            canonical = _canonical_record_payload(
                seq=rec.seq,
                timestamp=rec.timestamp,
                acting_human_id=rec.acting_human_id,
                delegating_agent_id=rec.delegating_agent_id,
                tool_name=rec.tool_name,
                action=rec.action,
                summary=rec.summary,
                compliance_frameworks=rec.compliance_frameworks,
                key_id=rec.key_id,
                prev_hash=rec.prev_hash,
            )
            recomputed_hash = _compute_entry_hash(canonical)
            if not hmac.compare_digest(recomputed_hash, rec.entry_hash):
                return VerificationResult(
                    valid=False,
                    verified_count=idx - 1,
                    head_hash=expected_prev,
                    failure_code="HASH_MISMATCH",
                    failed_seq=rec.seq,
                    message=f"Tampered payload SHA-256 mismatch at seq={rec.seq}",
                )

            if rec.key_id not in self.key_ring:
                return VerificationResult(
                    valid=False,
                    verified_count=idx - 1,
                    head_hash=expected_prev,
                    failure_code="UNKNOWN_KEY_ID",
                    failed_seq=rec.seq,
                    message=f"Unknown or unverified signing key_id={rec.key_id!r} at seq={rec.seq}",
                )

            expected_mac = _compute_hmac_signature(
                self.key_ring[rec.key_id], canonical, rec.entry_hash
            )
            if not hmac.compare_digest(expected_mac, rec.hmac_signature):
                return VerificationResult(
                    valid=False,
                    verified_count=idx - 1,
                    head_hash=expected_prev,
                    failure_code="HMAC_MISMATCH",
                    failed_seq=rec.seq,
                    message=f"Forged or mismatched HMAC-SHA256 signature at seq={rec.seq}",
                )

            parsed.append(rec)
            expected_prev = rec.entry_hash

        # Verify detached signed checkpoint if provided
        if checkpoint is not None:
            if checkpoint.key_id not in self.key_ring:
                return VerificationResult(
                    valid=False,
                    verified_count=len(parsed),
                    head_hash=expected_prev,
                    failure_code="CHECKPOINT_HMAC_INVALID",
                    message=f"Unknown checkpoint key_id={checkpoint.key_id!r}",
                )
            expected_cp_mac = _compute_checkpoint_hmac(
                self.key_ring[checkpoint.key_id],
                record_count=checkpoint.record_count,
                head_seq=checkpoint.head_seq,
                head_hash=checkpoint.head_hash,
                key_id=checkpoint.key_id,
                created_at=checkpoint.created_at,
            )
            if not hmac.compare_digest(expected_cp_mac, checkpoint.checkpoint_hmac):
                return VerificationResult(
                    valid=False,
                    verified_count=len(parsed),
                    head_hash=expected_prev,
                    failure_code="CHECKPOINT_HMAC_INVALID",
                    message="Detached checkpoint HMAC-SHA256 signature is invalid",
                )
            if len(parsed) < checkpoint.record_count:
                return VerificationResult(
                    valid=False,
                    verified_count=len(parsed),
                    head_hash=expected_prev,
                    failure_code="TAIL_TRUNCATION_DETECTED",
                    message=(
                        f"Tail truncation detected: ledger has {len(parsed)} records, "
                        f"expected >= {checkpoint.record_count} per signed checkpoint"
                    ),
                )
            if checkpoint.record_count > 0:
                pinned_hash = parsed[checkpoint.record_count - 1].entry_hash
                if not hmac.compare_digest(pinned_hash, checkpoint.head_hash):
                    return VerificationResult(
                        valid=False,
                        verified_count=len(parsed),
                        head_hash=expected_prev,
                        failure_code="TAIL_TRUNCATION_DETECTED",
                        failed_seq=checkpoint.record_count,
                        message=(
                            f"Checkpoint head_hash mismatch at seq={checkpoint.record_count} "
                            "(history rewrite or truncation)"
                        ),
                    )

        if expected_min_count is not None and len(parsed) < expected_min_count:
            return VerificationResult(
                valid=False,
                verified_count=len(parsed),
                head_hash=expected_prev,
                failure_code="TAIL_TRUNCATION_DETECTED",
                message=(
                    f"Tail truncation detected: found {len(parsed)} records, "
                    f"expected at least {expected_min_count}"
                ),
            )

        if checkpoint_head_hash is not None:
            observed_hashes = {rec.entry_hash for rec in parsed}
            if checkpoint_head_hash not in observed_hashes:
                return VerificationResult(
                    valid=False,
                    verified_count=len(parsed),
                    head_hash=expected_prev,
                    failure_code="TAIL_TRUNCATION_DETECTED",
                    message=(
                        "Tail truncation or rewrite detected: pinned checkpoint_head_hash "
                        "is missing from persisted ledger"
                    ),
                )

        return VerificationResult(
            valid=True,
            verified_count=len(parsed),
            head_hash=expected_prev,
            failure_code="OK",
            message=f"Verified {len(parsed)} SHA-256 + HMAC-SHA256 signed audit records",
        )


# ---------------------------------------------------------------------------
# 4. End-to-End Deterministic Demonstration
# ---------------------------------------------------------------------------


def main() -> int:
    key_ring = {
        "k-2026-q1": b"sdc-riyadh-audit-signing-key-q1-32bytes!",
        "k-2026-q2": b"sdc-riyadh-audit-signing-key-q2-32bytes!",
    }

    with tempfile.TemporaryDirectory(prefix="sdc_s19_") as tmpdir:
        tmp = Path(tmpdir)
        ledger_path = tmp / "audit_ledger.jsonl"
        cp_path = tmp / "ledger_checkpoint.json"

        ledger = SignedAuditLedger(ledger_path, key_ring=key_ring, active_key_id="k-2026-q1")
        trace_hex = "a1b2c3d41098765432e5f6a7b8c9d0e1"
        ledger.append(
            timestamp="2026-12-20T09:00:00Z",
            acting_human_id="emp-1042",
            delegating_agent_id="agent-triage-v2",
            tool_name="read_customer_ticket",
            action="ticket_lookup",
            raw_summary=(
                f"Trace {trace_hex}: checked ticket for sara@company.sa "
                "phone +966551234567 NID 1055443322"
            ),
        )
        ledger.append(
            timestamp="2026-12-20T09:01:15Z",
            acting_human_id="hitl-mgr-07",
            delegating_agent_id="agent-billing-v2",
            tool_name="issue_refund",
            action="approve_refund",
            raw_summary="Approved 450 SAR refund to IBAN SA0380000000608010167519 for 0509876543",
        )

        # Rotate signing key mid-ledger
        ledger.rotate_key("k-2026-q2")
        ledger.append(
            timestamp="2026-12-20T09:02:30Z",
            acting_human_id="sec-ops-03",
            delegating_agent_id="agent-ops-v2",
            tool_name="rotate_webhook_token",
            action="credential_rotation",
            raw_summary="Rotated token sk-proj-AbCdEf1234567890 and ghp_1234567890abcdefghij",
        )
        checkpoint = ledger.create_checkpoint(cp_path)

        # Reload on a fresh instance and verify intact multi-key ledger
        reloaded = SignedAuditLedger(ledger_path, key_ring=key_ring, active_key_id="k-2026-q2")
        intact = reloaded.verify_ledger(checkpoint=checkpoint)
        assert intact.valid is True and intact.verified_count == 3

        raw_file = ledger_path.read_text(encoding="utf-8")
        assert trace_hex in raw_file
        for leak in ("sara@company.sa", "+966551234567", "1055443322", "SA0380000000608010167519", "sk-proj-", "ghp_"):
            assert leak not in raw_file

        # 1) Simulate mid-chain field tampering on copy
        tampered_path = tmp / "tampered.jsonl"
        lines = ledger_path.read_text(encoding="utf-8").splitlines()
        rec2 = json.loads(lines[1])
        rec2["summary"] = "Approved 45000 SAR refund for attacker"
        tampered_path.write_text("\n".join([lines[0], json.dumps(rec2), lines[2]]) + "\n", encoding="utf-8")
        res_tamper = SignedAuditLedger(tampered_path, key_ring, "k-2026-q2").verify_ledger()
        assert res_tamper.valid is False and res_tamper.failure_code == "HASH_MISMATCH"

        # 2) Simulate mid-chain line deletion on copy
        deleted_path = tmp / "deleted.jsonl"
        deleted_path.write_text("\n".join([lines[0], lines[2]]) + "\n", encoding="utf-8")
        res_delete = SignedAuditLedger(deleted_path, key_ring, "k-2026-q2").verify_ledger()
        assert res_delete.valid is False and res_delete.failure_code == "SEQUENCE_GAP"

        # 3) Simulate tail truncation checked against checkpoint head hash
        truncated_path = tmp / "truncated.jsonl"
        truncated_path.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")
        res_trunc = SignedAuditLedger(truncated_path, key_ring, "k-2026-q2").verify_ledger(
            checkpoint_head_hash=checkpoint.head_hash
        )
        assert res_trunc.valid is False and res_trunc.failure_code == "TAIL_TRUNCATION_DETECTED"

        mappings = build_default_compliance_mappings()
        print("Intact Multi-Key Ledger :", intact.valid, "|", intact.message)
        print("Mid-Chain Tampering     :", res_tamper.failure_code, "|", res_tamper.message)
        print("Mid-Chain Line Deletion :", res_delete.failure_code, "|", res_delete.message)
        print("Tail Truncation Check   :", res_trunc.failure_code, "|", res_trunc.message)
        print("Compliance Controls     :", [f"{m.control_id}:{m.framework}" for m in mappings])

    print("\nStation 19 checks passed: Persisted HMAC-SHA256 JSONL ledger, key rotation & PDPL redaction verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
