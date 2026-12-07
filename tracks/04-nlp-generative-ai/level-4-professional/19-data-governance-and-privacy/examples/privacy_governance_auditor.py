#!/usr/bin/env python3
"""Station 19 Example: PDPL Privacy, PII Redaction & LLM Data Governance Auditor."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

PII_RULES: list[tuple[str, str, str]] = [
    ("email", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[EMAIL]"),
    ("saudi_phone", r"(?:\+9665\d{8}|\b05\d{8}\b)", "[PHONE]"),
    ("saudi_id", r"\b[12]\d{9}\b", "[NATIONAL_ID]"),
    ("iban", r"\bSA\d{2}[A-Za-z0-9]{18,20}\b", "[IBAN]"),
    ("api_key", r"\bsk-[A-Za-z0-9_-]{8,}\b", "[SECRET]"),
]


def redact_and_pseudonymize(user_id: str, text: str) -> dict[str, object]:
    """Redact sensitive PII from prompt/log text and hash user_id deterministically."""
    redacted = text
    detected: list[str] = []
    for label, pattern, token in PII_RULES:
        if re.search(pattern, redacted):
            detected.append(label)
            redacted = re.sub(pattern, token, redacted)
    pseudo_id = hashlib.sha256(f"sdc-salt:{user_id}".encode("utf-8")).hexdigest()[:12]
    return {
        "user_hash": pseudo_id,
        "detected_pii": detected,
        "clean_text": redacted,
    }


@dataclass(frozen=True)
class GovernanceConfig:
    service_name: str
    log_pii_redacted: bool
    retention_days: int
    opt_out_model_training: bool
    encryption_at_rest: bool
    cross_border_approved: bool


def audit_governance_compliance(cfg: GovernanceConfig) -> dict[str, object]:
    """Evaluate LLM system data governance against PDPL-aligned release controls."""
    violations: list[str] = []
    if not cfg.log_pii_redacted:
        violations.append("Raw unredacted PII stored in telemetry logs")
    if cfg.retention_days > 30:
        violations.append(f"Log retention ({cfg.retention_days}d) exceeds 30-day policy")
    if not cfg.opt_out_model_training:
        violations.append("User prompts are not opted out of external vendor training")
    if not cfg.encryption_at_rest:
        violations.append("Missing encryption at rest for prompt/audit stores")
    if not cfg.cross_border_approved:
        violations.append("Unapproved cross-border transfer of personal data")

    return {
        "service": cfg.service_name,
        "status": "APPROVED" if not violations else "BLOCKED",
        "violation_count": len(violations),
        "violations": violations,
    }


def main() -> int:
    raw_prompt = (
        "الموظف رقم هويته 1098765432 وجواله 0551234567 وبريده hr@company.sa "
        "وحسابه SA4420000001234567891234 أرسل مفتاح sk-live99887766"
    )
    scrubbed = redact_and_pseudonymize("EMP-402", raw_prompt)
    print("Scrubbed Record:", scrubbed)

    bad_cfg = GovernanceConfig(
        service_name="HR-GenAI-v1.0",
        log_pii_redacted=False,
        retention_days=180,
        opt_out_model_training=False,
        encryption_at_rest=True,
        cross_border_approved=False,
    )
    good_cfg = GovernanceConfig(
        service_name="HR-GenAI-v1.1",
        log_pii_redacted=True,
        retention_days=30,
        opt_out_model_training=True,
        encryption_at_rest=True,
        cross_border_approved=True,
    )

    rep_bad = audit_governance_compliance(bad_cfg)
    rep_good = audit_governance_compliance(good_cfg)
    print("Audit v1.0:", rep_bad)
    print("Audit v1.1:", rep_good)

    assert len(scrubbed["detected_pii"]) == 5
    assert "1098765432" not in str(scrubbed["clean_text"])
    assert "EMP-402" not in str(scrubbed["user_hash"])
    assert rep_bad["status"] == "BLOCKED" and rep_bad["violation_count"] == 4
    assert rep_good["status"] == "APPROVED" and rep_good["violation_count"] == 0
    print("Station 19 privacy & governance checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
