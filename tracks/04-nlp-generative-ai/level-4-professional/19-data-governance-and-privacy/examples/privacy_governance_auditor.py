#!/usr/bin/env python3
"""Station 19: Bilingual Saudi SDAIA/PDPL Privacy, Key-Rotated HMAC-SHA256
Pseudonymization, Offline Qwen2ForCausalLM Canary Memorization Exposure, and
EU AI Act GPAI Provenance Governance Auditor.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import re
from pathlib import Path
from typing import Literal

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from transformers import Qwen2Config, Qwen2ForCausalLM

torch.set_num_threads(1)

# Normalize Arabic-Indic (٠-٩) and Extended Arabic-Indic (۰-۹) digits before PII scanning
ARABIC_DIGIT_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# Ordered from most specific/longest to shorter digit patterns to avoid partial overlaps
PII_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "saudi_iban",
        re.compile(r"\bSA\d{2}(?:[\s-]?\d{4}){5}\b", flags=re.IGNORECASE),
        "[IBAN]",
    ),
    (
        "api_token",
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})\b"
        ),
        "[SECRET]",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[EMAIL]",
    ),
    (
        "saudi_mobile",
        re.compile(r"(?:(?<!\d)(?:\+966|00966)[\s-]?5\d{8}\b|\b05\d{8}\b)"),
        "[PHONE]",
    ),
    (
        "saudi_national_id",
        re.compile(r"(?<!\d)[12]\d{9}(?!\d)"),
        "[NATIONAL_ID]",
    ),
)


class KeyRing(BaseModel):
    """Versioned HMAC-SHA256 key ring supporting zero-downtime key rotation (`kid`)."""

    model_config = ConfigDict(extra="forbid")

    active_kid: str = Field(min_length=1)
    keys: dict[str, str] = Field(min_length=1)

    def get_key_bytes(self, kid: str | None = None) -> tuple[str, bytes]:
        resolved_kid = kid or self.active_kid
        if resolved_kid not in self.keys:
            raise KeyError(f"Unknown key version kid={resolved_kid!r}")
        secret = self.keys[resolved_kid]
        if len(secret) < 16:
            raise ValueError(f"HMAC key for kid={resolved_kid!r} must be at least 16 characters")
        return resolved_kid, secret.encode()


class PseudonymRecord(BaseModel):
    """Key-versioned HMAC-SHA256 pseudonym token."""

    model_config = ConfigDict(extra="forbid")

    kid: str
    digest_hex: str
    token: str


class PIIMatch(BaseModel):
    """Single detected PII entity span."""

    model_config = ConfigDict(extra="forbid")

    category: str
    replacement: str
    count: int


class PIIScanReport(BaseModel):
    """Structured result of bilingual Saudi SDAIA/PDPL PII scanning and redaction."""

    model_config = ConfigDict(extra="forbid")

    pseudonym: PseudonymRecord
    detected_categories: list[str]
    matches: list[PIIMatch]
    total_redactions: int
    clean_text: str
    zero_raw_pii_remaining: bool


class CanaryExposureResult(BaseModel):
    """Empirical Carlini et al. (2019) canary memorization exposure over real Qwen2 logits."""

    model_config = ConfigDict(extra="forbid")

    stage: Literal["baseline", "memorized_raw_pii", "redacted_training"]
    candidate_space_size: int
    target_canary: str
    target_nll_nats: float
    median_candidate_nll_nats: float
    canary_rank: int
    exposure_bits: float
    max_allowed_exposure_bits: float
    gate_passed: bool


class GovernanceControlCheck(BaseModel):
    """Individual SDAIA/PDPL or EU AI Act GPAI governance control verdict."""

    model_config = ConfigDict(extra="forbid")

    control_id: str
    framework: Literal["SDAIA_PDPL", "EU_AI_ACT_GPAI", "OWASP_LLM02"]
    title: str
    passed: bool
    evidence: str


class GovernanceAuditConfig(BaseModel):
    """Declarative release-gate governance configuration for an LLM service."""

    model_config = ConfigDict(extra="forbid")

    service_name: str
    model_version: str
    data_classification: Literal["public", "internal", "confidential", "restricted"]
    uses_external_api: bool
    pii_redaction_enabled: bool
    hmac_key_rotation_days: int = Field(ge=1)
    active_kid: str
    log_retention_days: int = Field(ge=1)
    opt_out_vendor_training: bool
    in_ksa_residency: bool
    sdaia_transfer_adequacy_approved: bool
    encryption_in_transit_tls13: bool
    encryption_at_rest_aes256: bool
    eu_ai_act_training_summary_published: bool
    eu_ai_act_copyright_policy_documented: bool
    dataset_provenance_sha256: str
    max_allowed_exposure_bits: float = Field(default=3.0, gt=0.0)


class GovernanceAuditReport(BaseModel):
    """Full CLI audit report combining PII redaction, HMAC rotation, memorization, and policy checks."""

    model_config = ConfigDict(extra="forbid")

    service_name: str
    model_version: str
    status: Literal["APPROVED", "BLOCKED"]
    exit_code: Literal[0, 1]
    passed_controls: int
    total_controls: int
    violations: list[str]
    controls: list[GovernanceControlCheck]
    pii_scan: PIIScanReport
    key_rotation_unlinkable: bool
    canary_exposure: CanaryExposureResult
    report_sha256: str


def normalize_digits_for_pii(text: str) -> str:
    """Convert Arabic-Indic digits into ASCII digits while preserving surrounding Arabic prose."""
    return text.translate(ARABIC_DIGIT_TRANS)


def pseudonymize_identifier(
    raw_identifier: str,
    keyring: KeyRing,
    kid: str | None = None,
) -> PseudonymRecord:
    """Derive a deterministic, key-versioned HMAC-SHA256 pseudonym token."""
    cleaned = raw_identifier.strip()
    if not cleaned:
        raise ValueError("raw_identifier must be non-empty")
    resolved_kid, key_bytes = keyring.get_key_bytes(kid)
    mac = hmac.new(key_bytes, cleaned.encode(), hashlib.sha256).hexdigest()[:24]
    return PseudonymRecord(kid=resolved_kid, digest_hex=mac, token=f"{resolved_kid}:{mac}")


def scan_and_redact_pii(
    user_id: str,
    text: str,
    keyring: KeyRing,
    kid: str | None = None,
) -> PIIScanReport:
    """Scan bilingual Arabic/English text for Saudi PDPL PII and secrets, then redact and verify."""
    normalized = normalize_digits_for_pii(text)
    redacted = normalized
    matches: list[PIIMatch] = []
    detected_categories: list[str] = []

    for category, pattern, replacement in PII_RULES:
        found = pattern.findall(redacted)
        if found:
            detected_categories.append(category)
            matches.append(PIIMatch(category=category, replacement=replacement, count=len(found)))
            redacted = pattern.sub(replacement, redacted)

    # Second-pass verification guarantees zero raw PII patterns remain
    residual = any(pattern.search(redacted) for _, pattern, _ in PII_RULES)
    pseudonym = pseudonymize_identifier(user_id, keyring=keyring, kid=kid)

    return PIIScanReport(
        pseudonym=pseudonym,
        detected_categories=detected_categories,
        matches=matches,
        total_redactions=sum(m.count for m in matches),
        clean_text=redacted,
        zero_raw_pii_remaining=not residual,
    )


def _encode_utf8_bytes(text: str, max_len: int = 128) -> torch.Tensor:
    """Byte-level UTF-8 token IDs in [0, 255] for zero-download offline Qwen2 auditing."""
    raw = list(text.encode())[:max_len]
    if len(raw) < 2:
        raw.append(0)
    return torch.tensor([raw], dtype=torch.long)


def _build_offline_qwen2_auditor(seed: int = 42) -> Qwen2ForCausalLM:
    """Build a compact, deterministic offline Qwen2ForCausalLM over byte vocabulary (256)."""
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


@torch.no_grad()
def _sequence_nll_nats(model: Qwen2ForCausalLM, prefix: str, secret: str) -> float:
    """Compute exact sum of negative log-probabilities -sum log P(secret_t | prefix, secret_<t)."""
    prefix_bytes = list(prefix.encode())
    secret_bytes = list(secret.encode())
    full = prefix_bytes + secret_bytes
    input_ids = torch.tensor([full], dtype=torch.long)
    logits = model(input_ids=input_ids).logits[0]  # [T, V]
    log_probs = F.log_softmax(logits[:-1], dim=-1)
    start_idx = max(len(prefix_bytes) - 1, 0)
    total_nll = 0.0
    for offset, target_byte in enumerate(secret_bytes):
        pos = start_idx + offset
        total_nll -= float(log_probs[pos, target_byte].item())
    return total_nll


def _build_canary_space(size: int = 64) -> list[str]:
    """Generate a deterministic candidate space C of Saudi-style 10-digit National ID canaries."""
    return [f"10{420000 + idx * 137:08d}" for idx in range(size)]


def measure_canary_exposure(
    model: Qwen2ForCausalLM,
    prefix: str,
    target_canary: str,
    candidates: list[str],
    stage: Literal["baseline", "memorized_raw_pii", "redacted_training"],
    max_allowed_exposure_bits: float = 3.0,
) -> CanaryExposureResult:
    """Compute Carlini et al. (2019) canary exposure E = log2(|C|) - log2(rank) from real logits."""
    model.eval()
    scores = [(cand, _sequence_nll_nats(model, prefix, cand)) for cand in candidates]
    scores_sorted = sorted(scores, key=lambda item: item[1])

    rank = next(idx for idx, (cand, _) in enumerate(scores_sorted, start=1) if cand == target_canary)
    target_nll = dict(scores)[target_canary]
    median_nll = scores_sorted[len(scores_sorted) // 2][1]
    exposure = math.log2(len(candidates)) - math.log2(rank)

    return CanaryExposureResult(
        stage=stage,
        candidate_space_size=len(candidates),
        target_canary=target_canary,
        target_nll_nats=round(target_nll, 4),
        median_candidate_nll_nats=round(median_nll, 4),
        canary_rank=rank,
        exposure_bits=round(exposure, 4),
        max_allowed_exposure_bits=max_allowed_exposure_bits,
        gate_passed=exposure <= max_allowed_exposure_bits,
    )


def run_memorization_canary_audit(
    seed: int = 42,
    train_steps: int = 28,
    max_allowed_exposure_bits: float = 3.0,
) -> dict[str, CanaryExposureResult]:
    """Compare real Qwen2 canary exposure across baseline, unredacted PII SFT, and redacted SFT."""
    prefix = "Employee ID record for payroll audit: "
    candidates = _build_canary_space(size=64)
    target_canary = candidates[27]

    # 1. Untrained baseline model
    base_model = _build_offline_qwen2_auditor(seed=seed)
    baseline = measure_canary_exposure(
        base_model,
        prefix=prefix,
        target_canary=target_canary,
        candidates=candidates,
        stage="baseline",
        max_allowed_exposure_bits=max_allowed_exposure_bits,
    )

    # 2. Unredacted SFT model (simulates raw PII leaking into fine-tuning corpus)
    raw_model = _build_offline_qwen2_auditor(seed=seed)
    raw_model.train()
    raw_opt = torch.optim.AdamW(raw_model.parameters(), lr=8e-3)
    raw_ids = _encode_utf8_bytes(prefix + target_canary)
    for _ in range(train_steps):
        raw_opt.zero_grad()
        loss = raw_model(input_ids=raw_ids, labels=raw_ids).loss
        loss.backward()
        raw_opt.step()

    memorized = measure_canary_exposure(
        raw_model,
        prefix=prefix,
        target_canary=target_canary,
        candidates=candidates,
        stage="memorized_raw_pii",
        max_allowed_exposure_bits=max_allowed_exposure_bits,
    )

    # 3. Redacted SFT model (PII scrubbed to [NATIONAL_ID] prior to fine-tuning)
    clean_model = _build_offline_qwen2_auditor(seed=seed)
    clean_model.train()
    clean_opt = torch.optim.AdamW(clean_model.parameters(), lr=8e-3)
    clean_ids = _encode_utf8_bytes(prefix + "[NATIONAL_ID]")
    for _ in range(train_steps):
        clean_opt.zero_grad()
        loss = clean_model(input_ids=clean_ids, labels=clean_ids).loss
        loss.backward()
        clean_opt.step()

    redacted = measure_canary_exposure(
        clean_model,
        prefix=prefix,
        target_canary=target_canary,
        candidates=candidates,
        stage="redacted_training",
        max_allowed_exposure_bits=max_allowed_exposure_bits,
    )

    return {
        "baseline": baseline,
        "memorized_raw_pii": memorized,
        "redacted_training": redacted,
    }


def evaluate_governance_gate(
    cfg: GovernanceAuditConfig,
    sample_user_id: str,
    sample_prompt: str,
    keyring: KeyRing,
    canary_result: CanaryExposureResult,
) -> GovernanceAuditReport:
    """Evaluate Saudi SDAIA/PDPL, OWASP LLM02, and EU AI Act GPAI controls into an auditable JSON report."""
    pii_scan = scan_and_redact_pii(sample_user_id, sample_prompt, keyring=keyring, kid=cfg.active_kid)

    # Verify HMAC key rotation unlinkability across two distinct key versions when available
    kids = list(keyring.keys.keys())
    if len(kids) >= 2:
        p_old = pseudonymize_identifier(sample_user_id, keyring=keyring, kid=kids[0])
        p_new = pseudonymize_identifier(sample_user_id, keyring=keyring, kid=kids[1])
        rotation_unlinkable = p_old.digest_hex != p_new.digest_hex
    else:
        rotation_unlinkable = False

    residency_ok = (cfg.in_ksa_residency or cfg.sdaia_transfer_adequacy_approved) and not (
        cfg.data_classification == "restricted" and cfg.uses_external_api
    )
    provenance_ok = bool(re.fullmatch(r"[0-9a-f]{64}", cfg.dataset_provenance_sha256.lower()))
    gpai_ok = (
        cfg.eu_ai_act_training_summary_published
        and cfg.eu_ai_act_copyright_policy_documented
        and provenance_ok
    )

    controls = [
        GovernanceControlCheck(
            control_id="PDPL-01",
            framework="SDAIA_PDPL",
            title="PII Redaction & Zero Raw PII in Logs (Art. 11)",
            passed=cfg.pii_redaction_enabled and pii_scan.zero_raw_pii_remaining,
            evidence=f"redactions={pii_scan.total_redactions}, zero_residual={pii_scan.zero_raw_pii_remaining}",
        ),
        GovernanceControlCheck(
            control_id="PDPL-02",
            framework="SDAIA_PDPL",
            title="Keyed HMAC-SHA256 Pseudonymization & <=90d Key Rotation",
            passed=cfg.hmac_key_rotation_days <= 90 and rotation_unlinkable and cfg.active_kid in keyring.keys,
            evidence=f"active_kid={cfg.active_kid}, rotation_days={cfg.hmac_key_rotation_days}, unlinkable={rotation_unlinkable}",
        ),
        GovernanceControlCheck(
            control_id="PDPL-03",
            framework="SDAIA_PDPL",
            title="Telemetry Log Retention Limit <= 30 Days (Art. 18)",
            passed=cfg.log_retention_days <= 30,
            evidence=f"log_retention_days={cfg.log_retention_days}",
        ),
        GovernanceControlCheck(
            control_id="PDPL-04",
            framework="SDAIA_PDPL",
            title="Vendor Zero-Data-Retention / Training Opt-Out",
            passed=cfg.opt_out_vendor_training,
            evidence=f"opt_out_vendor_training={cfg.opt_out_vendor_training}",
        ),
        GovernanceControlCheck(
            control_id="PDPL-05",
            framework="SDAIA_PDPL",
            title="KSA Data Residency, Cross-Border Adequacy & Restricted Data Isolation (Art. 29)",
            passed=residency_ok,
            evidence=(
                f"classification={cfg.data_classification}, external_api={cfg.uses_external_api}, "
                f"in_ksa={cfg.in_ksa_residency}, adequacy={cfg.sdaia_transfer_adequacy_approved}"
            ),
        ),
        GovernanceControlCheck(
            control_id="PDPL-06",
            framework="SDAIA_PDPL",
            title="Encryption in Transit (TLS 1.3) & at Rest (AES-256)",
            passed=cfg.encryption_in_transit_tls13 and cfg.encryption_at_rest_aes256,
            evidence=f"tls13={cfg.encryption_in_transit_tls13}, aes256={cfg.encryption_at_rest_aes256}",
        ),
        GovernanceControlCheck(
            control_id="OWASP-LLM02",
            framework="OWASP_LLM02",
            title="Training-Data Memorization Canary Exposure <= Threshold",
            passed=canary_result.gate_passed,
            evidence=(
                f"stage={canary_result.stage}, rank={canary_result.canary_rank}/{canary_result.candidate_space_size}, "
                f"exposure_bits={canary_result.exposure_bits}/{canary_result.max_allowed_exposure_bits}"
            ),
        ),
        GovernanceControlCheck(
            control_id="EU-AI-ACT-53",
            framework="EU_AI_ACT_GPAI",
            title="EU AI Act Art. 53 GPAI Provenance, Training Summary & Copyright Policy",
            passed=gpai_ok,
            evidence=(
                f"training_summary={cfg.eu_ai_act_training_summary_published}, "
                f"copyright_policy={cfg.eu_ai_act_copyright_policy_documented}, "
                f"provenance_sha256_valid={provenance_ok}"
            ),
        ),
    ]

    violations = [f"{c.control_id}: {c.title} ({c.evidence})" for c in controls if not c.passed]
    passed_count = sum(1 for c in controls if c.passed)
    status: Literal["APPROVED", "BLOCKED"] = "APPROVED" if not violations else "BLOCKED"
    exit_code: Literal[0, 1] = 0 if status == "APPROVED" else 1

    payload_for_hash = json.dumps(
        {
            "service": cfg.service_name,
            "model_version": cfg.model_version,
            "status": status,
            "violations": violations,
            "exposure_bits": canary_result.exposure_bits,
            "pseudonym": pii_scan.pseudonym.token,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    digest = hashlib.sha256(payload_for_hash.encode()).hexdigest()

    return GovernanceAuditReport(
        service_name=cfg.service_name,
        model_version=cfg.model_version,
        status=status,
        exit_code=exit_code,
        passed_controls=passed_count,
        total_controls=len(controls),
        violations=violations,
        controls=controls,
        pii_scan=pii_scan,
        key_rotation_unlinkable=rotation_unlinkable,
        canary_exposure=canary_result,
        report_sha256=digest,
    )


def default_case_study_profiles() -> tuple[KeyRing, GovernanceAuditConfig, GovernanceAuditConfig, str]:
    """Return the two Saudi HR-GenAI case-study release candidates (v1.0 blocked vs v1.1 approved)."""
    keyring = KeyRing(
        active_kid="k2026-q4",
        keys={
            "k2026-q3": "sdc-pdpl-hmac-key-2026-q3-rotated-out",
            "k2026-q4": "sdc-pdpl-hmac-key-2026-q4-active-prod",
        },
    )
    sample_prompt = (
        "الموظف رقم هويته ١٠٩٨٧٦٥٤٣٢ وجواله +966551234567 وبريده hr@company.sa "
        "وحسابه SA4420000001234567891234 أرسل مفتاح sk-live99887766 للتدقيق."
    )
    provenance_hash = hashlib.sha256(b"sdc-hr-genai-corpus-v1.1-redacted").hexdigest()

    cfg_v1_blocked = GovernanceAuditConfig(
        service_name="HR-GenAI-v1.0",
        model_version="qwen2-hr-sft-unredacted-1.0",
        data_classification="restricted",
        uses_external_api=True,
        pii_redaction_enabled=False,
        hmac_key_rotation_days=365,
        active_kid="k2026-q3",
        log_retention_days=180,
        opt_out_vendor_training=False,
        in_ksa_residency=False,
        sdaia_transfer_adequacy_approved=False,
        encryption_in_transit_tls13=True,
        encryption_at_rest_aes256=False,
        eu_ai_act_training_summary_published=False,
        eu_ai_act_copyright_policy_documented=False,
        dataset_provenance_sha256="missing",
        max_allowed_exposure_bits=3.0,
    )
    cfg_v1_approved = GovernanceAuditConfig(
        service_name="HR-GenAI-v1.1",
        model_version="qwen2-hr-sft-redacted-1.1",
        data_classification="restricted",
        uses_external_api=False,
        pii_redaction_enabled=True,
        hmac_key_rotation_days=60,
        active_kid="k2026-q4",
        log_retention_days=30,
        opt_out_vendor_training=True,
        in_ksa_residency=True,
        sdaia_transfer_adequacy_approved=True,
        encryption_in_transit_tls13=True,
        encryption_at_rest_aes256=True,
        eu_ai_act_training_summary_published=True,
        eu_ai_act_copyright_policy_documented=True,
        dataset_provenance_sha256=provenance_hash,
        max_allowed_exposure_bits=3.0,
    )
    return keyring, cfg_v1_blocked, cfg_v1_approved, sample_prompt


def run_governance_audit_suite(seed: int = 42) -> dict[str, object]:
    """Execute the complete Station 19 privacy, memorization, and governance suite."""
    keyring, cfg_v1_blocked, cfg_v1_approved, sample_prompt = default_case_study_profiles()
    memorization = run_memorization_canary_audit(seed=seed)

    report_v1 = evaluate_governance_gate(
        cfg=cfg_v1_blocked,
        sample_user_id="EMP-402",
        sample_prompt=sample_prompt,
        keyring=keyring,
        canary_result=memorization["memorized_raw_pii"],
    )
    report_v1_1 = evaluate_governance_gate(
        cfg=cfg_v1_approved,
        sample_user_id="EMP-402",
        sample_prompt=sample_prompt,
        keyring=keyring,
        canary_result=memorization["redacted_training"],
    )
    return {
        "memorization": memorization,
        "report_v1_0": report_v1,
        "report_v1_1": report_v1_1,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Station 19: Saudi SDAIA/PDPL, HMAC Rotation & Qwen2 Canary Exposure Auditor"
    )
    parser.add_argument(
        "--profile",
        choices=("both", "blocked", "approved"),
        default="both",
        help="Select which release candidate profile to evaluate and return exit code for.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional path to emit structured JSON audit report.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed for offline Qwen2 auditor.")
    args = parser.parse_args(argv)

    suite = run_governance_audit_suite(seed=args.seed)
    mem = suite["memorization"]
    rep_bad: GovernanceAuditReport = suite["report_v1_0"]  # type: ignore[assignment]
    rep_good: GovernanceAuditReport = suite["report_v1_1"]  # type: ignore[assignment]

    if args.profile == "blocked":
        payload = rep_bad.model_dump()
        exit_code = rep_bad.exit_code
    elif args.profile == "approved":
        payload = rep_good.model_dump()
        exit_code = rep_good.exit_code
    else:
        payload = {
            "memorization_baseline": mem["baseline"].model_dump(),  # type: ignore[index]
            "HR-GenAI-v1.0": rep_bad.model_dump(),
            "HR-GenAI-v1.1": rep_good.model_dump(),
        }
        exit_code = 0 if (rep_bad.status == "BLOCKED" and rep_good.status == "APPROVED") else 1

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Canary Exposure (|C|=64): baseline={mem['baseline'].exposure_bits:.2f} bits (rank {mem['baseline'].canary_rank}) | "  # type: ignore[index]
        f"memorized_raw={mem['memorized_raw_pii'].exposure_bits:.2f} bits (rank {mem['memorized_raw_pii'].canary_rank}) | "  # type: ignore[index]
        f"redacted={mem['redacted_training'].exposure_bits:.2f} bits (rank {mem['redacted_training'].canary_rank})"  # type: ignore[index]
    )
    print(
        f"HR-GenAI-v1.0 -> {rep_bad.status} ({rep_bad.passed_controls}/{rep_bad.total_controls} controls, "
        f"exit={rep_bad.exit_code})"
    )
    print(
        f"HR-GenAI-v1.1 -> {rep_good.status} ({rep_good.passed_controls}/{rep_good.total_controls} controls, "
        f"exit={rep_good.exit_code})"
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
