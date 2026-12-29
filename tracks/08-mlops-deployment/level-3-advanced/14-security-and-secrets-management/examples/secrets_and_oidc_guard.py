#!/usr/bin/env python3
"""Station 14 Lab: Structure-Aware Log/PDPL Scrubbing, Keyless OIDC Verification & Dual-Key Rotation."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import time
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# 1. Structure-Aware Recursive Log & Saudi PDPL PII Scrubbing (NO Entropy Mangler)
# ---------------------------------------------------------------------------

SENSITIVE_KEY_NAMES: frozenset[str] = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "client_secret",
        "api_key",
        "apikey",
        "x-api-key",
        "access_token",
        "refresh_token",
        "id_token",
        "token",
        "authorization",
        "private_key",
        "signing_key",
        "webhook_secret",
    }
)

# Ordered so more specific patterns match before generic ones.
# Every pattern uses strict boundaries (?<![A-Za-z0-9_]) ... (?![A-Za-z0-9_])
# so file paths, UUIDs, and 32-hex OpenTelemetry trace IDs are NEVER corrupted.
REDACTION_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "bearer_jwt",
        re.compile(
            r"Bearer\s+eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
        ),
        "Bearer [REDACTED_JWT]",
    ),
    (
        "raw_jwt",
        re.compile(
            r"(?<![A-Za-z0-9_.-])eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_.-])"
        ),
        "[REDACTED_JWT]",
    ),
    (
        "db_uri_creds",
        re.compile(
            r"(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis)://[^:\s/@]+:[^@\s/]+@"
        ),
        "[REDACTED_DB_URI]@",
    ),
    (
        "llm_api_key",
        re.compile(
            r"(?<![A-Za-z0-9_])sk-(?:proj-|ant-api\d+-|ant-)?[A-Za-z0-9_-]{12,}(?![A-Za-z0-9_])"
        ),
        "[REDACTED_API_KEY]",
    ),
    (
        "github_pat",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})(?![A-Za-z0-9_])"
        ),
        "[REDACTED_GITHUB_TOKEN]",
    ),
    (
        "huggingface_token",
        re.compile(r"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{20,}(?![A-Za-z0-9_])"),
        "[REDACTED_HF_TOKEN]",
    ),
    (
        "aws_access_key",
        re.compile(r"(?<![A-Za-z0-9_])AKIA[0-9A-Z]{16}(?![A-Za-z0-9_])"),
        "[REDACTED_AWS_KEY]",
    ),
    (
        "saudi_iban",
        re.compile(r"(?<![A-Za-z0-9_])SA\d{2}[A-Z0-9]{20}(?![A-Za-z0-9_])"),
        "[REDACTED_SA_IBAN]",
    ),
    (
        "saudi_phone",
        re.compile(r"(?<![A-Za-z0-9_+])(?:\+966|00966|0)5\d{8}(?![A-Za-z0-9_])"),
        "[REDACTED_SA_PHONE]",
    ),
    (
        "saudi_national_id",
        re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])"),
        "[REDACTED_SA_ID]",
    ),
    (
        "email_address",
        re.compile(
            r"(?<![A-Za-z0-9_.+-])[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?![A-Za-z0-9_])"
        ),
        "[REDACTED_EMAIL]",
    ),
)


class SecretFinding(BaseModel):
    """Structured finding produced by static secret/PII scanning."""

    model_config = ConfigDict(extra="forbid")

    rule: str
    preview: str
    start: int
    end: int


class ScrubReport(BaseModel):
    """Summary of structure-aware telemetry scrubbing."""

    model_config = ConfigDict(extra="forbid")

    total_redactions: int = 0
    redactions_by_rule: dict[str, int] = Field(default_factory=dict)
    redacted_key_paths: list[str] = Field(default_factory=list)


def scan_for_secrets(
    text: str, *, allowlist: frozenset[str] | set[str] | None = None
) -> list[SecretFinding]:
    """Scan text using deterministic secret & Saudi PDPL patterns (zero Shannon entropy)."""
    ignored = allowlist or frozenset()
    findings: list[SecretFinding] = []
    occupied: list[tuple[int, int]] = []

    for rule_name, pattern, _ in REDACTION_RULES:
        for match in pattern.finditer(text):
            raw = match.group(0)
            if raw in ignored:
                continue
            s, e = match.span()
            if any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied):
                continue
            occupied.append((s, e))
            preview = (raw[:6] + "***") if len(raw) > 6 else "***"
            findings.append(SecretFinding(rule=rule_name, preview=preview, start=s, end=e))

    findings.sort(key=lambda item: item.start)
    return findings


def scrub_text(
    text: str,
    *,
    allowlist: frozenset[str] | set[str] | None = None,
    _counts: dict[str, int] | None = None,
) -> str:
    """Scrub secrets and Saudi PDPL PII from a string while preserving paths, UUIDs, and hex trace IDs."""
    ignored = allowlist or frozenset()
    cleaned = text
    for rule_name, pattern, replacement in REDACTION_RULES:

        def _replace(match: re.Match[str], r_name: str = rule_name, repl: str = replacement) -> str:
            val = match.group(0)
            if val in ignored:
                return val
            if _counts is not None:
                _counts[r_name] = _counts.get(r_name, 0) + 1
            return repl

        cleaned = pattern.sub(_replace, cleaned)
    return cleaned


def _maybe_parse_json_container(value: str) -> Any | None:
    stripped = value.strip()
    if len(stripped) < 2:
        return None
    if not (
        (stripped.startswith("{") and stripped.endswith("}"))
        or (stripped.startswith("[") and stripped.endswith("]"))
    ):
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, (dict, list)) else None


def scrub_telemetry(
    record: Any,
    *,
    allowlist: frozenset[str] | set[str] | None = None,
) -> tuple[Any, ScrubReport]:
    """Recursively scrub dicts, lists, tuples, and embedded JSON strings without mangling safe IDs."""
    counts: dict[str, int] = {}
    key_paths: list[str] = []

    def _walk(node: Any, path: str) -> Any:
        if isinstance(node, dict):
            out: dict[str, Any] = {}
            for k, v in node.items():
                key_str = str(k)
                child_path = f"{path}.{key_str}" if path else key_str
                if key_str.lower() in SENSITIVE_KEY_NAMES:
                    out[key_str] = "[REDACTED_KEY_VALUE]"
                    counts["sensitive_key"] = counts.get("sensitive_key", 0) + 1
                    key_paths.append(child_path)
                else:
                    out[key_str] = _walk(v, child_path)
            return out
        if isinstance(node, list):
            return [_walk(item, f"{path}[{idx}]") for idx, item in enumerate(node)]
        if isinstance(node, tuple):
            return tuple(_walk(item, f"{path}[{idx}]") for idx, item in enumerate(node))
        if isinstance(node, str):
            embedded = _maybe_parse_json_container(node)
            if embedded is not None:
                scrubbed_embedded = _walk(embedded, f"{path}<json>")
                return json.dumps(scrubbed_embedded, ensure_ascii=False, separators=(",", ":"))
            return scrub_text(node, allowlist=allowlist, _counts=counts)
        return node

    sanitized = _walk(record, "")
    report = ScrubReport(
        total_redactions=sum(counts.values()),
        redactions_by_rule=counts,
        redacted_key_paths=key_paths,
    )
    return sanitized, report


# ---------------------------------------------------------------------------
# 2. Keyless OIDC / Workload Identity Token Claim Verification (HMAC-SHA256 JWT)
# ---------------------------------------------------------------------------


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


class OIDCClaims(BaseModel):
    """GitHub Actions / Cloud Workload Identity OIDC token claims."""

    model_config = ConfigDict(extra="allow")

    iss: str
    aud: str
    sub: str
    exp: int
    iat: int
    nbf: int | None = None
    repository: str
    ref: str
    job_workflow_ref: str
    actor: str = "github-actions[bot]"


class OIDCPolicy(BaseModel):
    """Zero-trust workload identity trust policy."""

    model_config = ConfigDict(extra="forbid")

    trusted_issuers: tuple[str, ...] = ("https://token.actions.githubusercontent.com",)
    expected_audience: str = "https://mlops-registry.internal"
    allowed_repositories: tuple[str, ...] = ("sdc-saudi/ml-credit-service",)
    allowed_refs: tuple[str, ...] = ("refs/heads/main",)
    allowed_workflow_prefixes: tuple[str, ...] = (
        "sdc-saudi/ml-credit-service/.github/workflows/deploy.yml@",
    )
    clock_skew_seconds: int = Field(default=30, ge=0, le=300)


class OIDCVerificationResult(BaseModel):
    """Result of cryptographic & policy verification for an OIDC JWT."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    reason: str
    checked_at: float
    claims: OIDCClaims | None = None


def mint_oidc_jwt(
    claims: OIDCClaims | dict[str, Any],
    signing_secret: str,
    *,
    alg: str = "HS256",
    kid: str = "oidc-k1",
) -> str:
    """Mint a compact JWT-format OIDC token signed with HMAC-SHA256 for lab/test use."""
    payload_dict = claims.model_dump(exclude_none=True) if isinstance(claims, OIDCClaims) else dict(claims)
    header_b64 = _b64url_encode(
        json.dumps({"alg": alg, "typ": "JWT", "kid": kid}, separators=(",", ":")).encode("utf-8")
    )
    payload_b64 = _b64url_encode(
        json.dumps(payload_dict, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    if alg == "HS256":
        sig = hmac.new(signing_secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
        sig_b64 = _b64url_encode(sig)
    else:
        sig_b64 = ""
    return f"{header_b64}.{payload_b64}.{sig_b64}"


def verify_oidc_token(
    token: str,
    signing_secret: str,
    policy: OIDCPolicy,
    *,
    clock: Callable[[], float] | None = None,
) -> OIDCVerificationResult:
    """Verify JWT signature, expiry, issuer, audience, repository, branch ref, and workflow pinning."""
    now = float(clock() if clock is not None else time.time())
    parts = token.split(".")
    if len(parts) != 3:
        return OIDCVerificationResult(valid=False, reason="malformed_jwt_segments", checked_at=now)

    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        provided_sig = _b64url_decode(sig_b64)
    except Exception:
        return OIDCVerificationResult(valid=False, reason="invalid_base64_or_json", checked_at=now)

    if not isinstance(header, dict) or header.get("alg") != "HS256":
        return OIDCVerificationResult(valid=False, reason="unsupported_or_none_alg", checked_at=now)

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(signing_secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(provided_sig, expected_sig):
        return OIDCVerificationResult(valid=False, reason="invalid_signature", checked_at=now)

    try:
        claims = OIDCClaims.model_validate(payload)
    except Exception as exc:
        return OIDCVerificationResult(valid=False, reason=f"invalid_claims:{exc}", checked_at=now)

    if claims.exp + policy.clock_skew_seconds < now:
        return OIDCVerificationResult(valid=False, reason="token_expired", checked_at=now, claims=claims)
    if claims.nbf is not None and claims.nbf - policy.clock_skew_seconds > now:
        return OIDCVerificationResult(valid=False, reason="token_not_yet_valid", checked_at=now, claims=claims)
    if claims.iss not in policy.trusted_issuers:
        return OIDCVerificationResult(valid=False, reason="untrusted_issuer", checked_at=now, claims=claims)
    if claims.aud != policy.expected_audience:
        return OIDCVerificationResult(valid=False, reason="wrong_audience", checked_at=now, claims=claims)
    if claims.repository not in policy.allowed_repositories:
        return OIDCVerificationResult(valid=False, reason="unauthorized_repository", checked_at=now, claims=claims)
    if claims.ref not in policy.allowed_refs:
        return OIDCVerificationResult(valid=False, reason="unpinned_branch_or_fork", checked_at=now, claims=claims)
    if not any(claims.job_workflow_ref.startswith(pfx) for pfx in policy.allowed_workflow_prefixes):
        return OIDCVerificationResult(valid=False, reason="untrusted_workflow_ref", checked_at=now, claims=claims)

    return OIDCVerificationResult(valid=True, reason="verified", checked_at=now, claims=claims)


# ---------------------------------------------------------------------------
# 3. Zero-Downtime Dual-Key Secret Rotation Manager
# ---------------------------------------------------------------------------


class SecretKeyVersion(BaseModel):
    """Metadata and value for a single versioned secret key."""

    model_config = ConfigDict(extra="forbid")

    key_id: str
    secret_value: str
    created_at: float
    expires_at: float | None = None


class KeyVerificationResult(BaseModel):
    """Outcome of verifying a credential against active + grace dual keys."""

    model_config = ConfigDict(extra="forbid")

    accepted: bool
    matched_key_id: str | None = None
    matched_slot: Literal["active", "grace", "none"] = "none"
    reason: str


class RotationAuditReport(BaseModel):
    """Operational telemetry for zero-downtime secret rotation."""

    model_config = ConfigDict(extra="forbid")

    active_key_id: str | None
    grace_key_id: str | None
    active_age_seconds: float | None
    grace_remaining_seconds: float | None
    needs_rotation: bool
    active_hits: int
    grace_hits: int
    rejected_hits: int
    revoked_keys: list[str]


class DualKeySecretManager:
    """Zero-downtime secret rotation supporting simultaneous active + grace keys and instant revocation."""

    def __init__(
        self,
        initial_key_id: str,
        initial_secret: str,
        *,
        max_active_age_seconds: float = 90 * 86400,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._clock: Callable[[], float] = clock or time.time
        self.max_active_age_seconds = max_active_age_seconds
        now = float(self._clock())
        self._active: SecretKeyVersion | None = SecretKeyVersion(
            key_id=initial_key_id, secret_value=initial_secret, created_at=now
        )
        self._grace: SecretKeyVersion | None = None
        self._revoked_keys: list[str] = []
        self._active_hits = 0
        self._grace_hits = 0
        self._rejected_hits = 0

    @property
    def active_key_id(self) -> str | None:
        return self._active.key_id if self._active else None

    @property
    def grace_key_id(self) -> str | None:
        return self._grace.key_id if self._grace else None

    def rotate(
        self,
        new_key_id: str,
        new_secret: str,
        *,
        grace_window_seconds: float = 3600.0,
    ) -> RotationAuditReport:
        """Promote a new active key while keeping the previous active key valid during the grace window."""
        if not new_key_id or not new_secret:
            raise ValueError("new_key_id and new_secret must be non-empty")
        if self._active is not None and new_key_id == self._active.key_id:
            raise ValueError(f"new_key_id {new_key_id!r} collides with current active key")
        now = float(self._clock())
        if self._active is not None and grace_window_seconds > 0:
            self._grace = SecretKeyVersion(
                key_id=self._active.key_id,
                secret_value=self._active.secret_value,
                created_at=self._active.created_at,
                expires_at=now + grace_window_seconds,
            )
        else:
            self._grace = None
        self._active = SecretKeyVersion(
            key_id=new_key_id,
            secret_value=new_secret,
            created_at=now,
        )
        return self.audit_status()

    def revoke_key(self, key_id: str, reason: str = "compromised") -> bool:
        """Immediately revoke an active or grace key on suspected compromise."""
        revoked = False
        if self._active is not None and self._active.key_id == key_id:
            self._active = None
            revoked = True
        if self._grace is not None and self._grace.key_id == key_id:
            self._grace = None
            revoked = True
        if revoked:
            self._revoked_keys.append(f"{key_id}:{reason}")
        return revoked

    def verify(self, candidate_secret: str) -> KeyVerificationResult:
        """Constant-time verification against active key and unexpired grace key."""
        now = float(self._clock())
        if self._active is not None and hmac.compare_digest(
            candidate_secret.encode("utf-8"), self._active.secret_value.encode("utf-8")
        ):
            self._active_hits += 1
            return KeyVerificationResult(
                accepted=True,
                matched_key_id=self._active.key_id,
                matched_slot="active",
                reason="matched_active_key",
            )

        if self._grace is not None:
            grace_expired = self._grace.expires_at is not None and now > self._grace.expires_at
            if hmac.compare_digest(
                candidate_secret.encode("utf-8"), self._grace.secret_value.encode("utf-8")
            ):
                if grace_expired:
                    self._rejected_hits += 1
                    return KeyVerificationResult(
                        accepted=False,
                        matched_key_id=self._grace.key_id,
                        matched_slot="none",
                        reason="grace_window_expired",
                    )
                self._grace_hits += 1
                return KeyVerificationResult(
                    accepted=True,
                    matched_key_id=self._grace.key_id,
                    matched_slot="grace",
                    reason="matched_grace_key",
                )

        self._rejected_hits += 1
        return KeyVerificationResult(
            accepted=False,
            matched_key_id=None,
            matched_slot="none",
            reason="invalid_or_revoked_key",
        )

    def audit_status(self) -> RotationAuditReport:
        now = float(self._clock())
        active_age = (now - self._active.created_at) if self._active is not None else None
        grace_rem: float | None = None
        if self._grace is not None and self._grace.expires_at is not None:
            grace_rem = max(0.0, self._grace.expires_at - now)
        needs_rot = (active_age is None) or (active_age > self.max_active_age_seconds)
        return RotationAuditReport(
            active_key_id=self.active_key_id,
            grace_key_id=self.grace_key_id,
            active_age_seconds=active_age,
            grace_remaining_seconds=grace_rem,
            needs_rotation=needs_rot,
            active_hits=self._active_hits,
            grace_hits=self._grace_hits,
            rejected_hits=self._rejected_hits,
            revoked_keys=list(self._revoked_keys),
        )


# ---------------------------------------------------------------------------
# Integrated Lab Runner
# ---------------------------------------------------------------------------


def run_security_lab() -> dict[str, Any]:
    """Execute all three security controls deterministically without real sleeps."""
    now_ts = 1_780_000_000.0
    virtual_now = [now_ts]
    clock = lambda: virtual_now[0]  # noqa: E731

    # 1. Structure-aware recursive telemetry + Saudi PDPL scrubbing
    sample_jwt = mint_oidc_jwt(
        OIDCClaims(
            iss="https://token.actions.githubusercontent.com",
            aud="https://mlops-registry.internal",
            sub="repo:sdc-saudi/ml-credit-service:ref:refs/heads/main",
            iat=int(now_ts) - 10,
            exp=int(now_ts) + 300,
            repository="sdc-saudi/ml-credit-service",
            ref="refs/heads/main",
            job_workflow_ref="sdc-saudi/ml-credit-service/.github/workflows/deploy.yml@refs/heads/main",
        ),
        signing_secret="oidc-issuer-shared-signing-key",
    )

    raw_event = {
        "service": "credit-scorer",
        "model_path": "/var/app/models/v1.onnx",
        "request_uuid": "550e8400-e29b-41d4-a716-446655440000",
        "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
        "span_id": "00f067aa0ba902b7",
        "headers": {
            "Authorization": f"Bearer {sample_jwt}",
            "X-Request-Origin": "gateway-riyadh-1",
        },
        "nested_payload": json.dumps(
            {
                "customer_phone": "+966501234567",
                "national_id": "1098765432",
                "iban": "SA0380000000608010167519",
                "email": "analyst@company.sa",
                "upstream_err": "ghp_1234567890abcdefghijklmno failed on hf_abcdefghijklmnopqrstuvwxyz",
            }
        ),
        "notes": ("openai=sk-proj-99887766554433221100", "aws=AKIAIOSFODNN7EXAMPLE"),
    }
    scrubbed_event, scrub_report = scrub_telemetry(raw_event)

    # 2. Keyless OIDC token verification (valid vs expired vs fork PR)
    policy = OIDCPolicy()
    oidc_valid = verify_oidc_token(sample_jwt, "oidc-issuer-shared-signing-key", policy, clock=clock)

    fork_jwt = mint_oidc_jwt(
        OIDCClaims(
            iss="https://token.actions.githubusercontent.com",
            aud="https://mlops-registry.internal",
            sub="repo:sdc-saudi/ml-credit-service:pull_request",
            iat=int(now_ts) - 10,
            exp=int(now_ts) + 300,
            repository="sdc-saudi/ml-credit-service",
            ref="refs/pull/42/merge",
            job_workflow_ref="sdc-saudi/ml-credit-service/.github/workflows/deploy.yml@refs/pull/42/merge",
        ),
        signing_secret="oidc-issuer-shared-signing-key",
    )
    oidc_fork_rejected = verify_oidc_token(fork_jwt, "oidc-issuer-shared-signing-key", policy, clock=clock)

    # 3. Zero-downtime dual-key rotation + compromise revocation
    mgr = DualKeySecretManager("key-2026-q1", "secret-v1-alpha", clock=clock)
    mgr.rotate("key-2026-q2", "secret-v2-beta", grace_window_seconds=1800.0)
    verify_new = mgr.verify("secret-v2-beta")
    verify_grace = mgr.verify("secret-v1-alpha")
    virtual_now[0] += 1801.0
    verify_grace_expired = mgr.verify("secret-v1-alpha")
    mgr.revoke_key("key-2026-q2", reason="suspected_leak")
    verify_revoked = mgr.verify("secret-v2-beta")
    rotation_audit = mgr.audit_status()

    return {
        "scrubbed_event": scrubbed_event,
        "scrub_report": scrub_report,
        "oidc_valid": oidc_valid,
        "oidc_fork_rejected": oidc_fork_rejected,
        "verify_new": verify_new,
        "verify_grace": verify_grace,
        "verify_grace_expired": verify_grace_expired,
        "verify_revoked": verify_revoked,
        "rotation_audit": rotation_audit,
    }


def main() -> int:
    result = run_security_lab()
    scrubbed = result["scrubbed_event"]
    report: ScrubReport = result["scrub_report"]
    print("Scrub Report:", report.model_dump())
    print("Preserved Safe IDs:", scrubbed["model_path"], scrubbed["request_uuid"], scrubbed["trace_id"])
    print("OIDC Valid:", result["oidc_valid"].valid, "| Fork Rejected:", result["oidc_fork_rejected"].reason)
    print("Dual-Key Audit:", result["rotation_audit"].model_dump())

    assert scrubbed["model_path"] == "/var/app/models/v1.onnx"
    assert scrubbed["request_uuid"] == "550e8400-e29b-41d4-a716-446655440000"
    assert scrubbed["trace_id"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert result["oidc_valid"].valid is True
    assert result["oidc_fork_rejected"].valid is False
    assert result["verify_new"].matched_slot == "active"
    assert result["verify_grace"].matched_slot == "grace"
    assert result["verify_grace_expired"].accepted is False
    assert result["verify_revoked"].accepted is False
    print("Station 14 security, OIDC & dual-key rotation lab checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
