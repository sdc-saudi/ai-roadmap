"""Proof-of-Build checkpoint tests for Track 08 / Station 14 (Secrets, PDPL Scrubbing, OIDC & Dual-Key Rotation)."""

from __future__ import annotations

import json
from typing import Any


def _sample_claims(mod: Any, now_ts: int, **overrides: Any) -> Any:
    base = {
        "iss": "https://token.actions.githubusercontent.com",
        "aud": "https://mlops-registry.internal",
        "sub": "repo:sdc-saudi/ml-credit-service:ref:refs/heads/main",
        "iat": now_ts - 10,
        "exp": now_ts + 300,
        "repository": "sdc-saudi/ml-credit-service",
        "ref": "refs/heads/main",
        "job_workflow_ref": "sdc-saudi/ml-credit-service/.github/workflows/deploy.yml@refs/heads/main",
    }
    base.update(overrides)
    return mod.OIDCClaims(**base)


def test_preserves_file_paths_uuids_and_otel_hex_trace_ids(sdc_t08_s14_mod: Any) -> None:
    """Zero Shannon-entropy mangling: paths, UUIDs, and 32-hex OTel trace IDs remain intact."""
    record = {
        "model_path": "/var/app/models/v1.onnx",
        "artifact_uri": "/srv/mlflow/artifacts/9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d/model.safetensors",
        "request_uuid": "550e8400-e29b-41d4-a716-446655440000",
        "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
        "hex_with_embedded_digits": "ab1234567890cd9876543210ef001122",
        "span_id": "00f067aa0ba902b7",
    }
    scrubbed, report = sdc_t08_s14_mod.scrub_telemetry(record)
    assert scrubbed == record
    assert report.total_redactions == 0


def test_recursive_scrubs_dicts_lists_tuples_and_embedded_json(sdc_t08_s14_mod: Any) -> None:
    """Recursively scrubs secrets across dicts, lists, tuples, and serialized JSON strings."""
    jwt_tok = sdc_t08_s14_mod.mint_oidc_jwt(_sample_claims(sdc_t08_s14_mod, 1_780_000_000), "issuer-secret")
    raw = {
        "headers": {"Authorization": f"Bearer {jwt_tok}", "X-Trace": "4bf92f3577b34da6a3ce929d0e0e4736"},
        "events": [
            ("gh_leak", "token=ghp_1234567890abcdefghijklmno"),
            ("gh_fine", "pat=github_pat_11AA22BB33CC44DD55EE66FF"),
            ("hf_leak", "hf=hf_abcdefghijklmnopqrstuvwxyz"),
            ("aws_leak", "key=AKIAIOSFODNN7EXAMPLE"),
            ("llm_leak", "openai=sk-proj-99887766554433221100 anthropic=sk-ant-api03-abcdef1234567890"),
        ],
        "nested_json": json.dumps(
            {
                "db": "postgresql://mlops:SuperSecret99@db.internal:5432/prod",
                "api_key": "raw-secret-in-sensitive-key",
                "safe_path": "/var/app/models/v1.onnx",
            }
        ),
    }
    scrubbed, report = sdc_t08_s14_mod.scrub_telemetry(raw)
    serialized = json.dumps(scrubbed)

    for leaked in (
        jwt_tok,
        "ghp_1234567890abcdefghijklmno",
        "github_pat_11AA22BB33CC44DD55EE66FF",
        "hf_abcdefghijklmnopqrstuvwxyz",
        "AKIAIOSFODNN7EXAMPLE",
        "sk-proj-99887766554433221100",
        "sk-ant-api03-abcdef1234567890",
        "SuperSecret99",
        "raw-secret-in-sensitive-key",
    ):
        assert leaked not in serialized

    assert scrubbed["headers"]["X-Trace"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    nested_out = json.loads(scrubbed["nested_json"])
    assert nested_out["safe_path"] == "/var/app/models/v1.onnx"
    assert nested_out["api_key"] == "[REDACTED_KEY_VALUE]"
    assert isinstance(scrubbed["events"][0], tuple)
    assert report.total_redactions >= 8


def test_saudi_pdpl_pii_scrubbing_and_hex_boundary_safety(sdc_t08_s14_mod: Any) -> None:
    """Scrubs Saudi phone (+966/05), National/Iqama ID, IBAN, and email while keeping hex IDs intact."""
    payload = {
        "msg": (
            "Customer +966501234567 / 0559876543 id=1098765432 iqama=2123456789 "
            "iban=SA0380000000608010167519 email=noura.dev@company.sa"
        ),
        "otel_trace": "1a10987654322123456789abcdef0123",
    }
    scrubbed, report = sdc_t08_s14_mod.scrub_telemetry(payload)
    msg = scrubbed["msg"]
    for pii in ("+966501234567", "0559876543", "1098765432", "2123456789", "SA0380000000608010167519", "noura.dev@company.sa"):
        assert pii not in msg
    assert "[REDACTED_SA_PHONE]" in msg
    assert "[REDACTED_SA_ID]" in msg
    assert "[REDACTED_SA_IBAN]" in msg
    assert "[REDACTED_EMAIL]" in msg
    assert scrubbed["otel_trace"] == "1a10987654322123456789abcdef0123"
    assert report.redactions_by_rule["saudi_phone"] == 2
    assert report.redactions_by_rule["saudi_national_id"] == 2
    assert report.redactions_by_rule["saudi_iban"] == 1
    assert report.redactions_by_rule["email_address"] == 1


def test_scan_for_secrets_supports_explicit_allowlist(sdc_t08_s14_mod: Any) -> None:
    """Explicit allowlist ignores documented placeholders while catching real leaked keys."""
    doc_placeholder = "sk-proj-exampleplaceholder0000"
    real_leak = "sk-proj-livekey99887766554433"
    text = f"docs={doc_placeholder}\nprod={real_leak}\n"
    findings = sdc_t08_s14_mod.scan_for_secrets(text, allowlist={doc_placeholder})
    assert len(findings) == 1
    assert findings[0].rule == "llm_api_key"
    assert findings[0].preview.startswith("sk-pro")


def test_oidc_accepts_valid_pinned_token(sdc_t08_s14_mod: Any) -> None:
    now = 1_780_000_000.0
    policy = sdc_t08_s14_mod.OIDCPolicy()
    tok = sdc_t08_s14_mod.mint_oidc_jwt(_sample_claims(sdc_t08_s14_mod, int(now)), "signing-secret")
    res = sdc_t08_s14_mod.verify_oidc_token(tok, "signing-secret", policy, clock=lambda: now)
    assert res.valid is True
    assert res.reason == "verified"
    assert res.claims is not None
    assert res.claims.repository == "sdc-saudi/ml-credit-service"


def test_oidc_rejects_expired_token_via_injectable_clock(sdc_t08_s14_mod: Any) -> None:
    now = 1_780_000_000.0
    policy = sdc_t08_s14_mod.OIDCPolicy(clock_skew_seconds=10)
    tok = sdc_t08_s14_mod.mint_oidc_jwt(
        _sample_claims(sdc_t08_s14_mod, int(now), exp=int(now) + 60),
        "signing-secret",
    )
    res_expired = sdc_t08_s14_mod.verify_oidc_token(tok, "signing-secret", policy, clock=lambda: now + 75.0)
    assert res_expired.valid is False
    assert res_expired.reason == "token_expired"


def test_oidc_rejects_wrong_audience_and_untrusted_issuer(sdc_t08_s14_mod: Any) -> None:
    now = 1_780_000_000.0
    policy = sdc_t08_s14_mod.OIDCPolicy()

    bad_aud = sdc_t08_s14_mod.mint_oidc_jwt(
        _sample_claims(sdc_t08_s14_mod, int(now), aud="https://wrong-audience.example"),
        "signing-secret",
    )
    res_aud = sdc_t08_s14_mod.verify_oidc_token(bad_aud, "signing-secret", policy, clock=lambda: now)
    assert res_aud.valid is False
    assert res_aud.reason == "wrong_audience"

    bad_iss = sdc_t08_s14_mod.mint_oidc_jwt(
        _sample_claims(sdc_t08_s14_mod, int(now), iss="https://evil-idp.example"),
        "signing-secret",
    )
    res_iss = sdc_t08_s14_mod.verify_oidc_token(bad_iss, "signing-secret", policy, clock=lambda: now)
    assert res_iss.valid is False
    assert res_iss.reason == "untrusted_issuer"


def test_oidc_rejects_unpinned_branch_fork_and_untrusted_workflow(sdc_t08_s14_mod: Any) -> None:
    now = 1_780_000_000.0
    policy = sdc_t08_s14_mod.OIDCPolicy()

    fork_tok = sdc_t08_s14_mod.mint_oidc_jwt(
        _sample_claims(sdc_t08_s14_mod, int(now), ref="refs/pull/99/merge"),
        "signing-secret",
    )
    res_fork = sdc_t08_s14_mod.verify_oidc_token(fork_tok, "signing-secret", policy, clock=lambda: now)
    assert res_fork.valid is False
    assert res_fork.reason == "unpinned_branch_or_fork"

    bad_wf = sdc_t08_s14_mod.mint_oidc_jwt(
        _sample_claims(
            sdc_t08_s14_mod,
            int(now),
            job_workflow_ref="sdc-saudi/ml-credit-service/.github/workflows/untrusted.yml@refs/heads/main",
        ),
        "signing-secret",
    )
    res_wf = sdc_t08_s14_mod.verify_oidc_token(bad_wf, "signing-secret", policy, clock=lambda: now)
    assert res_wf.valid is False
    assert res_wf.reason == "untrusted_workflow_ref"


def test_oidc_rejects_alg_none_and_tampered_signature(sdc_t08_s14_mod: Any) -> None:
    now = 1_780_000_000.0
    policy = sdc_t08_s14_mod.OIDCPolicy()
    none_tok = sdc_t08_s14_mod.mint_oidc_jwt(
        _sample_claims(sdc_t08_s14_mod, int(now)), "signing-secret", alg="none"
    )
    res_none = sdc_t08_s14_mod.verify_oidc_token(none_tok, "signing-secret", policy, clock=lambda: now)
    assert res_none.valid is False
    assert res_none.reason == "unsupported_or_none_alg"

    valid_tok = sdc_t08_s14_mod.mint_oidc_jwt(_sample_claims(sdc_t08_s14_mod, int(now)), "signing-secret")
    res_wrong_key = sdc_t08_s14_mod.verify_oidc_token(valid_tok, "wrong-secret", policy, clock=lambda: now)
    assert res_wrong_key.valid is False
    assert res_wrong_key.reason == "invalid_signature"


def test_dual_key_rotation_zero_downtime_window_and_expiry(sdc_t08_s14_mod: Any) -> None:
    t = [1_780_000_000.0]
    mgr = sdc_t08_s14_mod.DualKeySecretManager("k1", "secret-one", clock=lambda: t[0])

    assert mgr.verify("secret-one").matched_slot == "active"
    mgr.rotate("k2", "secret-two", grace_window_seconds=600.0)
    assert mgr.active_key_id == "k2"
    assert mgr.grace_key_id == "k1"

    # During grace window, BOTH active and grace keys succeed with distinct telemetry slots
    r_active = mgr.verify("secret-two")
    r_grace = mgr.verify("secret-one")
    assert r_active.accepted is True and r_active.matched_slot == "active"
    assert r_grace.accepted is True and r_grace.matched_slot == "grace"

    # After grace window elapses, old key is rejected while new key remains active
    t[0] += 601.0
    r_old_expired = mgr.verify("secret-one")
    assert r_old_expired.accepted is False
    assert r_old_expired.reason == "grace_window_expired"
    assert mgr.verify("secret-two").accepted is True

    audit = mgr.audit_status()
    assert audit.active_hits == 3
    assert audit.grace_hits == 1
    assert audit.rejected_hits == 1
    assert audit.grace_remaining_seconds == 0.0


def test_dual_key_immediate_compromise_revocation(sdc_t08_s14_mod: Any) -> None:
    t = [1_780_000_000.0]
    mgr = sdc_t08_s14_mod.DualKeySecretManager("k1", "secret-one", clock=lambda: t[0])
    mgr.rotate("k2", "secret-two", grace_window_seconds=3600.0)

    assert mgr.revoke_key("k1", reason="leaked_in_ci_log") is True
    assert mgr.verify("secret-one").accepted is False
    assert mgr.verify("secret-two").accepted is True

    assert mgr.revoke_key("k2", reason="incident_kill_switch") is True
    assert mgr.verify("secret-two").accepted is False
    audit = mgr.audit_status()
    assert audit.needs_rotation is True
    assert "k1:leaked_in_ci_log" in audit.revoked_keys
    assert "k2:incident_kill_switch" in audit.revoked_keys


def test_dual_key_age_policy_flags_rotation_needed(sdc_t08_s14_mod: Any) -> None:
    t = [1_780_000_000.0]
    mgr = sdc_t08_s14_mod.DualKeySecretManager(
        "k1", "secret-one", max_active_age_seconds=90 * 86400, clock=lambda: t[0]
    )
    assert mgr.audit_status().needs_rotation is False
    t[0] += 91 * 86400
    assert mgr.audit_status().needs_rotation is True


def test_run_security_lab_end_to_end(sdc_t08_s14_lab_result: dict[str, Any]) -> None:
    """Integrated lab verifies all 3 security subsystems cleanly without real sleeps."""
    assert sdc_t08_s14_lab_result["scrubbed_event"]["model_path"] == "/var/app/models/v1.onnx"
    assert sdc_t08_s14_lab_result["scrubbed_event"]["trace_id"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert sdc_t08_s14_lab_result["scrub_report"].total_redactions >= 8
    assert sdc_t08_s14_lab_result["oidc_valid"].valid is True
    assert sdc_t08_s14_lab_result["oidc_fork_rejected"].valid is False
    assert sdc_t08_s14_lab_result["verify_new"].matched_slot == "active"
    assert sdc_t08_s14_lab_result["verify_grace"].matched_slot == "grace"
    assert sdc_t08_s14_lab_result["verify_grace_expired"].accepted is False
    assert sdc_t08_s14_lab_result["verify_revoked"].accepted is False
