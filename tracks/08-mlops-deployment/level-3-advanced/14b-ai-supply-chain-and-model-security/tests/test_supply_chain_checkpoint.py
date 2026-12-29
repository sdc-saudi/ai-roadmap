"""Proof-of-Build checkpoint tests for Track 08 / Station 14b (AI Supply Chain & Model Security)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np


def test_source_never_calls_pickle_loads_or_load(sdc_t08_s14b_mod: Any) -> None:
    """Hard security invariant: examples/supply_chain_security.py NEVER invokes pickle.loads/load."""
    src_path = Path(sdc_t08_s14b_mod.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"loads", "load"}
            and isinstance(node.func.value, ast.Name)
        ):
            assert node.func.value.id != "pickle", "pickle.loads/load is strictly forbidden!"


def test_pickle_static_scanner_allows_benign_pure_data(sdc_t08_s14b_mod: Any) -> None:
    benign = sdc_t08_s14b_mod.build_benign_pickle_bytes()
    report = sdc_t08_s14b_mod.scan_pickle_bytes(benign)
    assert report.safe is True
    assert report.dangerous_opcodes == []
    assert report.blocked_callables == []
    assert report.opcode_count > 0


def test_pickle_static_scanner_catches_rce_opcodes_and_callables(sdc_t08_s14b_mod: Any) -> None:
    for variant, expected_callable in (
        ("os_system", "os.system"),
        ("subprocess_popen", "subprocess.Popen"),
        ("builtins_eval", "builtins.eval"),
    ):
        payload = sdc_t08_s14b_mod.build_malicious_rce_pickle_bytes(variant)
        report = sdc_t08_s14b_mod.scan_pickle_bytes(payload)
        assert report.safe is False
        assert expected_callable in report.blocked_callables
        assert "REDUCE" in report.dangerous_opcodes


def test_safetensors_save_o1_header_audit_and_roundtrip(
    sdc_t08_s14b_mod: Any, tmp_path: Path
) -> None:
    tensors = {
        "encoder.weight": np.arange(12, dtype=np.float32).reshape(3, 4),
        "encoder.bias": np.array([0.1, 0.2, 0.3], dtype=np.float32),
    }
    st_file = tmp_path / "weights.safetensors"
    header, loaded = sdc_t08_s14b_mod.save_and_audit_safetensors(
        st_file, tensors, metadata={"owner": "mlops-platform", "format": "np"}
    )
    assert header.executable_code_possible is False
    assert header.tensor_names == ["encoder.bias", "encoder.weight"]
    assert header.shapes["encoder.weight"] == [3, 4]
    assert header.dtypes["encoder.weight"] == "F32"
    assert header.metadata["owner"] == "mlops-platform"
    assert np.allclose(loaded["encoder.weight"], tensors["encoder.weight"])


def test_sbom_gate_blocks_critical_cve_and_unpinned_versions(sdc_t08_s14b_mod: Any) -> None:
    sbom = {
        "bomFormat": "CycloneDX",
        "components": [
            {"name": "torch", "version": ">=2.0"},
            {"name": "pydantic", "version": "2.11.4"},
        ],
    }
    trivy = {
        "Results": [
            {
                "Vulnerabilities": [
                    {"VulnerabilityID": "CVE-2026-9999", "Severity": "CRITICAL"},
                ]
            }
        ]
    }
    policy = sdc_t08_s14b_mod.SBOMPolicy(max_critical=0, max_high=1)
    report = sdc_t08_s14b_mod.evaluate_sbom_and_cve_gate(sbom, trivy, policy, clock=lambda: 1000.0)
    assert report.passed is False
    assert report.critical_count == 1
    assert report.unpinned_components == ["torch==>=2.0"]
    assert any("critical_cves_exceed_budget" in r for r in report.failure_reasons)
    assert any("unpinned_components" in r for r in report.failure_reasons)


def test_sbom_gate_honors_active_vex_waiver_and_rejects_expired_vex(sdc_t08_s14b_mod: Any) -> None:
    sbom = {
        "bomFormat": "CycloneDX",
        "components": [{"name": "urllib3", "version": "2.3.0"}],
    }
    trivy = {
        "Results": [
            {
                "Vulnerabilities": [
                    {"VulnerabilityID": "CVE-2026-1001", "Severity": "HIGH"},
                ]
            }
        ]
    }
    policy = sdc_t08_s14b_mod.SBOMPolicy(
        max_critical=0,
        max_high=0,
        vex_waivers=[
            sdc_t08_s14b_mod.VEXWaiver(
                cve_id="CVE-2026-1001",
                justification="not_reachable",
                expires_at_ts=2000.0,
            )
        ],
    )
    active_res = sdc_t08_s14b_mod.evaluate_sbom_and_cve_gate(sbom, trivy, policy, clock=lambda: 1500.0)
    assert active_res.passed is True
    assert active_res.waived_cves == ["CVE-2026-1001"]
    assert active_res.high_count == 0

    expired_res = sdc_t08_s14b_mod.evaluate_sbom_and_cve_gate(sbom, trivy, policy, clock=lambda: 2500.0)
    assert expired_res.passed is False
    assert expired_res.expired_vex_cves == ["CVE-2026-1001"]
    assert expired_res.high_count == 1


def test_provenance_verification_passes_valid_and_catches_1byte_tamper(
    sdc_t08_s14b_mod: Any, tmp_path: Path
) -> None:
    artifact = tmp_path / "model.safetensors"
    sdc_t08_s14b_mod.save_and_audit_safetensors(artifact, {"w": np.array([1.0, 2.0], dtype=np.float32)})
    key_ring = {"k-prod": "prod-cosign-secret"}
    trusted = {"https://github.com/slsa-framework/slsa-github-generator/.github/workflows/build.yml"}

    att, sig = sdc_t08_s14b_mod.sign_model_provenance(
        artifact,
        builder_id="https://github.com/slsa-framework/slsa-github-generator/.github/workflows/build.yml",
        source_repo="sdc-saudi/ml-credit-service",
        source_commit_sha="b" * 40,
        slsa_level=3,
        key_id="k-prod",
        signing_key="prod-cosign-secret",
    )
    ok = sdc_t08_s14b_mod.verify_model_provenance(
        artifact, att, sig, key_ring=key_ring, trusted_builders=trusted, required_slsa_level=2
    )
    assert ok.verified is True

    # Tamper with 1 byte on disk
    raw = bytearray(artifact.read_bytes())
    raw[-1] ^= 0x01
    artifact.write_bytes(bytes(raw))

    tampered = sdc_t08_s14b_mod.verify_model_provenance(
        artifact, att, sig, key_ring=key_ring, trusted_builders=trusted, required_slsa_level=2
    )
    assert tampered.verified is False
    assert tampered.reason == "artifact_digest_mismatch"


def test_provenance_rejects_untrusted_builder_bad_sig_and_low_slsa(
    sdc_t08_s14b_mod: Any, tmp_path: Path
) -> None:
    artifact = tmp_path / "model.safetensors"
    sdc_t08_s14b_mod.save_and_audit_safetensors(artifact, {"w": np.array([3.0], dtype=np.float32)})
    key_ring = {"k-prod": "prod-cosign-secret"}
    trusted = {"https://trusted.builder/slsa3"}

    att, sig = sdc_t08_s14b_mod.sign_model_provenance(
        artifact,
        builder_id="https://untrusted.laptop/manual",
        source_repo="sdc-saudi/ml-credit-service",
        source_commit_sha="c" * 40,
        slsa_level=1,
        key_id="k-prod",
        signing_key="prod-cosign-secret",
    )
    res_builder = sdc_t08_s14b_mod.verify_model_provenance(
        artifact, att, sig, key_ring=key_ring, trusted_builders=trusted
    )
    assert res_builder.verified is False
    assert res_builder.reason == "untrusted_builder_id"

    res_bad_sig = sdc_t08_s14b_mod.verify_model_provenance(
        artifact, att, "0" * 64, key_ring=key_ring, trusted_builders={"https://untrusted.laptop/manual"}
    )
    assert res_bad_sig.verified is False
    assert res_bad_sig.reason == "invalid_provenance_signature"

    res_low_slsa = sdc_t08_s14b_mod.verify_model_provenance(
        artifact, att, sig, key_ring=key_ring, trusted_builders={"https://untrusted.laptop/manual"}, required_slsa_level=3
    )
    assert res_low_slsa.verified is False
    assert res_low_slsa.reason == "insufficient_slsa_level"


def test_k8s_egress_network_policy_auditor_allows_scoped_and_blocks_wildcards(
    sdc_t08_s14b_mod: Any,
) -> None:
    safe_res = sdc_t08_s14b_mod.audit_k8s_egress_network_policy(sdc_t08_s14b_mod.SAMPLE_SAFE_NETPOL_YAML)
    assert safe_res.passed is True
    assert "10.20.0.0/16" in safe_res.allowed_cidrs

    unsafe_res = sdc_t08_s14b_mod.audit_k8s_egress_network_policy(sdc_t08_s14b_mod.SAMPLE_UNSAFE_NETPOL_YAML)
    assert unsafe_res.passed is False
    assert any("unrestricted_cidr_0.0.0.0/0" in v for v in unsafe_res.violations)

    empty_allow_all = """
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: allow-all-egress
spec:
  podSelector: {}
  policyTypes: [Egress]
  egress:
    - {}
"""
    empty_res = sdc_t08_s14b_mod.audit_k8s_egress_network_policy(empty_allow_all)
    assert empty_res.passed is False
    assert any("empty_allow_all_rule" in v for v in empty_res.violations)


def test_k8s_egress_auditor_rejects_ipv6_wildcard_and_missing_egress(sdc_t08_s14b_mod: Any) -> None:
    ipv6_open = """
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: ipv6-open
spec:
  podSelector: {}
  policyTypes: [Egress]
  egress:
    - to:
        - ipBlock:
            cidr: "::/0"
"""
    res = sdc_t08_s14b_mod.audit_k8s_egress_network_policy(ipv6_open)
    assert res.passed is False
    assert any("unrestricted_cidr_::/0" in v for v in res.violations)


def test_pickle_scanner_handles_corrupt_bytes_fail_closed(sdc_t08_s14b_mod: Any) -> None:
    report = sdc_t08_s14b_mod.scan_pickle_bytes(b"\xff\xfe\xfd_not_a_valid_pickle")
    assert report.safe is False
    assert report.error is not None


def test_run_supply_chain_lab_end_to_end(sdc_t08_s14b_lab_result: dict[str, Any]) -> None:
    assert sdc_t08_s14b_lab_result["benign_pickle_audit"].safe is True
    assert sdc_t08_s14b_lab_result["malicious_pickle_audit"].safe is False
    assert sdc_t08_s14b_lab_result["safetensors_roundtrip_match"] is True
    assert sdc_t08_s14b_lab_result["sbom_gate_pass"].passed is True
    assert sdc_t08_s14b_lab_result["provenance_ok"].verified is True
    assert sdc_t08_s14b_lab_result["netpol_safe"].passed is True
    assert sdc_t08_s14b_lab_result["netpol_unsafe"].passed is False
