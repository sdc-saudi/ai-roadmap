#!/usr/bin/env python3
"""Station 14b Lab: Static Pickle Opcode Scanner vs Safetensors, CycloneDX/Trivy SBOM Gate, SLSA Provenance & K8s Egress Audit."""

from __future__ import annotations

import hashlib
import hmac
import json
import pickle
import pickletools
import re
import struct
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field
from safetensors.numpy import load_file as safetensors_load_file
from safetensors.numpy import save_file as safetensors_save_file

# ---------------------------------------------------------------------------
# 1. Static Pickle Opcode Scanner (ZERO pickle.loads on untrusted bytes!) vs Safetensors
# ---------------------------------------------------------------------------

DANGEROUS_PICKLE_OPCODES: frozenset[str] = frozenset(
    {
        "GLOBAL",
        "STACK_GLOBAL",
        "REDUCE",
        "BUILD",
        "INST",
        "OBJ",
        "NEWOBJ",
        "NEWOBJ_EX",
        "EXT1",
        "EXT2",
        "EXT4",
    }
)

DANGEROUS_CALLABLES: frozenset[str] = frozenset(
    {
        "os.system",
        "posix.system",
        "nt.system",
        "subprocess.Popen",
        "subprocess.run",
        "subprocess.check_output",
        "builtins.eval",
        "builtins.exec",
        "builtins.__import__",
        "importlib.import_module",
    }
)


class PickleAuditReport(BaseModel):
    """Static security audit of a raw pickle stream without ever deserializing it."""

    model_config = ConfigDict(extra="forbid")

    safe: bool
    opcode_count: int
    dangerous_opcodes: list[str]
    imported_callables: list[str]
    blocked_callables: list[str]
    error: str | None = None


class SafetensorsHeaderAudit(BaseModel):
    """O(1) JSON header audit of a .safetensors artifact without loading tensor payloads."""

    model_config = ConfigDict(extra="forbid")

    header_byte_length: int
    tensor_names: list[str]
    dtypes: dict[str, str]
    shapes: dict[str, list[int]]
    metadata: dict[str, str]
    executable_code_possible: bool = False


def build_benign_pickle_bytes() -> bytes:
    """Create a benign pure-data pickle stream (numbers/lists/dicts only)."""
    return pickle.dumps({"model_name": "credit-linear-v1", "bias": [0.15, -0.42]}, protocol=4)


def build_malicious_rce_pickle_bytes(variant: str = "os_system") -> bytes:
    """Assemble raw pickle bytecode streams for static-scanner testing (NEVER executed)."""
    if variant == "os_system":
        # Protocol 4: SHORT_BINUNICODE 'os', SHORT_BINUNICODE 'system', STACK_GLOBAL,
        # SHORT_BINUNICODE 'id', TUPLE1, REDUCE, STOP
        return b"\x80\x04\x8c\x02os\x8c\x06system\x93\x8c\x02id\x85R."
    if variant == "subprocess_popen":
        # Protocol 0 GLOBAL 'subprocess Popen' + REDUCE
        return b"csubprocess\nPopen\n(S'whoami'\ntR."
    if variant == "builtins_eval":
        return b"\x80\x04\x8c\x08builtins\x8c\x04eval\x93\x8c\x031+1\x85R."
    raise ValueError(f"Unknown malicious pickle variant: {variant}")


def scan_pickle_bytes(raw_bytes: bytes) -> PickleAuditReport:
    """Statically inspect pickle opcodes via pickletools.genops (NEVER calls pickle.loads)."""
    dangerous_found: list[str] = []
    imported: list[str] = []
    blocked: list[str] = []
    string_stack: list[str] = []
    op_count = 0

    try:
        for opcode, arg, _pos in pickletools.genops(raw_bytes):
            op_count += 1
            name = opcode.name
            if (
                name in {"SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "STRING", "BINSTRING", "SHORT_BINSTRING"}
                and isinstance(arg, str)
            ):
                string_stack.append(arg)
            if name in DANGEROUS_PICKLE_OPCODES:
                dangerous_found.append(name)
                if name == "GLOBAL" and isinstance(arg, str):
                    parts = arg.split()
                    fqn = f"{parts[0]}.{parts[1]}" if len(parts) >= 2 else arg
                    imported.append(fqn)
                    if fqn in DANGEROUS_CALLABLES:
                        blocked.append(fqn)
                elif name == "STACK_GLOBAL" and len(string_stack) >= 2:
                    attr = string_stack.pop()
                    mod = string_stack.pop()
                    fqn = f"{mod}.{attr}"
                    imported.append(fqn)
                    if fqn in DANGEROUS_CALLABLES:
                        blocked.append(fqn)
    except Exception as exc:
        return PickleAuditReport(
            safe=False,
            opcode_count=op_count,
            dangerous_opcodes=sorted(set(dangerous_found)),
            imported_callables=imported,
            blocked_callables=blocked,
            error=f"malformed_pickle_stream:{exc}",
        )

    is_safe = len(dangerous_found) == 0 and len(blocked) == 0
    return PickleAuditReport(
        safe=is_safe,
        opcode_count=op_count,
        dangerous_opcodes=sorted(set(dangerous_found)),
        imported_callables=imported,
        blocked_callables=sorted(set(blocked)),
    )


def save_and_audit_safetensors(
    output_path: Path,
    tensors: dict[str, np.ndarray],
    metadata: dict[str, str] | None = None,
) -> tuple[SafetensorsHeaderAudit, dict[str, np.ndarray]]:
    """Save NumPy tensors to .safetensors, perform O(1) header audit, and verify round-trip load."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_save_file(tensors, str(output_path), metadata=metadata or {"format": "np"})
    header_audit = audit_safetensors_header(output_path)
    loaded = safetensors_load_file(str(output_path))
    return header_audit, loaded


def audit_safetensors_header(path: Path) -> SafetensorsHeaderAudit:
    """Read ONLY the 8-byte length prefix + JSON header in O(1) without touching raw weights."""
    with path.open("rb") as fh:
        length_prefix = fh.read(8)
        if len(length_prefix) != 8:
            raise ValueError("Truncated safetensors length prefix")
        header_len = struct.unpack("<Q", length_prefix)[0]
        if header_len > 100 * 1024 * 1024:
            raise ValueError(f"Suspiciously large safetensors header: {header_len} bytes")
        header_obj = json.loads(fh.read(header_len).decode("utf-8"))

    raw_meta = header_obj.get("__metadata__", {})
    metadata = {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, dict) else {}
    tensor_names: list[str] = []
    dtypes: dict[str, str] = {}
    shapes: dict[str, list[int]] = {}
    for key, val in header_obj.items():
        if key == "__metadata__":
            continue
        tensor_names.append(key)
        dtypes[key] = str(val["dtype"])
        shapes[key] = [int(d) for d in val["shape"]]

    return SafetensorsHeaderAudit(
        header_byte_length=int(header_len),
        tensor_names=sorted(tensor_names),
        dtypes=dtypes,
        shapes=shapes,
        metadata=metadata,
        executable_code_possible=False,
    )


# ---------------------------------------------------------------------------
# 2. CycloneDX SBOM & Trivy CVE Severity Policy Gate (with VEX Waiver Expiry)
# ---------------------------------------------------------------------------

UNPINNED_VERSION_RE = re.compile(r"^(?:latest|\*|[<>~^=].*)$", re.IGNORECASE)


class VEXWaiver(BaseModel):
    """Time-bounded VEX exception for a non-exploitable CVE."""

    model_config = ConfigDict(extra="forbid")

    cve_id: str
    justification: str
    expires_at_ts: float


class SBOMPolicy(BaseModel):
    """Release policy gate for CycloneDX SBOM + Trivy vulnerability reports."""

    model_config = ConfigDict(extra="forbid")

    max_critical: int = Field(default=0, ge=0)
    max_high: int = Field(default=1, ge=0)
    require_pinned_versions: bool = True
    vex_waivers: list[VEXWaiver] = Field(default_factory=list)


class SBOMGateReport(BaseModel):
    """Structured decision from the CycloneDX + Trivy policy gate."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    component_count: int
    unpinned_components: list[str]
    critical_count: int
    high_count: int
    waived_cves: list[str]
    expired_vex_cves: list[str]
    failure_reasons: list[str]


def evaluate_sbom_and_cve_gate(
    cyclonedx_sbom: dict[str, Any],
    trivy_report: dict[str, Any],
    policy: SBOMPolicy,
    *,
    clock: Callable[[], float] | None = None,
) -> SBOMGateReport:
    """Enforce CRITICAL=0, HIGH budget, pinned versions, and VEX expiry over CycloneDX + Trivy JSON."""
    now = float(clock() if clock is not None else time.time())
    reasons: list[str] = []

    if cyclonedx_sbom.get("bomFormat") != "CycloneDX":
        reasons.append("invalid_sbom_format_expected_CycloneDX")

    components = cyclonedx_sbom.get("components", [])
    unpinned: list[str] = []
    for comp in components:
        name = str(comp.get("name", "<unnamed>"))
        ver = str(comp.get("version", "")).strip()
        if not ver or UNPINNED_VERSION_RE.match(ver):
            unpinned.append(f"{name}=={ver or 'MISSING'}")

    if policy.require_pinned_versions and unpinned:
        reasons.append(f"unpinned_components:{len(unpinned)}")

    waiver_map = {w.cve_id: w for w in policy.vex_waivers}
    critical_count = 0
    high_count = 0
    waived_cves: list[str] = []
    expired_vex_cves: list[str] = []

    for result in trivy_report.get("Results", []):
        for vuln in result.get("Vulnerabilities", []) or []:
            cve_id = str(vuln.get("VulnerabilityID", ""))
            sev = str(vuln.get("Severity", "UNKNOWN")).upper()
            waiver = waiver_map.get(cve_id)
            if waiver is not None:
                if now <= waiver.expires_at_ts:
                    waived_cves.append(cve_id)
                    continue
                expired_vex_cves.append(cve_id)
            if sev == "CRITICAL":
                critical_count += 1
            elif sev == "HIGH":
                high_count += 1

    if expired_vex_cves:
        reasons.append(f"expired_vex_waivers:{','.join(sorted(expired_vex_cves))}")
    if critical_count > policy.max_critical:
        reasons.append(f"critical_cves_exceed_budget:{critical_count}>{policy.max_critical}")
    if high_count > policy.max_high:
        reasons.append(f"high_cves_exceed_budget:{high_count}>{policy.max_high}")

    return SBOMGateReport(
        passed=len(reasons) == 0,
        component_count=len(components),
        unpinned_components=unpinned,
        critical_count=critical_count,
        high_count=high_count,
        waived_cves=sorted(waived_cves),
        expired_vex_cves=sorted(expired_vex_cves),
        failure_reasons=reasons,
    )


# ---------------------------------------------------------------------------
# 3. Cryptographic Model-Manifest & SLSA Provenance Verification (Sigstore/Cosign Pattern)
# ---------------------------------------------------------------------------

COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class ModelProvenanceAttestation(BaseModel):
    """SLSA-style model artifact provenance attestation."""

    model_config = ConfigDict(extra="forbid")

    artifact_name: str
    artifact_sha256: str
    builder_id: str
    source_repo: str
    source_commit_sha: str
    slsa_level: int = Field(ge=1, le=4)
    key_id: str
    signed_at: int


class ProvenanceVerificationResult(BaseModel):
    """Verification outcome for an on-disk model artifact and its signed provenance."""

    model_config = ConfigDict(extra="forbid")

    verified: bool
    reason: str
    computed_sha256: str


def compute_file_sha256(path: Path) -> str:
    """Compute canonical SHA-256 hex digest of an artifact file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _canonical_attestation_bytes(attestation: ModelProvenanceAttestation) -> bytes:
    return json.dumps(
        attestation.model_dump(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def sign_model_provenance(
    artifact_path: Path,
    *,
    builder_id: str,
    source_repo: str,
    source_commit_sha: str,
    slsa_level: int,
    key_id: str,
    signing_key: str,
    signed_at: int = 1_780_000_000,
) -> tuple[ModelProvenanceAttestation, str]:
    """Create and HMAC-SHA256 sign a SLSA provenance attestation for an artifact file."""
    digest = compute_file_sha256(artifact_path)
    att = ModelProvenanceAttestation(
        artifact_name=artifact_path.name,
        artifact_sha256=digest,
        builder_id=builder_id,
        source_repo=source_repo,
        source_commit_sha=source_commit_sha,
        slsa_level=slsa_level,
        key_id=key_id,
        signed_at=signed_at,
    )
    sig = hmac.new(
        signing_key.encode("utf-8"), _canonical_attestation_bytes(att), hashlib.sha256
    ).hexdigest()
    return att, sig


def verify_model_provenance(
    artifact_path: Path,
    attestation: ModelProvenanceAttestation,
    signature_hex: str,
    *,
    key_ring: dict[str, str],
    trusted_builders: frozenset[str] | set[str],
    required_slsa_level: int = 2,
) -> ProvenanceVerificationResult:
    """Verify key-ring signature, on-disk SHA-256 integrity, trusted builder, commit SHA, and SLSA level."""
    computed = compute_file_sha256(artifact_path)
    signing_key = key_ring.get(attestation.key_id)
    if signing_key is None:
        return ProvenanceVerificationResult(
            verified=False, reason="unknown_signing_key_id", computed_sha256=computed
        )

    expected_sig = hmac.new(
        signing_key.encode("utf-8"), _canonical_attestation_bytes(attestation), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(signature_hex, expected_sig):
        return ProvenanceVerificationResult(
            verified=False, reason="invalid_provenance_signature", computed_sha256=computed
        )

    if not hmac.compare_digest(computed, attestation.artifact_sha256):
        return ProvenanceVerificationResult(
            verified=False, reason="artifact_digest_mismatch", computed_sha256=computed
        )

    if attestation.builder_id not in trusted_builders:
        return ProvenanceVerificationResult(
            verified=False, reason="untrusted_builder_id", computed_sha256=computed
        )

    if not COMMIT_SHA_RE.match(attestation.source_commit_sha):
        return ProvenanceVerificationResult(
            verified=False, reason="unpinned_source_commit_sha", computed_sha256=computed
        )

    if attestation.slsa_level < required_slsa_level:
        return ProvenanceVerificationResult(
            verified=False, reason="insufficient_slsa_level", computed_sha256=computed
        )

    return ProvenanceVerificationResult(
        verified=True, reason="verified", computed_sha256=computed
    )


# ---------------------------------------------------------------------------
# 4. Kubernetes Egress NetworkPolicy YAML Auditor (PyYAML)
# ---------------------------------------------------------------------------


class NetworkPolicyAuditReport(BaseModel):
    """Audit result for Kubernetes Egress NetworkPolicy YAML manifests."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    policy_names: list[str]
    allowed_cidrs: list[str]
    violations: list[str]


def audit_k8s_egress_network_policy(yaml_text: str) -> NetworkPolicyAuditReport:
    """Audit Kubernetes NetworkPolicy YAML to block unrestricted 0.0.0.0/0 or ::/0 egress."""
    docs = [doc for doc in yaml.safe_load_all(yaml_text) if doc is not None]
    violations: list[str] = []
    policy_names: list[str] = []
    allowed_cidrs: list[str] = []

    netpols = [d for d in docs if isinstance(d, dict) and d.get("kind") == "NetworkPolicy"]
    if not netpols:
        return NetworkPolicyAuditReport(
            passed=False,
            policy_names=[],
            allowed_cidrs=[],
            violations=["no_network_policy_found"],
        )

    for np_doc in netpols:
        name = str(np_doc.get("metadata", {}).get("name", "<unnamed>"))
        policy_names.append(name)
        if np_doc.get("apiVersion") != "networking.k8s.io/v1":
            violations.append(f"{name}:invalid_api_version")
        spec = np_doc.get("spec") or {}
        policy_types = spec.get("policyTypes") or []
        if "Egress" not in policy_types:
            violations.append(f"{name}:missing_egress_policy_type")
            continue

        egress_rules = spec.get("egress")
        if egress_rules is None:
            violations.append(f"{name}:missing_egress_rules")
            continue

        for idx, rule in enumerate(egress_rules):
            if not isinstance(rule, dict) or not rule:
                violations.append(f"{name}:egress[{idx}]:empty_allow_all_rule")
                continue
            to_entries = rule.get("to")
            if not to_entries:
                violations.append(f"{name}:egress[{idx}]:missing_to_destination_restriction")
                continue
            for entry in to_entries:
                if not isinstance(entry, dict):
                    continue
                ip_block = entry.get("ipBlock")
                if isinstance(ip_block, dict):
                    cidr = str(ip_block.get("cidr", "")).strip()
                    if cidr in {"0.0.0.0/0", "::/0"}:
                        violations.append(f"{name}:egress[{idx}]:unrestricted_cidr_{cidr}")
                    elif cidr:
                        allowed_cidrs.append(cidr)

    return NetworkPolicyAuditReport(
        passed=len(violations) == 0,
        policy_names=policy_names,
        allowed_cidrs=sorted(set(allowed_cidrs)),
        violations=violations,
    )


# ---------------------------------------------------------------------------
# Integrated Lab Runner (Isolated inside work_dir)
# ---------------------------------------------------------------------------


SAMPLE_SAFE_NETPOL_YAML = """\
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: ml-serving-strict-egress
  namespace: ml-prod
spec:
  podSelector:
    matchLabels:
      app: credit-scorer
  policyTypes:
    - Egress
  egress:
    - to:
        - namespaceSelector:
            matchLabels:
              kubernetes.io/metadata.name: kube-system
      ports:
        - protocol: UDP
          port: 53
    - to:
        - ipBlock:
            cidr: 10.20.0.0/16
      ports:
        - protocol: TCP
          port: 443
"""

SAMPLE_UNSAFE_NETPOL_YAML = """\
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: ml-serving-open-egress
  namespace: ml-prod
spec:
  podSelector:
    matchLabels:
      app: credit-scorer
  policyTypes:
    - Egress
  egress:
    - to:
        - ipBlock:
            cidr: 0.0.0.0/0
"""


def run_supply_chain_lab(work_dir: Path) -> dict[str, Any]:
    """Run all 4 AI supply-chain security controls inside an isolated work_dir."""
    now_ts = 1_780_000_000.0
    clock = lambda: now_ts  # noqa: E731

    # 1. Pickle static scanner vs Safetensors
    benign_audit = scan_pickle_bytes(build_benign_pickle_bytes())
    malicious_audit = scan_pickle_bytes(build_malicious_rce_pickle_bytes("os_system"))

    weights = {
        "linear.weight": np.array([[0.42, -0.18, 0.91]], dtype=np.float32),
        "linear.bias": np.array([0.05], dtype=np.float32),
    }
    st_path = work_dir / "credit_scorer_v1.safetensors"
    st_header, st_loaded = save_and_audit_safetensors(
        st_path, weights, metadata={"model": "credit-scorer", "framework": "numpy"}
    )

    # 2. CycloneDX SBOM + Trivy CVE Gate
    sbom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "components": [
            {"name": "safetensors", "version": "0.5.3", "purl": "pkg:pypi/safetensors@0.5.3"},
            {"name": "pydantic", "version": "2.11.4", "purl": "pkg:pypi/pydantic@2.11.4"},
            {"name": "numpy", "version": "2.2.5", "purl": "pkg:pypi/numpy@2.2.5"},
        ],
    }
    trivy_clean = {
        "Results": [
            {
                "Target": "uv.lock",
                "Vulnerabilities": [
                    {
                        "VulnerabilityID": "CVE-2026-1001",
                        "PkgName": "urllib3",
                        "InstalledVersion": "2.3.0",
                        "Severity": "HIGH",
                    }
                ],
            }
        ]
    }
    sbom_policy = SBOMPolicy(
        max_critical=0,
        max_high=1,
        vex_waivers=[
            VEXWaiver(
                cve_id="CVE-2026-1001",
                justification="code_path_not_reachable_in_offline_scorer",
                expires_at_ts=now_ts + 86400 * 14,
            )
        ],
    )
    sbom_pass = evaluate_sbom_and_cve_gate(sbom, trivy_clean, sbom_policy, clock=clock)

    # 3. SLSA Provenance signing & verification
    key_ring = {"cosign-lab-k1": "super-secret-signing-key-2026"}
    trusted_builders = {"https://github.com/slsa-framework/slsa-github-generator/.github/workflows/generator_generic_slsa3.yml"}
    att, sig = sign_model_provenance(
        st_path,
        builder_id="https://github.com/slsa-framework/slsa-github-generator/.github/workflows/generator_generic_slsa3.yml",
        source_repo="sdc-saudi/ml-credit-service",
        source_commit_sha="a" * 40,
        slsa_level=3,
        key_id="cosign-lab-k1",
        signing_key=key_ring["cosign-lab-k1"],
    )
    prov_ok = verify_model_provenance(
        st_path, att, sig, key_ring=key_ring, trusted_builders=trusted_builders, required_slsa_level=2
    )

    # 4. Kubernetes Egress NetworkPolicy audit
    netpol_safe = audit_k8s_egress_network_policy(SAMPLE_SAFE_NETPOL_YAML)
    netpol_unsafe = audit_k8s_egress_network_policy(SAMPLE_UNSAFE_NETPOL_YAML)

    return {
        "benign_pickle_audit": benign_audit,
        "malicious_pickle_audit": malicious_audit,
        "safetensors_header": st_header,
        "safetensors_roundtrip_match": bool(
            np.allclose(st_loaded["linear.weight"], weights["linear.weight"])
        ),
        "sbom_gate_pass": sbom_pass,
        "provenance_ok": prov_ok,
        "netpol_safe": netpol_safe,
        "netpol_unsafe": netpol_unsafe,
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sdc_t08_s14b_") as tmp:
        res = run_supply_chain_lab(Path(tmp))
        print("Benign Pickle Audit:", res["benign_pickle_audit"].model_dump())
        print("Malicious Pickle Audit:", res["malicious_pickle_audit"].model_dump())
        print("Safetensors O(1) Header:", res["safetensors_header"].model_dump())
        print("SBOM Gate:", res["sbom_gate_pass"].model_dump())
        print("SLSA Provenance:", res["provenance_ok"].model_dump())
        print("K8s Egress Safe:", res["netpol_safe"].passed, "| Unsafe:", res["netpol_unsafe"].violations)

        assert res["benign_pickle_audit"].safe is True
        assert res["malicious_pickle_audit"].safe is False
        assert "os.system" in res["malicious_pickle_audit"].blocked_callables
        assert res["safetensors_roundtrip_match"] is True
        assert res["sbom_gate_pass"].passed is True
        assert res["provenance_ok"].verified is True
        assert res["netpol_safe"].passed is True
        assert res["netpol_unsafe"].passed is False
        print("Station 14b AI supply chain & model security checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
