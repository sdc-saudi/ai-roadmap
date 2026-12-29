#!/usr/bin/env python3
"""Station 10b: Programmatic Kubernetes & OpenTofu IaC Policy Auditor for ML Serving.

Audits real multi-document Kubernetes manifests (`yaml.safe_load_all`) and OpenTofu HCL
definitions (`main.tf`, `variables.tf`, `outputs.tf`) against production ML security,
GPU scheduling, availability, and least-privilege IaC policies.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class PolicyFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    severity: str
    target: str
    message: str


class K8sAuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    manifest_path: str
    document_kinds: list[str]
    findings: list[PolicyFinding] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.findings) == 0


class OpenTofuAuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    module_dir: str
    files_scanned: list[str]
    findings: list[PolicyFinding] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.findings) == 0


class FullInfraAuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    k8s: K8sAuditReport
    opentofu: OpenTofuAuditReport
    passed: bool


def _has_pinned_image_tag(image: str) -> bool:
    """Return True only when container image has an immutable tag or digest (never :latest)."""
    if not image or ":latest" in image:
        return False
    if "@sha256:" in image:
        return True
    last_segment = image.rsplit("/", maxsplit=1)[-1]
    if ":" not in last_segment:
        return False
    tag = last_segment.split(":", maxsplit=1)[1]
    return bool(tag) and tag.lower() != "latest"


def audit_k8s_documents(
    docs: list[dict[str, Any]],
    manifest_label: str = "k8s/ml-serving.yaml",
) -> K8sAuditReport:
    """Validate multi-document Kubernetes ML serving manifests against production guardrails."""
    findings: list[PolicyFinding] = []
    kinds: list[str] = []

    deployments: list[dict[str, Any]] = []
    services: list[dict[str, Any]] = []
    pdbs: list[dict[str, Any]] = []
    hpas: list[dict[str, Any]] = []

    for doc in docs:
        if not isinstance(doc, dict):
            continue
        kind = str(doc.get("kind", ""))
        kinds.append(kind)
        if kind == "Deployment":
            deployments.append(doc)
        elif kind == "Service":
            services.append(doc)
        elif kind == "PodDisruptionBudget":
            pdbs.append(doc)
        elif kind == "HorizontalPodAutoscaler":
            hpas.append(doc)

    if not deployments:
        findings.append(
            PolicyFinding(
                rule_id="K8S-001",
                severity="CRITICAL",
                target=manifest_label,
                message="Manifest must declare at least one apps/v1 Deployment.",
            )
        )
    if not services:
        findings.append(
            PolicyFinding(
                rule_id="K8S-002",
                severity="HIGH",
                target=manifest_label,
                message="Manifest must declare a Service to route traffic to serving pods.",
            )
        )
    if not pdbs:
        findings.append(
            PolicyFinding(
                rule_id="K8S-003",
                severity="HIGH",
                target=manifest_label,
                message="Manifest must declare a PodDisruptionBudget (minAvailable >= 1) to protect voluntary drains.",
            )
        )
    if not hpas:
        findings.append(
            PolicyFinding(
                rule_id="K8S-004",
                severity="MEDIUM",
                target=manifest_label,
                message="Manifest must declare an autoscaling/v2 HorizontalPodAutoscaler.",
            )
        )

    for dep in deployments:
        dep_name = str(dep.get("metadata", {}).get("name", "unnamed-deployment"))
        spec = dep.get("spec", {}) or {}
        replicas = int(spec.get("replicas", 0) or 0)
        if replicas < 2:
            findings.append(
                PolicyFinding(
                    rule_id="K8S-010",
                    severity="HIGH",
                    target=dep_name,
                    message=f"Deployment replicas must be >= 2 for HA (got {replicas}).",
                )
            )

        pod_spec = (spec.get("template", {}) or {}).get("spec", {}) or {}
        grace = int(pod_spec.get("terminationGracePeriodSeconds", 0) or 0)
        if grace < 30:
            findings.append(
                PolicyFinding(
                    rule_id="K8S-011",
                    severity="MEDIUM",
                    target=dep_name,
                    message=f"terminationGracePeriodSeconds must be >= 30s for graceful drain (got {grace}).",
                )
            )

        # GPU tolerations & nodeSelector
        node_selector = pod_spec.get("nodeSelector") or {}
        if not node_selector:
            findings.append(
                PolicyFinding(
                    rule_id="K8S-012",
                    severity="HIGH",
                    target=dep_name,
                    message="GPU Deployment must specify nodeSelector targeting accelerator nodes.",
                )
            )

        tolerations = pod_spec.get("tolerations") or []
        has_gpu_toleration = any(
            isinstance(t, dict) and t.get("key") == "nvidia.com/gpu" for t in tolerations
        )
        if not has_gpu_toleration:
            findings.append(
                PolicyFinding(
                    rule_id="K8S-013",
                    severity="HIGH",
                    target=dep_name,
                    message="GPU Deployment must tolerate taint key 'nvidia.com/gpu'.",
                )
            )

        # Shared /dev/shm memory volume for ML inference IPC
        volumes = pod_spec.get("volumes") or []
        mem_volume_names = {
            str(v.get("name"))
            for v in volumes
            if isinstance(v, dict)
            and isinstance(v.get("emptyDir"), dict)
            and v["emptyDir"].get("medium") == "Memory"
        }

        pod_sc = pod_spec.get("securityContext") or {}
        containers = pod_spec.get("containers") or []
        for c in containers:
            cname = f"{dep_name}/{c.get('name', 'container')}"
            image = str(c.get("image", ""))
            if not _has_pinned_image_tag(image):
                findings.append(
                    PolicyFinding(
                        rule_id="K8S-020",
                        severity="CRITICAL",
                        target=cname,
                        message=f"Container image must use an immutable pinned tag or digest, never ':latest' (got {image!r}).",
                    )
                )

            resources = c.get("resources") or {}
            reqs = resources.get("requests") or {}
            lims = resources.get("limits") or {}
            for key in ("cpu", "memory", "nvidia.com/gpu"):
                if key not in reqs or key not in lims:
                    findings.append(
                        PolicyFinding(
                            rule_id="K8S-021",
                            severity="CRITICAL",
                            target=cname,
                            message=f"Container resources must define both requests and limits for '{key}'.",
                        )
                    )

            # SecurityContext hardening
            c_sc = c.get("securityContext") or {}
            if c_sc.get("privileged") is True:
                findings.append(
                    PolicyFinding(
                        rule_id="K8S-022",
                        severity="CRITICAL",
                        target=cname,
                        message="Privileged containers are forbidden in ML serving pods.",
                    )
                )
            run_as_non_root = c_sc.get("runAsNonRoot", pod_sc.get("runAsNonRoot"))
            run_as_user = c_sc.get("runAsUser", pod_sc.get("runAsUser"))
            if run_as_non_root is not True or run_as_user == 0:
                findings.append(
                    PolicyFinding(
                        rule_id="K8S-023",
                        severity="CRITICAL",
                        target=cname,
                        message="Container must enforce runAsNonRoot: true and non-zero UID.",
                    )
                )
            if c_sc.get("allowPrivilegeEscalation") is not False:
                findings.append(
                    PolicyFinding(
                        rule_id="K8S-024",
                        severity="HIGH",
                        target=cname,
                        message="Container must set allowPrivilegeEscalation: false.",
                    )
                )
            if c_sc.get("readOnlyRootFilesystem") is not True:
                findings.append(
                    PolicyFinding(
                        rule_id="K8S-025",
                        severity="HIGH",
                        target=cname,
                        message="Container must set readOnlyRootFilesystem: true.",
                    )
                )
            dropped_caps = (c_sc.get("capabilities") or {}).get("drop") or []
            if "ALL" not in [str(x).upper() for x in dropped_caps]:
                findings.append(
                    PolicyFinding(
                        rule_id="K8S-026",
                        severity="HIGH",
                        target=cname,
                        message="Container securityContext must drop ALL Linux capabilities.",
                    )
                )

            # Probes: startupProbe, readinessProbe (/readyz), livenessProbe (/healthz)
            startup = c.get("startupProbe") or {}
            readiness = c.get("readinessProbe") or {}
            liveness = c.get("livenessProbe") or {}
            if not startup:
                findings.append(
                    PolicyFinding(
                        rule_id="K8S-030",
                        severity="HIGH",
                        target=cname,
                        message="Container must define startupProbe to protect slow ML model weight loading.",
                    )
                )
            if (readiness.get("httpGet") or {}).get("path") != "/readyz":
                findings.append(
                    PolicyFinding(
                        rule_id="K8S-031",
                        severity="HIGH",
                        target=cname,
                        message="Container must define readinessProbe hitting HTTP path '/readyz'.",
                    )
                )
            if (liveness.get("httpGet") or {}).get("path") != "/healthz":
                findings.append(
                    PolicyFinding(
                        rule_id="K8S-032",
                        severity="HIGH",
                        target=cname,
                        message="Container must define livenessProbe hitting HTTP path '/healthz'.",
                    )
                )

            # Shared /dev/shm mount
            mounts = c.get("volumeMounts") or []
            has_shm_mount = any(
                isinstance(m, dict)
                and m.get("mountPath") == "/dev/shm"
                and str(m.get("name")) in mem_volume_names
                for m in mounts
            )
            if not has_shm_mount:
                findings.append(
                    PolicyFinding(
                        rule_id="K8S-033",
                        severity="HIGH",
                        target=cname,
                        message="Container must mount a Memory-backed emptyDir volume at '/dev/shm' for IPC.",
                    )
                )

    for pdb in pdbs:
        min_avail = (pdb.get("spec") or {}).get("minAvailable")
        if not isinstance(min_avail, int) or min_avail < 1:
            findings.append(
                PolicyFinding(
                    rule_id="K8S-040",
                    severity="HIGH",
                    target=str(pdb.get("metadata", {}).get("name", "pdb")),
                    message=f"PodDisruptionBudget must set integer minAvailable >= 1 (got {min_avail!r}).",
                )
            )

    for hpa in hpas:
        if hpa.get("apiVersion") != "autoscaling/v2":
            findings.append(
                PolicyFinding(
                    rule_id="K8S-041",
                    severity="MEDIUM",
                    target=str(hpa.get("metadata", {}).get("name", "hpa")),
                    message=f"HorizontalPodAutoscaler should use apiVersion 'autoscaling/v2' (got {hpa.get('apiVersion')!r}).",
                )
            )
        hpa_spec = hpa.get("spec") or {}
        min_r = int(hpa_spec.get("minReplicas", 0) or 0)
        max_r = int(hpa_spec.get("maxReplicas", 0) or 0)
        if min_r < 2 or max_r <= min_r:
            findings.append(
                PolicyFinding(
                    rule_id="K8S-042",
                    severity="MEDIUM",
                    target=str(hpa.get("metadata", {}).get("name", "hpa")),
                    message=f"HPA must satisfy minReplicas >= 2 and maxReplicas > minReplicas (got {min_r}..{max_r}).",
                )
            )

    return K8sAuditReport(
        manifest_path=manifest_label,
        document_kinds=kinds,
        findings=findings,
    )


def audit_k8s_manifest_file(manifest_path: Path) -> K8sAuditReport:
    """Load multi-document YAML from disk using PyYAML and audit all documents."""
    raw = manifest_path.read_text(encoding="utf-8")
    docs = [doc for doc in yaml.safe_load_all(raw) if doc is not None]
    return audit_k8s_documents(docs, manifest_label=manifest_path.name)


def audit_opentofu_hcl(
    hcl_files: dict[str, str],
    module_label: str = "opentofu/",
) -> OpenTofuAuditReport:
    """Audit OpenTofu/Terraform HCL files for encrypted private buckets, OIDC least privilege, and GPU pools."""
    findings: list[PolicyFinding] = []
    combined = "\n".join(hcl_files.values())

    # 1. Bucket existence + versioning + encryption + public access block
    if not re.search(r'resource\s+"aws_s3_bucket"\s+"[^"]+"', combined):
        findings.append(
            PolicyFinding(
                rule_id="IAC-001",
                severity="CRITICAL",
                target=module_label,
                message="OpenTofu module must provision an artifact bucket ('aws_s3_bucket').",
            )
        )

    if not re.search(r'resource\s+"aws_s3_bucket_versioning"', combined) or not re.search(
        r'status\s*=\s*"Enabled"', combined
    ):
        findings.append(
            PolicyFinding(
                rule_id="IAC-002",
                severity="HIGH",
                target=module_label,
                message="Artifact bucket must enable versioning (status = \"Enabled\").",
            )
        )

    if not re.search(r'resource\s+"aws_s3_bucket_server_side_encryption_configuration"', combined) or not re.search(
        r'sse_algorithm\s*=\s*"(?:aws:kms|AES256)"', combined
    ):
        findings.append(
            PolicyFinding(
                rule_id="IAC-003",
                severity="CRITICAL",
                target=module_label,
                message="Artifact bucket must enforce server-side encryption (aws:kms or AES256).",
            )
        )

    if re.search(r'acl\s*=\s*"public-read', combined):
        findings.append(
            PolicyFinding(
                rule_id="IAC-004",
                severity="CRITICAL",
                target=module_label,
                message="Public bucket ACLs ('public-read*') are strictly forbidden for ML artifacts.",
            )
        )

    required_pab_flags = (
        "block_public_acls",
        "block_public_policy",
        "ignore_public_acls",
        "restrict_public_buckets",
    )
    for flag in required_pab_flags:
        if not re.search(rf"{flag}\s*=\s*true\b", combined):
            findings.append(
                PolicyFinding(
                    rule_id="IAC-005",
                    severity="CRITICAL",
                    target=module_label,
                    message=f"Artifact bucket public access block must enforce '{flag} = true'.",
                )
            )

    # 2. Keyless OIDC IAM Role & Least Privilege Policy
    if "sts:AssumeRoleWithWebIdentity" not in combined or "Federated" not in combined:
        findings.append(
            PolicyFinding(
                rule_id="IAC-010",
                severity="CRITICAL",
                target=module_label,
                message="IAM workload identity role must use Federated OIDC ('sts:AssumeRoleWithWebIdentity').",
            )
        )
    if "aws_iam_access_key" in combined:
        findings.append(
            PolicyFinding(
                rule_id="IAC-011",
                severity="CRITICAL",
                target=module_label,
                message="Static long-lived 'aws_iam_access_key' resources are forbidden; use OIDC.",
            )
        )
    if re.search(r'"Action"\s*=\s*(?:\[\s*)?"\*"', combined) or re.search(
        r'Action\s*=\s*(?:\[\s*)?"\*"', combined
    ):
        findings.append(
            PolicyFinding(
                rule_id="IAC-012",
                severity="CRITICAL",
                target=module_label,
                message="Wildcard IAM Action '*' violates least-privilege policy.",
            )
        )
    if re.search(r'Resource\s*=\s*(?:\[\s*)?"\*"', combined):
        findings.append(
            PolicyFinding(
                rule_id="IAC-013",
                severity="CRITICAL",
                target=module_label,
                message="Wildcard IAM Resource '*' violates least-privilege policy.",
            )
        )

    # 3. GPU Node Pool Sizing & Taint
    if not re.search(r'resource\s+"aws_eks_node_group"', combined):
        findings.append(
            PolicyFinding(
                rule_id="IAC-020",
                severity="HIGH",
                target=module_label,
                message="OpenTofu module must define a managed GPU node pool ('aws_eks_node_group').",
            )
        )
    if 'key    = "nvidia.com/gpu"' not in combined and not re.search(r'key\s*=\s*"nvidia\.com/gpu"', combined):
        findings.append(
            PolicyFinding(
                rule_id="IAC-021",
                severity="HIGH",
                target=module_label,
                message="GPU node group must apply taint key 'nvidia.com/gpu' to prevent CPU pod sprawl.",
            )
        )
    for field_name in ("min_size", "desired_size", "max_size"):
        if not re.search(rf"{field_name}\s*=", combined):
            findings.append(
                PolicyFinding(
                    rule_id="IAC-022",
                    severity="MEDIUM",
                    target=module_label,
                    message=f"GPU node group scaling_config must declare '{field_name}'.",
                )
            )

    # Check numeric defaults in variables.tf if present
    var_defaults: dict[str, int] = {}
    for m in re.finditer(
        r'variable\s+"(gpu_(?:min|desired|max)_nodes)"\s*\{[^}]*default\s*=\s*(\d+)',
        combined,
        re.DOTALL,
    ):
        var_defaults[m.group(1)] = int(m.group(2))
    if {"gpu_min_nodes", "gpu_desired_nodes", "gpu_max_nodes"}.issubset(var_defaults):
        lo, des, hi = (
            var_defaults["gpu_min_nodes"],
            var_defaults["gpu_desired_nodes"],
            var_defaults["gpu_max_nodes"],
        )
        if not (0 <= lo <= des <= hi and hi >= 1):
            findings.append(
                PolicyFinding(
                    rule_id="IAC-023",
                    severity="HIGH",
                    target=module_label,
                    message=f"Invalid GPU pool bounds: min={lo}, desired={des}, max={hi}.",
                )
            )

    return OpenTofuAuditReport(
        module_dir=module_label,
        files_scanned=sorted(hcl_files.keys()),
        findings=findings,
    )


def audit_opentofu_dir(module_dir: Path) -> OpenTofuAuditReport:
    """Read all .tf files inside an OpenTofu module directory and run policy checks."""
    tf_files = {p.name: p.read_text(encoding="utf-8") for p in sorted(module_dir.glob("*.tf"))}
    return audit_opentofu_hcl(tf_files, module_label=module_dir.name)


def run_full_audit(examples_dir: Path | None = None) -> FullInfraAuditReport:
    """Audit both the K8s serving manifest and OpenTofu IaC module under examples/."""
    base = examples_dir if examples_dir is not None else Path(__file__).resolve().parent
    k8s_report = audit_k8s_manifest_file(base / "k8s" / "ml-serving.yaml")
    tofu_report = audit_opentofu_dir(base / "opentofu")
    return FullInfraAuditReport(
        k8s=k8s_report,
        opentofu=tofu_report,
        passed=k8s_report.passed and tofu_report.passed,
    )


def main() -> int:
    report = run_full_audit()
    print(json.dumps(report.model_dump(), indent=2))
    assert report.passed, f"Policy audit failed: {report.model_dump()}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
