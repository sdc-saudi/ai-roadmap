"""Proof-of-Build tests for Track 08 / Station 10b: IaC & Kubernetes for ML."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def _load_baseline_k8s_docs(examples_dir: Path) -> list[dict[str, Any]]:
    raw = (examples_dir / "k8s" / "ml-serving.yaml").read_text(encoding="utf-8")
    return [doc for doc in yaml.safe_load_all(raw) if doc is not None]


def _load_baseline_hcl(examples_dir: Path) -> dict[str, str]:
    tofu_dir = examples_dir / "opentofu"
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(tofu_dir.glob("*.tf"))}


def test_sdc_t08_s10b_baseline_full_audit_passes(
    sdc_t08_s10b_mod: Any, sdc_t08_s10b_examples_dir: Path
) -> None:
    """Baseline K8s multi-doc manifest and OpenTofu module pass all policy rules with 0 findings."""
    report = sdc_t08_s10b_mod.run_full_audit(sdc_t08_s10b_examples_dir)
    assert report.passed is True
    assert report.k8s.findings == []
    assert report.opentofu.findings == []
    assert set(report.k8s.document_kinds) == {
        "Deployment",
        "Service",
        "PodDisruptionBudget",
        "HorizontalPodAutoscaler",
    }
    assert set(report.opentofu.files_scanned) == {"main.tf", "outputs.tf", "variables.tf"}


def test_sdc_t08_s10b_rejects_latest_image_tag(
    sdc_t08_s10b_mod: Any, sdc_t08_s10b_examples_dir: Path
) -> None:
    """Policy auditor rejects mutable ':latest' container image tags."""
    docs = _load_baseline_k8s_docs(sdc_t08_s10b_examples_dir)
    docs[0]["spec"]["template"]["spec"]["containers"][0]["image"] = "ghcr.io/sdc-saudi/ml-inference-api:latest"
    report = sdc_t08_s10b_mod.audit_k8s_documents(docs)
    assert not report.passed
    assert any(f.rule_id == "K8S-020" for f in report.findings)


def test_sdc_t08_s10b_rejects_missing_gpu_cpu_memory_limits(
    sdc_t08_s10b_mod: Any, sdc_t08_s10b_examples_dir: Path
) -> None:
    """Policy auditor rejects missing nvidia.com/gpu, cpu, or memory requests/limits."""
    docs = _load_baseline_k8s_docs(sdc_t08_s10b_examples_dir)
    res = docs[0]["spec"]["template"]["spec"]["containers"][0]["resources"]
    del res["limits"]["nvidia.com/gpu"]
    del res["requests"]["cpu"]
    report = sdc_t08_s10b_mod.audit_k8s_documents(docs)
    k8s_021 = [f for f in report.findings if f.rule_id == "K8S-021"]
    assert len(k8s_021) >= 2


def test_sdc_t08_s10b_rejects_privileged_and_root_pod(
    sdc_t08_s10b_mod: Any, sdc_t08_s10b_examples_dir: Path
) -> None:
    """Policy auditor rejects privileged containers and root UID execution."""
    docs = _load_baseline_k8s_docs(sdc_t08_s10b_examples_dir)
    c_sc = docs[0]["spec"]["template"]["spec"]["containers"][0]["securityContext"]
    c_sc["privileged"] = True
    c_sc["runAsNonRoot"] = False
    c_sc["runAsUser"] = 0
    report = sdc_t08_s10b_mod.audit_k8s_documents(docs)
    rule_ids = {f.rule_id for f in report.findings}
    assert {"K8S-022", "K8S-023"}.issubset(rule_ids)


def test_sdc_t08_s10b_rejects_writable_rootfs_and_missing_cap_drop(
    sdc_t08_s10b_mod: Any, sdc_t08_s10b_examples_dir: Path
) -> None:
    """Policy auditor enforces readOnlyRootFilesystem, allowPrivilegeEscalation=false, and drop ALL."""
    docs = _load_baseline_k8s_docs(sdc_t08_s10b_examples_dir)
    c_sc = docs[0]["spec"]["template"]["spec"]["containers"][0]["securityContext"]
    c_sc["allowPrivilegeEscalation"] = True
    c_sc["readOnlyRootFilesystem"] = False
    c_sc["capabilities"]["drop"] = []
    report = sdc_t08_s10b_mod.audit_k8s_documents(docs)
    rule_ids = {f.rule_id for f in report.findings}
    assert {"K8S-024", "K8S-025", "K8S-026"}.issubset(rule_ids)


def test_sdc_t08_s10b_rejects_missing_probes(
    sdc_t08_s10b_mod: Any, sdc_t08_s10b_examples_dir: Path
) -> None:
    """Policy auditor requires startupProbe, readinessProbe (/readyz), and livenessProbe (/healthz)."""
    docs = _load_baseline_k8s_docs(sdc_t08_s10b_examples_dir)
    c = docs[0]["spec"]["template"]["spec"]["containers"][0]
    del c["startupProbe"]
    c["readinessProbe"]["httpGet"]["path"] = "/healthz"
    del c["livenessProbe"]
    report = sdc_t08_s10b_mod.audit_k8s_documents(docs)
    rule_ids = {f.rule_id for f in report.findings}
    assert {"K8S-030", "K8S-031", "K8S-032"}.issubset(rule_ids)


def test_sdc_t08_s10b_rejects_missing_dev_shm_memory_volume(
    sdc_t08_s10b_mod: Any, sdc_t08_s10b_examples_dir: Path
) -> None:
    """Policy auditor requires Memory-backed emptyDir mounted at /dev/shm for ML IPC."""
    docs = _load_baseline_k8s_docs(sdc_t08_s10b_examples_dir)
    docs[0]["spec"]["template"]["spec"]["volumes"] = [{"name": "tmp-cache", "emptyDir": {"sizeLimit": "512Mi"}}]
    report = sdc_t08_s10b_mod.audit_k8s_documents(docs)
    assert any(f.rule_id == "K8S-033" for f in report.findings)


def test_sdc_t08_s10b_rejects_missing_gpu_toleration_and_nodeselector(
    sdc_t08_s10b_mod: Any, sdc_t08_s10b_examples_dir: Path
) -> None:
    """Policy auditor requires nvidia.com/gpu toleration and nodeSelector on GPU Deployments."""
    docs = _load_baseline_k8s_docs(sdc_t08_s10b_examples_dir)
    pod_spec = docs[0]["spec"]["template"]["spec"]
    pod_spec["tolerations"] = []
    pod_spec["nodeSelector"] = {}
    report = sdc_t08_s10b_mod.audit_k8s_documents(docs)
    rule_ids = {f.rule_id for f in report.findings}
    assert {"K8S-012", "K8S-013"}.issubset(rule_ids)


def test_sdc_t08_s10b_rejects_missing_pdb_and_invalid_hpa(
    sdc_t08_s10b_mod: Any, sdc_t08_s10b_examples_dir: Path
) -> None:
    """Policy auditor rejects missing PodDisruptionBudget and invalid HPA min/max replica bounds."""
    docs = [d for d in _load_baseline_k8s_docs(sdc_t08_s10b_examples_dir) if d["kind"] != "PodDisruptionBudget"]
    for d in docs:
        if d["kind"] == "HorizontalPodAutoscaler":
            d["spec"]["minReplicas"] = 1
            d["spec"]["maxReplicas"] = 1
    report = sdc_t08_s10b_mod.audit_k8s_documents(docs)
    rule_ids = {f.rule_id for f in report.findings}
    assert {"K8S-003", "K8S-042"}.issubset(rule_ids)


def test_sdc_t08_s10b_rejects_unencrypted_and_unversioned_bucket(
    sdc_t08_s10b_mod: Any, sdc_t08_s10b_examples_dir: Path
) -> None:
    """OpenTofu auditor rejects artifact buckets lacking versioning or KMS/AES256 encryption."""
    hcl = copy.deepcopy(_load_baseline_hcl(sdc_t08_s10b_examples_dir))
    hcl["main.tf"] = hcl["main.tf"].replace('status = "Enabled"', 'status = "Suspended"')
    hcl["main.tf"] = hcl["main.tf"].replace('sse_algorithm     = "aws:kms"', 'sse_algorithm     = "none"')
    report = sdc_t08_s10b_mod.audit_opentofu_hcl(hcl)
    rule_ids = {f.rule_id for f in report.findings}
    assert {"IAC-002", "IAC-003"}.issubset(rule_ids)


def test_sdc_t08_s10b_rejects_public_artifact_bucket(
    sdc_t08_s10b_mod: Any, sdc_t08_s10b_examples_dir: Path
) -> None:
    """OpenTofu auditor rejects public bucket ACLs and disabled public-access-block flags."""
    hcl = copy.deepcopy(_load_baseline_hcl(sdc_t08_s10b_examples_dir))
    hcl["main.tf"] = hcl["main.tf"].replace("block_public_acls       = true", "block_public_acls       = false")
    hcl["main.tf"] += '\nresource "aws_s3_bucket_acl" "bad" { acl = "public-read" }\n'
    report = sdc_t08_s10b_mod.audit_opentofu_hcl(hcl)
    rule_ids = {f.rule_id for f in report.findings}
    assert {"IAC-004", "IAC-005"}.issubset(rule_ids)


def test_sdc_t08_s10b_rejects_wildcard_iam_and_static_keys(
    sdc_t08_s10b_mod: Any, sdc_t08_s10b_examples_dir: Path
) -> None:
    """OpenTofu auditor rejects static aws_iam_access_key and wildcard IAM policies."""
    hcl = copy.deepcopy(_load_baseline_hcl(sdc_t08_s10b_examples_dir))
    hcl["main.tf"] += '\nresource "aws_iam_access_key" "leak" {}\n'
    hcl["main.tf"] = hcl["main.tf"].replace('"s3:GetObject",', '"*",')
    report = sdc_t08_s10b_mod.audit_opentofu_hcl(hcl)
    rule_ids = {f.rule_id for f in report.findings}
    assert {"IAC-011", "IAC-012"}.issubset(rule_ids)


def test_sdc_t08_s10b_rejects_invalid_gpu_pool_scaling_bounds(
    sdc_t08_s10b_mod: Any, sdc_t08_s10b_examples_dir: Path
) -> None:
    """OpenTofu auditor rejects GPU node pool variable bounds where desired > max."""
    hcl = copy.deepcopy(_load_baseline_hcl(sdc_t08_s10b_examples_dir))
    hcl["variables.tf"] = hcl["variables.tf"].replace(
        'variable "gpu_desired_nodes" {\n  description = "Initial desired GPU worker nodes in the serving node pool."\n  type        = number\n  default     = 2',
        'variable "gpu_desired_nodes" {\n  description = "Initial desired GPU worker nodes in the serving node pool."\n  type        = number\n  default     = 12',
    )
    report = sdc_t08_s10b_mod.audit_opentofu_hcl(hcl)
    assert any(f.rule_id == "IAC-023" for f in report.findings)


def test_sdc_t08_s10b_hands_on_lab_has_no_notebook(sdc_t08_s10b_examples_dir: Path) -> None:
    """Station 10b is a hands_on_lab and intentionally contains no notebook.ipynb."""
    station_dir = sdc_t08_s10b_examples_dir.parent
    assert not (station_dir / "notebook.ipynb").exists()
