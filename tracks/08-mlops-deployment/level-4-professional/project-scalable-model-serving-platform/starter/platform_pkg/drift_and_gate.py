"""Tie-safe scipy KS + 10-quantile PSI drift detection and Policy-as-Code release gate."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.stats import ks_2samp

from .models import DriftEvaluateResponse, ReleaseGateRequest, ReleaseGateResponse
from .registry import IsolatedPlatformRegistry

ALLOWED_PDPL_REGIONS = {"me-central-1", "sa-riyadh-1", "ksa-onprem"}


def compute_psi_10_quantiles(reference: list[float], production: list[float], *, eps: float = 1e-6) -> float:
    """Compute tie-safe Population Stability Index across up to 10 reference quantile bins."""
    ref_arr = np.asarray(reference, dtype=np.float64)
    prod_arr = np.asarray(production, dtype=np.float64)
    quantiles = np.linspace(0.0, 1.0, 11)
    edges = np.unique(np.quantile(ref_arr, quantiles))
    if len(edges) < 3:
        edges = np.linspace(float(ref_arr.min()) - eps, float(ref_arr.max()) + eps, 6)
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_arr, bins=edges)
    prod_counts, _ = np.histogram(prod_arr, bins=edges)
    ref_pct = np.clip(ref_counts / max(1, ref_counts.sum()), eps, 1.0)
    prod_pct = np.clip(prod_counts / max(1, prod_counts.sum()), eps, 1.0)
    psi = float(np.sum((prod_pct - ref_pct) * np.log(prod_pct / ref_pct)))
    return round(max(0.0, psi), 6)


def evaluate_feature_drift(
    feature_name: str,
    reference_values: list[float],
    production_values: list[float],
) -> DriftEvaluateResponse:
    """Run tie-safe scipy.stats.ks_2samp and 10-quantile PSI to classify HEALTHY / WARNING / CRITICAL."""
    psi = compute_psi_10_quantiles(reference_values, production_values)
    ks_res = ks_2samp(reference_values, production_values, method="asymp")
    ks_stat = round(float(ks_res.statistic), 6)
    ks_pval = round(float(ks_res.pvalue), 6)

    status: Literal["HEALTHY", "WARNING", "CRITICAL"] = "HEALTHY"
    if psi >= 0.25 or (ks_stat >= 0.20 and ks_pval < 0.01):
        status = "CRITICAL"
    elif psi >= 0.10 or (ks_stat >= 0.12 and ks_pval < 0.05):
        status = "WARNING"

    return DriftEvaluateResponse(
        feature_name=feature_name,
        psi=psi,
        ks_statistic=ks_stat,
        ks_pvalue=ks_pval,
        status=status,
    )


def evaluate_and_promote_release(
    req: ReleaseGateRequest,
    registry: IsolatedPlatformRegistry,
) -> ReleaseGateResponse:
    """Run 5-point Policy-as-Code release gate and promote @challenger -> @champion if approved."""
    blockers: list[str] = []
    if req.candidate_f1 < (req.prod_f1 - 0.005):
        blockers.append("golden_eval_regression")

    sha_ok = registry.verify_version_integrity(req.candidate_version)
    if not sha_ok:
        blockers.append("artifact_safetensors_sha256_integrity")

    if req.critical_cves > 0:
        blockers.append("trivy_critical_cves")

    if req.baseline_psi > 0.10 or req.ks_statistic > 0.12:
        blockers.append("drift_threshold_exceeded")

    if req.pdpl_region not in ALLOWED_PDPL_REGIONS:
        blockers.append("pdpl_residency_violation")

    if not req.rollback_target_version or req.rollback_target_version == req.candidate_version:
        blockers.append("invalid_rollback_target")

    approved = len(blockers) == 0
    promoted = False
    if approved and req.promote_if_approved:
        champ, rb = registry.promote_challenger_to_champion(req.candidate_version)
        promoted = True
    else:
        champ = registry.get_alias_version("champion")
        rb = registry.get_alias_version("rollback")

    return ReleaseGateResponse(
        candidate_version=req.candidate_version,
        decision="APPROVE" if approved else "BLOCK",
        blockers=blockers,
        promoted_to_champion=promoted,
        champion_version=champ,
        rollback_version=rb,
        artifact_sha256_verified=sha_ok,
    )
