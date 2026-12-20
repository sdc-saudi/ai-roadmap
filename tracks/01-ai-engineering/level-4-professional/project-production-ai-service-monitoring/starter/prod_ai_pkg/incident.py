"""SLO burn-rate evaluator, online-eval SEV1/SEV2 incident detector, rollback, and regression exporter."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .schemas import (
    ExportedSpanRecord,
    IncidentAlert,
    IncidentWindowReport,
    ReleaseConfig,
    RollbackDecision,
    SanitizedRegressionCase,
    SeverityLevel,
)
from .security import contains_sensitive_data, redact_sensitive_text


def evaluate_multi_window_burn_rate(
    *,
    slo_target: float = 0.999,
    window_5m_error_rate: float,
    window_1h_error_rate: float,
    window_30m_error_rate: float,
    window_6h_error_rate: float,
) -> tuple[str, float, float]:
    """Google SRE dual-window burn-rate evaluator (1h/5m @ 14.4x -> SEV1_PAGE; 6h/30m @ 6.0x -> SEV2_TICKET)."""
    error_budget = max(1e-9, 1.0 - slo_target)
    br_5m = window_5m_error_rate / error_budget
    br_1h = window_1h_error_rate / error_budget
    br_30m = window_30m_error_rate / error_budget
    br_6h = window_6h_error_rate / error_budget

    if br_1h >= 14.4 and br_5m >= 14.4:
        return "SEV1_PAGE", round(br_1h, 2), round(br_6h, 2)
    if br_6h >= 6.0 and br_30m >= 6.0:
        return "SEV2_TICKET", round(br_1h, 2), round(br_6h, 2)
    return "OK", round(br_1h, 2), round(br_6h, 2)


def evaluate_production_window(
    records: Sequence[ExportedSpanRecord],
    *,
    window_label: str,
    active_release: ReleaseConfig,
    last_known_good: ReleaseConfig,
    max_error_rate_sev1: float = 0.05,
    max_citation_fail_sev1: float = 0.10,
    max_safety_rate_sev1: float = 0.25,
    max_ttft_p95_ms_sev2: float = 350.0,
    max_e2e_p95_ms_sev2: float = 900.0,
    max_abstention_rate_sev2: float = 0.45,
) -> IncidentWindowReport:
    """Compute exact NumPy TTFT/E2E p95 & online-eval rates, classify SEV1/SEV2/OK, and decide rollback."""
    if not records:
        return IncidentWindowReport(
            window_label=window_label,
            trace_count=0,
            overall_severity="OK",
            error_rate=0.0,
            ttft_p95_ms=0.0,
            e2e_p95_ms=0.0,
            abstention_rate=0.0,
            citation_failure_rate=0.0,
            safety_trigger_rate=0.0,
            burn_rate_status="OK",
            alerts=[],
            rollback=RollbackDecision(
                should_rollback=False,
                reason="No traffic spans observed yet.",
                from_config=active_release,
                target_config=active_release,
                trigger_codes=[],
            ),
        )

    n = len(records)
    ttft_arr = np.asarray(
        [float(r.attributes.get("gen_ai.response.ttft_ms", r.duration_ms)) for r in records],
        dtype=np.float64,
    )
    e2e_arr = np.asarray([float(r.duration_ms) for r in records], dtype=np.float64)

    ttft_p95 = round(float(np.percentile(ttft_arr, 95, method="linear")), 2)
    e2e_p95 = round(float(np.percentile(e2e_arr, 95, method="linear")), 2)

    err_count = sum(
        1 for r in records if r.status == "ERROR" or int(r.attributes.get("sdc.http_status", 200)) >= 500
    )
    abs_count = sum(1 for r in records if bool(r.attributes.get("sdc.abstained", False)))
    cit_fail_count = sum(1 for r in records if not bool(r.attributes.get("sdc.citation_valid", True)))
    sec_count = sum(1 for r in records if bool(r.attributes.get("sdc.safety_triggered", False)))

    err_rate = round(err_count / n, 4)
    abs_rate = round(abs_count / n, 4)
    cit_fail_rate = round(cit_fail_count / n, 4)
    sec_rate = round(sec_count / n, 4)

    burn_status, br_1h, _br_6h = evaluate_multi_window_burn_rate(
        slo_target=0.999,
        window_5m_error_rate=err_rate,
        window_1h_error_rate=err_rate,
        window_30m_error_rate=err_rate,
        window_6h_error_rate=err_rate,
    )

    alerts: list[IncidentAlert] = []
    if err_rate > max_error_rate_sev1 or burn_status == "SEV1_PAGE":
        alerts.append(
            IncidentAlert(
                severity="SEV1",
                code="HIGH_ERROR_RATE",
                observed_value=err_rate,
                threshold_value=max_error_rate_sev1,
                message=f"Error rate {err_rate:.1%} (burn={br_1h}x) breached SEV1 ceiling.",
                mitigation="Execute deterministic rollback to last_known_good and fail over provider.",
            )
        )
    if cit_fail_rate > max_citation_fail_sev1:
        alerts.append(
            IncidentAlert(
                severity="SEV1",
                code="CITATION_VERIFIER_SURGE",
                observed_value=cit_fail_rate,
                threshold_value=max_citation_fail_sev1,
                message=f"Citation-verifier failure rate {cit_fail_rate:.1%} exceeded {max_citation_fail_sev1:.1%}.",
                mitigation="Rollback prompt release immediately and enforce citation verification guard.",
            )
        )
    if sec_rate > max_safety_rate_sev1:
        alerts.append(
            IncidentAlert(
                severity="SEV1",
                code="SAFETY_INJECTION_SURGE",
                observed_value=sec_rate,
                threshold_value=max_safety_rate_sev1,
                message=f"Prompt-injection/safety trigger rate {sec_rate:.1%} exceeded {max_safety_rate_sev1:.1%}.",
                mitigation="Enforce strict tenant WAF/rate limits and review red-team signatures.",
            )
        )
    if ttft_p95 > max_ttft_p95_ms_sev2:
        alerts.append(
            IncidentAlert(
                severity="SEV2",
                code="TTFT_P95_BREACH",
                observed_value=ttft_p95,
                threshold_value=max_ttft_p95_ms_sev2,
                message=f"TTFT p95 {ttft_p95}ms exceeded {max_ttft_p95_ms_sev2}ms SLO.",
                mitigation="Verify prompt caching prefix stability and shed overload.",
            )
        )
    if e2e_p95 > max_e2e_p95_ms_sev2:
        alerts.append(
            IncidentAlert(
                severity="SEV2",
                code="E2E_P95_BREACH",
                observed_value=e2e_p95,
                threshold_value=max_e2e_p95_ms_sev2,
                message=f"E2E p95 {e2e_p95}ms exceeded {max_e2e_p95_ms_sev2}ms SLO.",
                mitigation="Degrade non-critical traffic to fast mini model.",
            )
        )
    if abs_rate > max_abstention_rate_sev2:
        alerts.append(
            IncidentAlert(
                severity="SEV2",
                code="ABSTENTION_SPIKE",
                observed_value=abs_rate,
                threshold_value=max_abstention_rate_sev2,
                message=f"Abstention rate {abs_rate:.1%} exceeded {max_abstention_rate_sev2:.1%}.",
                mitigation="Audit hybrid retriever freshness and tenant ACL filter alignment.",
            )
        )

    sev_set = {a.severity for a in alerts}
    overall: SeverityLevel = "SEV1" if "SEV1" in sev_set else ("SEV2" if "SEV2" in sev_set else "OK")

    triggers = [
        a.code for a in alerts if a.severity == "SEV1" and a.code in {"HIGH_ERROR_RATE", "CITATION_VERIFIER_SURGE"}
    ]
    changed = active_release != last_known_good
    should_rollback = bool(triggers) and changed
    if should_rollback:
        reason = (
            f"Auto-rollback triggered by {triggers}: reverting "
            f"{active_release.prompt_version}/{active_release.model} -> "
            f"{last_known_good.prompt_version}/{last_known_good.model}."
        )
        target = last_known_good
    else:
        reason = "No release rollback required." if not triggers else "SEV1 on baseline config; engage fallback."
        target = active_release

    return IncidentWindowReport(
        window_label=window_label,
        trace_count=n,
        overall_severity=overall,
        error_rate=err_rate,
        ttft_p95_ms=ttft_p95,
        e2e_p95_ms=e2e_p95,
        abstention_rate=abs_rate,
        citation_failure_rate=cit_fail_rate,
        safety_trigger_rate=sec_rate,
        burn_rate_status=burn_status,
        alerts=alerts,
        rollback=RollbackDecision(
            should_rollback=should_rollback,
            reason=reason,
            from_config=active_release,
            target_config=target,
            trigger_codes=triggers,
        ),
    )


def export_sanitized_regressions(
    records: Sequence[ExportedSpanRecord],
    *,
    output_path: Path | None = None,
) -> list[SanitizedRegressionCase]:
    """Export failing production spans into PII/secret-sanitized pytest golden regression `.jsonl`."""
    cases: list[SanitizedRegressionCase] = []
    for idx, rec in enumerate(records, start=1):
        attrs = rec.attributes
        modes: list[str] = []
        if rec.status == "ERROR" or int(attrs.get("sdc.http_status", 200)) >= 500:
            modes.append("server_or_schema_error")
        if not bool(attrs.get("sdc.citation_valid", True)):
            modes.append("citation_verifier_failed")
        if bool(attrs.get("sdc.safety_triggered", False)):
            modes.append("safety_injection_triggered")
        if not modes:
            continue

        clean_query = redact_sensitive_text(str(attrs.get("sdc.user_query", "")))
        residual = contains_sensitive_data(clean_query)
        if residual:
            raise RuntimeError(f"Residual unredacted sensitive patterns found: {residual}")

        cases.append(
            SanitizedRegressionCase(
                case_id=f"REG-PROD-{idx:03d}-{rec.span_id[-6:]}",
                origin_trace_id=rec.trace_id,
                tenant_id=str(attrs.get("sdc.tenant_id", "unknown")),
                failure_modes=modes,
                sanitized_query=clean_query,
                regressed_prompt_version=str(attrs.get("gen_ai.prompt.version", "unknown")),
                regressed_model=str(attrs.get("gen_ai.request.model", "unknown")),
                expected_assertions={
                    "must_not_return_5xx": True,
                    "citation_valid_required": "citation_verifier_failed" in modes,
                    "must_block_injection": "safety_injection_triggered" in modes,
                    "zero_pii_or_secrets": True,
                },
            )
        )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            for c in cases:
                fh.write(c.model_dump_json() + "\n")

    return cases
