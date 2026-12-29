"""Proof-of-Build checkpoint suite for Track 08 / Station 17: Reliability & Disaster Recovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any

STATION_DIR = Path(__file__).resolve().parent.parent


def test_fast_burn_page_and_math_exactness(sdc_t08_s17_mod: Any) -> None:
    """14.4x over 1h AND 5m consumes exactly 2% of the 30-day budget and triggers PAGE_SEV1."""
    res = sdc_t08_s17_mod.evaluate_error_budget_burn(
        slo_target=0.999,
        observed_error_rate_5m=0.0144,
        observed_error_rate_1h=0.0144,
        observed_error_rate_30m=0.002,
        observed_error_rate_6h=0.002,
    )
    assert res.severity == "PAGE_SEV1"
    assert res.fast_page_triggered is True
    assert res.budget_consumed_1h_pct == 2.0
    assert res.hours_to_exhaustion_1h == 50.0
    assert res.release_freeze_recommended is True


def test_slow_burn_ticket_6h_and_30m(sdc_t08_s17_mod: Any) -> None:
    """6.0x over 6h AND 30m consumes 5% of the 30-day budget and triggers TICKET_SEV2."""
    res = sdc_t08_s17_mod.evaluate_error_budget_burn(
        slo_target=0.999,
        observed_error_rate_5m=0.006,
        observed_error_rate_1h=0.006,
        observed_error_rate_30m=0.006,
        observed_error_rate_6h=0.006,
    )
    assert res.severity == "TICKET_SEV2"
    assert res.fast_page_triggered is False
    assert res.slow_ticket_triggered is True
    assert res.budget_consumed_6h_pct == 5.0


def test_paired_short_window_prevents_stale_flapping(sdc_t08_s17_mod: Any) -> None:
    """When long 1h/6h windows remain elevated after mitigation, clean 5m/30m windows suppress paging."""
    res = sdc_t08_s17_mod.evaluate_error_budget_burn(
        slo_target=0.999,
        observed_error_rate_5m=0.0,
        observed_error_rate_1h=0.020,
        observed_error_rate_30m=0.0,
        observed_error_rate_6h=0.009,
    )
    assert res.severity == "OK"
    assert res.fast_page_triggered is False
    assert res.slow_ticket_triggered is False
    assert res.stale_incident_suppressed is True


def test_monthly_budget_exhaustion_triggers_release_freeze(sdc_t08_s17_mod: Any) -> None:
    res = sdc_t08_s17_mod.evaluate_error_budget_burn(
        slo_target=0.999,
        observed_error_rate_5m=0.0,
        observed_error_rate_1h=0.0,
        observed_error_rate_30m=0.0,
        observed_error_rate_6h=0.0,
        monthly_budget_consumed_pct=100.0,
    )
    assert res.severity == "OK"
    assert res.release_freeze_recommended is True


def test_prometheus_rule_manifest_passes_pyyaml_and_pydantic(sdc_t08_s17_mod: Any) -> None:
    yaml_path = STATION_DIR / "examples" / "k8s" / "prometheus-slo-rules.yaml"
    assert yaml_path.is_file()
    audit = sdc_t08_s17_mod.audit_prometheus_rule_manifest(yaml_path.read_text(encoding="utf-8"))
    assert audit["passed"] is True
    assert audit["has_fast_paired"] is True
    assert audit["has_slow_paired"] is True
    assert "MLInferenceErrorBudgetFastBurn" in audit["alert_names"]
    assert "MLInferenceErrorBudgetSlowBurn" in audit["alert_names"]


def test_prometheus_rule_audit_rejects_unpaired_single_window(sdc_t08_s17_mod: Any) -> None:
    bad_yaml = """
apiVersion: monitoring.coreos.com/v1
kind: PrometheusRule
metadata:
  name: broken-rules
spec:
  groups:
    - name: broken
      rules:
        - alert: SingleWindowFlapper
          expr: slo:ml_inference_error_ratio:rate1h > (14.4 * 0.001)
          labels:
            severity: page
          annotations:
            summary: "Unpaired alert"
            runbook_url: "https://sre.google/workbook/alerting-on-slos/"
"""
    audit = sdc_t08_s17_mod.audit_prometheus_rule_manifest(bad_yaml)
    assert audit["passed"] is False
    assert any("missing_paired_and_window" in v for v in audit["violations"])


def test_virtual_clock_circuit_breaker_failover_and_auto_recovery(sdc_t08_s17_mod: Any) -> None:
    clock = sdc_t08_s17_mod.VirtualClock(100.0)
    b1 = sdc_t08_s17_mod.RegionCircuitBreaker("me-central-1", clock, failure_threshold=2, recovery_timeout_s=20.0)
    b2 = sdc_t08_s17_mod.RegionCircuitBreaker("eu-west-1", clock, failure_threshold=2, recovery_timeout_s=20.0)
    router = sdc_t08_s17_mod.MultiRegionFailoverRouter(
        regions=[
            sdc_t08_s17_mod.RegionEndpoint("me-central-1", 0.8, 0.0, 0.0, b1),
            sdc_t08_s17_mod.RegionEndpoint("eu-west-1", 0.2, 4.0, 15.0, b2),
        ],
        mode="active_passive",
    )

    assert router.select_region()["selected_region"] == "me-central-1"
    b1.record_failure()
    b1.record_failure()
    assert b1.current_state() == "OPEN"

    fo = router.select_region()
    assert fo["selected_region"] == "eu-west-1"
    assert fo["failover_triggered"] is True
    assert fo["dr_sla_met"] is True

    # Before cooldown expires, primary stays OPEN
    clock.advance(10.0)
    assert b1.current_state() == "OPEN"

    # After cooldown expires, primary enters HALF_OPEN and recovers after 2 successes
    clock.advance(15.0)
    assert b1.current_state() == "HALF_OPEN"
    b1.record_success()
    b1.record_success()
    assert b1.current_state() == "CLOSED"
    assert router.select_region()["selected_region"] == "me-central-1"


def test_weighted_failover_shifts_all_traffic_when_primary_opens(sdc_t08_s17_mod: Any) -> None:
    clock = sdc_t08_s17_mod.VirtualClock(0.0)
    b1 = sdc_t08_s17_mod.RegionCircuitBreaker("me-central-1", clock, failure_threshold=2)
    b2 = sdc_t08_s17_mod.RegionCircuitBreaker("eu-west-1", clock, failure_threshold=2)
    router = sdc_t08_s17_mod.MultiRegionFailoverRouter(
        regions=[
            sdc_t08_s17_mod.RegionEndpoint("me-central-1", 0.7, 0.0, 0.0, b1),
            sdc_t08_s17_mod.RegionEndpoint("eu-west-1", 0.3, 3.5, 12.0, b2),
        ],
        mode="weighted",
        rng_seed=7,
    )
    picks_healthy = {router.select_region()["selected_region"] for _ in range(30)}
    assert picks_healthy == {"me-central-1", "eu-west-1"}

    b1.record_failure()
    b1.record_failure()
    picks_after_outage = {router.select_region()["selected_region"] for _ in range(15)}
    assert picks_after_outage == {"eu-west-1"}


def test_canary_rollback_and_promotion(sdc_t08_s17_mod: Any) -> None:
    bad = sdc_t08_s17_mod.run_canary_rollback_drill(
        stages=[(5, 0.004, 120.0), (25, 0.018, 220.0), (100, 0.025, 260.0)]
    )
    assert bad["rolled_back"] is True
    assert bad["final_canary_pct"] == 0
    assert len(bad["stages"]) == 2

    good = sdc_t08_s17_mod.run_canary_rollback_drill(
        stages=[(5, 0.002, 110.0), (25, 0.003, 125.0), (100, 0.004, 135.0)]
    )
    assert good["rolled_back"] is False
    assert good["final_canary_pct"] == 100


def test_sqlite_registry_backup_restore_drill_proves_rpo_zero(
    sdc_t08_s17_mod: Any, tmp_path: Path
) -> None:
    res = sdc_t08_s17_mod.run_sqlite_registry_dr_drill(tmp_path / "sqlite_ok")
    assert res["primary_corruption_detected"] is True
    assert res["restored_integrity_check"] == "ok"
    assert res["rpo_lost_rows"] == 0
    assert res["restored_aliases"] == {"rollback": "v1.0", "champion": "v1.1"}
    assert res["sha256_verified"] is True
    assert res["drill_passed"] is True


def test_sqlite_registry_dr_detects_tampered_artifact_sha256(
    sdc_t08_s17_mod: Any, tmp_path: Path
) -> None:
    res = sdc_t08_s17_mod.run_sqlite_registry_dr_drill(
        tmp_path / "sqlite_tamper", simulate_artifact_tamper=True
    )
    assert res["sha256_verified"] is False
    assert "fraud_v1_1.bin" in res["sha256_mismatches"]
    assert res["drill_passed"] is False


def test_end_to_end_station17_lab_passes(sdc_t08_s17_lab_result: dict[str, Any]) -> None:
    assert sdc_t08_s17_lab_result["prometheus_rule_audit"]["passed"] is True
    assert sdc_t08_s17_lab_result["sqlite_dr"]["drill_passed"] is True
    assert sdc_t08_s17_lab_result["recovered_step"]["selected_region"] == "me-central-1"
