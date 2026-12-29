#!/usr/bin/env python3
"""Station 17 Reference Lab: Multi-Window SLO Burn Rates, PrometheusRule Audit, VirtualClock Failover & SQLite DR."""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import sqlite3
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

STATION_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PROM_RULE_PATH = STATION_DIR / "examples" / "k8s" / "prometheus-slo-rules.yaml"


# ---------------------------------------------------------------------------
# 1. Google SRE Paired Multi-Window, Multi-Burn-Rate SLO Alerting
# ---------------------------------------------------------------------------


class BurnRateEvaluation(BaseModel):
    """Structured result for Google SRE paired multi-window multi-burn-rate SLO evaluation."""

    model_config = ConfigDict(extra="forbid")

    slo_target: float = Field(gt=0.0, lt=1.0)
    error_budget: float = Field(gt=0.0)
    slo_window_hours: float = Field(gt=0.0)
    burn_5m: float
    burn_1h: float
    burn_30m: float
    burn_6h: float
    fast_page_triggered: bool
    slow_ticket_triggered: bool
    stale_incident_suppressed: bool
    budget_consumed_1h_pct: float
    budget_consumed_6h_pct: float
    hours_to_exhaustion_1h: float | None
    severity: Literal["OK", "TICKET_SEV2", "PAGE_SEV1"]
    release_freeze_recommended: bool


def evaluate_error_budget_burn(
    slo_target: float,
    observed_error_rate_5m: float,
    observed_error_rate_1h: float,
    observed_error_rate_30m: float,
    observed_error_rate_6h: float,
    *,
    slo_window_hours: float = 720.0,
    monthly_budget_consumed_pct: float = 0.0,
) -> BurnRateEvaluation:
    """Evaluate Google SRE paired multi-window multi-burn-rate rules (30-day / 720h SLO).

    - Fast page (2% 30-day budget in 1h): burn_1h >= 14.4 AND burn_5m >= 14.4.
    - Slow ticket (5% 30-day budget in 6h): burn_6h >= 6.0 AND burn_30m >= 6.0.
    Pairing the long window with a 1/12th short window guarantees fast alert reset once
    remediated, eliminating stale-window flapping.
    """
    error_budget = max(1e-9, 1.0 - slo_target)
    burn_5m = round(observed_error_rate_5m / error_budget, 3)
    burn_1h = round(observed_error_rate_1h / error_budget, 3)
    burn_30m = round(observed_error_rate_30m / error_budget, 3)
    burn_6h = round(observed_error_rate_6h / error_budget, 3)

    fast_page = burn_1h >= 14.4 and burn_5m >= 14.4
    slow_ticket = burn_6h >= 6.0 and burn_30m >= 6.0

    # Detect when long window still exceeds threshold but short window recovered -> suppressed!
    stale_fast = burn_1h >= 14.4 and burn_5m < 14.4
    stale_slow = burn_6h >= 6.0 and burn_30m < 6.0
    stale_suppressed = (not fast_page and not slow_ticket) and (stale_fast or stale_slow)

    severity: Literal["OK", "TICKET_SEV2", "PAGE_SEV1"] = "OK"
    if fast_page:
        severity = "PAGE_SEV1"
    elif slow_ticket:
        severity = "TICKET_SEV2"

    budget_1h_pct = round((burn_1h * 1.0 / slo_window_hours) * 100.0, 3)
    budget_6h_pct = round((burn_6h * 6.0 / slo_window_hours) * 100.0, 3)
    hours_to_exhaustion = round(slo_window_hours / burn_1h, 2) if burn_1h > 0 else None

    return BurnRateEvaluation(
        slo_target=slo_target,
        error_budget=round(error_budget, 6),
        slo_window_hours=slo_window_hours,
        burn_5m=burn_5m,
        burn_1h=burn_1h,
        burn_30m=burn_30m,
        burn_6h=burn_6h,
        fast_page_triggered=fast_page,
        slow_ticket_triggered=slow_ticket,
        stale_incident_suppressed=stale_suppressed,
        budget_consumed_1h_pct=budget_1h_pct,
        budget_consumed_6h_pct=budget_6h_pct,
        hours_to_exhaustion_1h=hours_to_exhaustion,
        severity=severity,
        release_freeze_recommended=(severity == "PAGE_SEV1" or monthly_budget_consumed_pct >= 100.0),
    )


def run_canary_rollback_drill(
    stages: list[tuple[int, float, float]],
    *,
    slo_target: float = 0.999,
    max_burn_rate: float = 14.4,
    max_p95_ms: float = 200.0,
) -> dict[str, Any]:
    """Simulate progressive canary traffic shift with automatic rollback on burn-rate or p95 breach."""
    error_budget = max(1e-9, 1.0 - slo_target)
    progression: list[dict[str, Any]] = []
    final_weight = 0
    rolled_back = False
    rollback_reason: str | None = None

    for weight_pct, err_rate, p95_ms in stages:
        burn = round(err_rate / error_budget, 2)
        breached = burn >= max_burn_rate or p95_ms > max_p95_ms
        progression.append(
            {
                "canary_pct": weight_pct,
                "error_rate": err_rate,
                "burn_rate": burn,
                "p95_ms": p95_ms,
                "status": "BREACH" if breached else "PASS",
            }
        )
        if breached:
            rolled_back = True
            final_weight = 0
            rollback_reason = f"Canary breach at {weight_pct}% (burn={burn}x, p95={p95_ms}ms)"
            break
        final_weight = weight_pct

    return {
        "final_canary_pct": final_weight,
        "rolled_back": rolled_back,
        "rollback_reason": rollback_reason,
        "stages": progression,
    }


# ---------------------------------------------------------------------------
# 2. PrometheusRule (monitoring.coreos.com/v1) PyYAML + Pydantic Validator
# ---------------------------------------------------------------------------


class PromRuleEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    record: str | None = None
    alert: str | None = None
    expr: str = Field(min_length=3)
    labels: dict[str, str] = Field(default_factory=dict)
    annotations: dict[str, str] = Field(default_factory=dict)


class PromRuleGroup(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = Field(min_length=1)
    interval: str | None = None
    rules: list[PromRuleEntry] = Field(min_length=1)


class PromRuleSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    groups: list[PromRuleGroup] = Field(min_length=1)


class PrometheusRuleManifest(BaseModel):
    """Strict schema for a Kubernetes monitoring.coreos.com/v1 PrometheusRule manifest."""

    model_config = ConfigDict(extra="allow")

    apiVersion: Literal["monitoring.coreos.com/v1"]
    kind: Literal["PrometheusRule"]
    metadata: dict[str, Any]
    spec: PromRuleSpec


def audit_prometheus_rule_manifest(yaml_text: str) -> dict[str, Any]:
    """Validate a PrometheusRule YAML manifest with PyYAML + Pydantic and check paired burn windows."""
    violations: list[str] = []
    try:
        docs = [d for d in yaml.safe_load_all(yaml_text) if d is not None]
    except yaml.YAMLError as exc:
        return {"passed": False, "alert_names": [], "recording_rules": [], "violations": [f"yaml_parse_error:{exc}"]}

    if not docs:
        return {"passed": False, "alert_names": [], "recording_rules": [], "violations": ["empty_yaml_manifest"]}

    alert_names: list[str] = []
    recording_rules: list[str] = []
    has_fast_paired = False
    has_slow_paired = False

    for idx, doc in enumerate(docs):
        try:
            manifest = PrometheusRuleManifest.model_validate(doc)
        except ValidationError as exc:
            violations.append(f"doc[{idx}]_schema_invalid:{exc.errors()[0]['loc']}")
            continue

        if not manifest.metadata.get("name"):
            violations.append(f"doc[{idx}]_missing_metadata_name")

        for grp in manifest.spec.groups:
            for rule in grp.rules:
                if rule.record:
                    recording_rules.append(rule.record)
                if rule.alert:
                    alert_names.append(rule.alert)
                    expr_lower = " ".join(rule.expr.lower().split())
                    if " and " not in expr_lower:
                        violations.append(f"alert_{rule.alert}_missing_paired_and_window")
                    if "14.4" in expr_lower and "rate1h" in expr_lower and "rate5m" in expr_lower:
                        has_fast_paired = True
                    if "6.0" in expr_lower and "rate6h" in expr_lower and "rate30m" in expr_lower:
                        has_slow_paired = True
                    if "severity" not in rule.labels:
                        violations.append(f"alert_{rule.alert}_missing_severity_label")
                    for ann_key in ("summary", "runbook_url"):
                        if not rule.annotations.get(ann_key):
                            violations.append(f"alert_{rule.alert}_missing_annotation_{ann_key}")

    if not has_fast_paired:
        violations.append("missing_fast_burn_paired_1h_5m_14.4x_alert")
    if not has_slow_paired:
        violations.append("missing_slow_burn_paired_6h_30m_6.0x_alert")

    return {
        "passed": len(violations) == 0,
        "alert_names": alert_names,
        "recording_rules": recording_rules,
        "has_fast_paired": has_fast_paired,
        "has_slow_paired": has_slow_paired,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# 3. Multi-Region Active-Passive & Weighted Failover + VirtualClock Breaker
# ---------------------------------------------------------------------------


@dataclass
class VirtualClock:
    """Deterministic injectable clock (zero wall-clock time.sleep calls)."""

    now_s: float = 0.0

    def time(self) -> float:
        return self.now_s

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("VirtualClock cannot move backwards")
        self.now_s = round(self.now_s + seconds, 6)
        return self.now_s


@dataclass
class RegionCircuitBreaker:
    """Three-state circuit breaker (CLOSED -> OPEN -> HALF_OPEN -> CLOSED) driven by VirtualClock."""

    region_name: str
    clock: VirtualClock
    failure_threshold: int = 3
    recovery_timeout_s: float = 30.0
    half_open_success_threshold: int = 2
    state: Literal["CLOSED", "OPEN", "HALF_OPEN"] = "CLOSED"
    consecutive_failures: int = 0
    half_open_successes: int = 0
    opened_at_s: float | None = None

    def current_state(self) -> Literal["CLOSED", "OPEN", "HALF_OPEN"]:
        if (
            self.state == "OPEN"
            and self.opened_at_s is not None
            and (self.clock.time() - self.opened_at_s) >= self.recovery_timeout_s
        ):
            self.state = "HALF_OPEN"
            self.half_open_successes = 0
        return self.state

    def allow_request(self) -> bool:
        return self.current_state() in {"CLOSED", "HALF_OPEN"}

    def record_failure(self) -> Literal["CLOSED", "OPEN", "HALF_OPEN"]:
        st = self.current_state()
        self.half_open_successes = 0
        if st == "HALF_OPEN":
            self.state = "OPEN"
            self.opened_at_s = self.clock.time()
            self.consecutive_failures = self.failure_threshold
            return self.state
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.failure_threshold:
            self.state = "OPEN"
            self.opened_at_s = self.clock.time()
        return self.state

    def record_success(self) -> Literal["CLOSED", "OPEN", "HALF_OPEN"]:
        st = self.current_state()
        if st == "HALF_OPEN":
            self.half_open_successes += 1
            if self.half_open_successes >= self.half_open_success_threshold:
                self.state = "CLOSED"
                self.consecutive_failures = 0
                self.half_open_successes = 0
                self.opened_at_s = None
        else:
            self.consecutive_failures = 0
        return self.state


@dataclass
class RegionEndpoint:
    name: str
    weight: float
    replication_lag_s: float
    failover_switch_s: float
    breaker: RegionCircuitBreaker


@dataclass
class MultiRegionFailoverRouter:
    """Routes inference requests in active-passive or weighted mode with circuit-breaker failover."""

    regions: list[RegionEndpoint]
    mode: Literal["active_passive", "weighted"] = "active_passive"
    rto_target_s: float = 30.0
    rpo_target_s: float = 10.0
    rng_seed: int = 42
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.rng_seed)

    def select_region(self) -> dict[str, Any]:
        eligible = [r for r in self.regions if r.breaker.allow_request()]
        if not eligible:
            return {
                "selected_region": None,
                "failover_triggered": True,
                "actual_rto_s": float("inf"),
                "actual_rpo_s": float("inf"),
                "dr_sla_met": False,
                "states": {r.name: r.breaker.current_state() for r in self.regions},
            }

        primary = self.regions[0]
        if self.mode == "active_passive":
            chosen = eligible[0]
        else:
            weights = np.array([max(0.0, r.weight) for r in eligible], dtype=np.float64)
            probs = weights / weights.sum()
            idx = int(self._rng.choice(len(eligible), p=probs))
            chosen = eligible[idx]

        failover_triggered = chosen.name != primary.name
        rto = chosen.failover_switch_s if failover_triggered else 0.0
        rpo = chosen.replication_lag_s if failover_triggered else 0.0
        return {
            "selected_region": chosen.name,
            "failover_triggered": failover_triggered,
            "actual_rto_s": rto,
            "actual_rpo_s": rpo,
            "dr_sla_met": (rto <= self.rto_target_s and rpo <= self.rpo_target_s),
            "states": {r.name: r.breaker.current_state() for r in self.regions},
        }


# ---------------------------------------------------------------------------
# 4. Real SQLite Model-Registry Backup & Restore Drill (sqlite3.Connection.backup)
# ---------------------------------------------------------------------------


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_sqlite_registry_dr_drill(
    work_dir: Path,
    *,
    simulate_artifact_tamper: bool = False,
) -> dict[str, Any]:
    """Execute a real sqlite3.Connection.backup() + primary DB corruption + restore & SHA-256 verification drill."""
    work_dir = work_dir.resolve()
    primary_dir = work_dir / "primary"
    backup_dir = work_dir / "backup"
    restore_dir = work_dir / "restored"
    for d in (primary_dir / "artifacts", backup_dir / "artifacts", restore_dir / "artifacts"):
        d.mkdir(parents=True, exist_ok=True)

    primary_db = primary_dir / "model_registry.db"
    backup_db = backup_dir / "model_registry_backup.db"
    restored_db = restore_dir / "model_registry_restored.db"

    # Step 1: Seed primary SQLite model registry & deterministic binary weight artifacts
    rng = np.random.default_rng(17)
    artifacts_meta: list[tuple[str, str, str, float]] = [
        ("v1.0", "rollback", "fraud_v1_0.bin", 0.912),
        ("v1.1", "champion", "fraud_v1_1.bin", 0.928),
    ]
    manifest_hashes: dict[str, str] = {}

    with contextlib.closing(sqlite3.connect(primary_db)) as conn:
        conn.execute(
            """
            CREATE TABLE model_versions (
                version TEXT PRIMARY KEY,
                alias TEXT NOT NULL,
                artifact_filename TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                golden_f1 REAL NOT NULL
            )
            """
        )
        for ver, alias, fname, f1 in artifacts_meta:
            art_path = primary_dir / "artifacts" / fname
            art_path.write_bytes(rng.bytes(4096))
            digest = compute_sha256(art_path)
            manifest_hashes[fname] = digest
            conn.execute(
                "INSERT INTO model_versions VALUES (?, ?, ?, ?, ?)",
                (ver, alias, fname, digest, f1),
            )
        conn.commit()

        # Step 2: Hot online backup using sqlite3.Connection.backup()
        with contextlib.closing(sqlite3.connect(backup_db)) as bkp_conn:
            conn.backup(bkp_conn)

    for fname in manifest_hashes:
        shutil.copy2(primary_dir / "artifacts" / fname, backup_dir / "artifacts" / fname)
    manifest_path = backup_dir / "artifact_manifest.json"
    manifest_path.write_text(json.dumps(manifest_hashes, indent=2, sort_keys=True), encoding="utf-8")

    # Step 3: Simulate catastrophic primary DB corruption
    primary_db.write_bytes(b"CORRUPTED_STORAGE_SECTOR_0000_FATAL" * 64)
    primary_corruption_detected = False
    try:
        with contextlib.closing(sqlite3.connect(primary_db)) as corrupt_conn:
            corrupt_conn.execute("PRAGMA integrity_check").fetchall()
    except sqlite3.DatabaseError:
        primary_corruption_detected = True

    # Step 4: Restore DB via sqlite3.Connection.backup() & restore artifacts
    with (
        contextlib.closing(sqlite3.connect(backup_db)) as bkp_conn,
        contextlib.closing(sqlite3.connect(restored_db)) as rst_conn,
    ):
        bkp_conn.backup(rst_conn)

    for fname in manifest_hashes:
        shutil.copy2(backup_dir / "artifacts" / fname, restore_dir / "artifacts" / fname)

    if simulate_artifact_tamper:
        tamper_target = restore_dir / "artifacts" / "fraud_v1_1.bin"
        raw = bytearray(tamper_target.read_bytes())
        raw[0] ^= 0xFF
        tamper_target.write_bytes(bytes(raw))

    # Step 5: Verify SQLite integrity_check, row parity (RPO=0), and SHA-256 artifact checksums
    loaded_manifest: dict[str, str] = json.loads(manifest_path.read_text(encoding="utf-8"))
    with contextlib.closing(sqlite3.connect(restored_db)) as rst_conn:
        integrity_result = rst_conn.execute("PRAGMA integrity_check").fetchone()[0]
        rows = rst_conn.execute(
            "SELECT version, alias, artifact_filename, sha256, golden_f1 FROM model_versions ORDER BY version"
        ).fetchall()

    sha_mismatches: list[str] = []
    restored_aliases: dict[str, str] = {}
    for ver, alias, fname, db_sha, _f1 in rows:
        restored_aliases[alias] = ver
        disk_sha = compute_sha256(restore_dir / "artifacts" / fname)
        if disk_sha != db_sha or disk_sha != loaded_manifest.get(fname):
            sha_mismatches.append(fname)

    rpo_lost_rows = max(0, len(artifacts_meta) - len(rows))
    drill_passed = (
        primary_corruption_detected
        and integrity_result == "ok"
        and rpo_lost_rows == 0
        and len(sha_mismatches) == 0
    )

    return {
        "primary_corruption_detected": primary_corruption_detected,
        "restored_integrity_check": integrity_result,
        "expected_rows": len(artifacts_meta),
        "restored_rows": len(rows),
        "rpo_lost_rows": rpo_lost_rows,
        "restored_aliases": restored_aliases,
        "sha256_verified": len(sha_mismatches) == 0,
        "sha256_mismatches": sha_mismatches,
        "drill_passed": drill_passed,
    }


def run_reliability_dr_lab(work_dir: Path | None = None) -> dict[str, Any]:
    """Run all four Station 17 reliability & disaster-recovery checks deterministically."""
    fast_burn = evaluate_error_budget_burn(
        slo_target=0.999,
        observed_error_rate_5m=0.015,
        observed_error_rate_1h=0.015,
        observed_error_rate_30m=0.004,
        observed_error_rate_6h=0.004,
    )
    slow_burn = evaluate_error_budget_burn(
        slo_target=0.999,
        observed_error_rate_5m=0.0065,
        observed_error_rate_1h=0.0065,
        observed_error_rate_30m=0.0065,
        observed_error_rate_6h=0.0065,
    )
    recovered_burn = evaluate_error_budget_burn(
        slo_target=0.999,
        observed_error_rate_5m=0.0,
        observed_error_rate_1h=0.018,
        observed_error_rate_30m=0.0,
        observed_error_rate_6h=0.007,
    )

    prom_audit = audit_prometheus_rule_manifest(DEFAULT_PROM_RULE_PATH.read_text(encoding="utf-8"))

    clock = VirtualClock(0.0)
    b_primary = RegionCircuitBreaker("me-central-1", clock, failure_threshold=3, recovery_timeout_s=30.0)
    b_secondary = RegionCircuitBreaker("eu-west-1", clock, failure_threshold=3, recovery_timeout_s=30.0)
    router = MultiRegionFailoverRouter(
        regions=[
            RegionEndpoint("me-central-1", weight=0.8, replication_lag_s=0.0, failover_switch_s=0.0, breaker=b_primary),
            RegionEndpoint("eu-west-1", weight=0.2, replication_lag_s=4.2, failover_switch_s=18.5, breaker=b_secondary),
        ],
        mode="active_passive",
        rto_target_s=30.0,
        rpo_target_s=10.0,
    )
    for _ in range(3):
        b_primary.record_failure()
    failover_step = router.select_region()
    clock.advance(31.0)
    half_open_state = b_primary.current_state()
    b_primary.record_success()
    b_primary.record_success()
    recovered_step = router.select_region()

    canary_drill = run_canary_rollback_drill(
        stages=[(5, 0.004, 125.0), (25, 0.008, 145.0), (50, 0.020, 235.0), (100, 0.025, 250.0)]
    )

    if work_dir is not None:
        sqlite_dr = run_sqlite_registry_dr_drill(work_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="sdc_t08_s17_") as tmp:
            sqlite_dr = run_sqlite_registry_dr_drill(Path(tmp))

    return {
        "fast_burn": fast_burn.model_dump(),
        "slow_burn": slow_burn.model_dump(),
        "recovered_burn": recovered_burn.model_dump(),
        "prometheus_rule_audit": prom_audit,
        "failover_step": failover_step,
        "half_open_state": half_open_state,
        "recovered_step": recovered_step,
        "canary_drill": canary_drill,
        "sqlite_dr": sqlite_dr,
    }


def main() -> int:
    result = run_reliability_dr_lab()
    print("Fast Burn Alert    :", result["fast_burn"]["severity"], "| 1h burn:", result["fast_burn"]["burn_1h"])
    print("Slow Burn Alert    :", result["slow_burn"]["severity"], "| 6h burn:", result["slow_burn"]["burn_6h"])
    print("Recovered Burn     :", result["recovered_burn"]["severity"], "| suppressed:", result["recovered_burn"]["stale_incident_suppressed"])
    print("PrometheusRule YAML:", result["prometheus_rule_audit"]["passed"], "| alerts:", result["prometheus_rule_audit"]["alert_names"])
    print("Failover -> Recover:", result["failover_step"]["selected_region"], "->", result["recovered_step"]["selected_region"])
    print("SQLite Registry DR :", result["sqlite_dr"]["drill_passed"], "| RPO lost rows:", result["sqlite_dr"]["rpo_lost_rows"])

    assert result["fast_burn"]["severity"] == "PAGE_SEV1"
    assert result["slow_burn"]["severity"] == "TICKET_SEV2"
    assert result["recovered_burn"]["severity"] == "OK"
    assert result["recovered_burn"]["stale_incident_suppressed"] is True
    assert result["prometheus_rule_audit"]["passed"] is True
    assert result["failover_step"]["selected_region"] == "eu-west-1"
    assert result["failover_step"]["dr_sla_met"] is True
    assert result["half_open_state"] == "HALF_OPEN"
    assert result["recovered_step"]["selected_region"] == "me-central-1"
    assert result["canary_drill"]["rolled_back"] is True
    assert result["sqlite_dr"]["drill_passed"] is True
    print("Station 17 reliability, PrometheusRule & SQLite DR checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
