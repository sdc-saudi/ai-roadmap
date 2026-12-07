#!/usr/bin/env python3
"""Level 3 Capstone Starter: End-to-End Monitoring, Feature Freshness & Drift Alert Service."""

from __future__ import annotations

import math
import random
import re
import sqlite3
from dataclasses import dataclass, field


def redact_secrets(text: str) -> str:
    """Mask common token/credential patterns before emitting incident alerts."""
    text = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "[REDACTED]", text)
    text = re.sub(r"\bAKIA[0-9A-Z]{16}\b", "[REDACTED]", text)
    return re.sub(r"\bpostgres://[^:\s]+:[^@\s]+@", "postgres://[REDACTED]@", text)


def compute_psi(reference: list[float], current: list[float], bins: int = 10) -> float:
    """Compute Population Stability Index across quantile bins."""
    sref = sorted(reference)
    edges = [sref[0]] + [
        sref[min(len(sref) - 1, int(i * len(sref) / bins))] for i in range(1, bins)
    ] + [sref[-1] + 1e-9]

    def _props(vals: list[float]) -> list[float]:
        counts = [0] * bins
        for val in vals:
            for b in range(bins):
                if (b == 0 and val <= edges[b + 1]) or (edges[b] <= val < edges[b + 1]):
                    counts[b] += 1
                    break
            else:
                counts[-1] += 1
        return [max(c / len(vals), 1e-6) for c in counts]

    return round(sum((p - r) * math.log(p / r) for r, p in zip(_props(reference), _props(current))), 4)


@dataclass
class DriftAlertPlatform:
    """Integrated monitor combining SQLite TTL check, PSI drift, and retraining queue."""

    conn: sqlite3.Connection = field(default_factory=lambda: sqlite3.connect(":memory:"))
    retrain_queue: list[dict[str, object]] = field(default_factory=list)
    alerts: list[dict[str, object]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS online_features (entity TEXT, fname TEXT, val REAL, ts INTEGER, ttl INTEGER, PRIMARY KEY (entity, fname))"
        )

    def update_feature(self, entity: str, fname: str, val: float, ts: int, ttl: int = 600) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO online_features VALUES (?, ?, ?, ?, ?)",
            (entity, fname, val, ts, ttl),
        )
        self.conn.commit()

    def check_feature_freshness(self, entity: str, fname: str, now_ts: int) -> bool:
        row = self.conn.execute(
            "SELECT ts, ttl FROM online_features WHERE entity = ? AND fname = ?",
            (entity, fname),
        ).fetchone()
        if not row:
            return False
        return (now_ts - int(row["ts"])) <= int(row["ttl"])

    def evaluate_window(
        self,
        model_id: str,
        ref_scores: list[float],
        prod_scores: list[float],
        entity: str,
        feature_name: str,
        now_ts: int,
        debug_note: str = "",
    ) -> dict[str, object]:
        fresh = self.check_feature_freshness(entity, feature_name, now_ts)
        psi = compute_psi(ref_scores, prod_scores)
        severity = "HEALTHY"
        if not fresh or psi >= 0.25:
            severity = "CRITICAL"
        elif psi >= 0.10:
            severity = "WARNING"

        payload = {
            "model_id": model_id,
            "feature_fresh": fresh,
            "psi": psi,
            "severity": severity,
            "note": redact_secrets(debug_note),
            "retrain_queued": False,
        }
        if severity == "CRITICAL":
            job = {"job_id": f"retrain-{model_id}-{len(self.retrain_queue) + 1}", "reason": "drift_or_stale"}
            self.retrain_queue.append(job)
            payload["retrain_queued"] = True
        self.alerts.append(payload)
        return payload


def main() -> int:
    rng = random.Random(42)
    platform = DriftAlertPlatform()
    platform.update_feature("acct-10", "spend_7d", 240.0, ts=1000, ttl=600)

    ref = [rng.gauss(0.30, 0.10) for _ in range(500)]
    ok_prod = [rng.gauss(0.305, 0.10) for _ in range(500)]
    bad_prod = [rng.gauss(0.68, 0.14) for _ in range(500)]

    res_ok = platform.evaluate_window("churn-v3", ref, ok_prod, "acct-10", "spend_7d", now_ts=1200)
    res_crit = platform.evaluate_window(
        "churn-v3",
        ref,
        bad_prod,
        "acct-10",
        "spend_7d",
        now_ts=1200,
        debug_note="upstream token sk-prod1234567890ab failed",
    )

    print("Healthy Evaluation:", res_ok)
    print("Critical Evaluation:", res_crit)
    print("Retrain Queue:", platform.retrain_queue)

    assert res_ok["severity"] == "HEALTHY" and res_ok["retrain_queued"] is False
    assert res_crit["severity"] == "CRITICAL" and res_crit["retrain_queued"] is True
    assert "sk-prod1234567890ab" not in str(res_crit["note"])
    print("Level 3 Capstone starter checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
