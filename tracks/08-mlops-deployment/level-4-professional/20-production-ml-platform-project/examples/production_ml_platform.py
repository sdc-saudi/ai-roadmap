#!/usr/bin/env python3
"""Station 20 Example: Unified End-to-End Production ML Platform."""

from __future__ import annotations

import math
import random
import re
import sqlite3
from dataclasses import dataclass, field


def redact_secrets(text: str) -> str:
    return re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "[REDACTED]", text)


def compute_psi(ref: list[float], cur: list[float], bins: int = 8) -> float:
    sref = sorted(ref)
    edges = [sref[0]] + [
        sref[min(len(sref) - 1, int(i * len(sref) / bins))] for i in range(1, bins)
    ] + [sref[-1] + 1e-9]

    def _props(vals: list[float]) -> list[float]:
        cnt = [0] * bins
        for v in vals:
            for b in range(bins):
                if (b == 0 and v <= edges[b + 1]) or (edges[b] <= v < edges[b + 1]):
                    cnt[b] += 1
                    break
            else:
                cnt[-1] += 1
        return [max(c / len(vals), 1e-6) for c in cnt]

    return round(sum((p - r) * math.log(p / r) for r, p in zip(_props(ref), _props(cur))), 4)


@dataclass
class ProductionMLPlatform:
    """Unified platform uniting Feature Store, Secret Guard, Canary Serving, Drift & Auto-Healing."""

    stable_version: str = "fraud-v4.1"
    canary_version: str = "fraud-v4.2"
    canary_pct: int = 20
    replicas: int = 4
    conn: sqlite3.Connection = field(default_factory=lambda: sqlite3.connect(":memory:"))
    audit_logs: list[dict[str, object]] = field(default_factory=list)
    retraining_jobs: list[dict[str, object]] = field(default_factory=list)
    latencies_ms: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS features (entity_id TEXT, fname TEXT, val REAL, ts INTEGER, ttl INTEGER, PRIMARY KEY (entity_id, fname))"
        )

    def upsert_feature(self, entity_id: str, fname: str, val: float, ts: int, ttl: int = 600) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO features VALUES (?, ?, ?, ?, ?)",
            (entity_id, fname, val, ts, ttl),
        )
        self.conn.commit()

    def lookup_feature(self, entity_id: str, fname: str, now_ts: int) -> tuple[float, bool]:
        row = self.conn.execute(
            "SELECT val, ts, ttl FROM features WHERE entity_id = ? AND fname = ?",
            (entity_id, fname),
        ).fetchone()
        if not row:
            return 0.0, True
        stale = (now_ts - int(row["ts"])) > int(row["ttl"])
        return float(row["val"]), stale

    def predict(self, req_idx: int, entity_id: str, now_ts: int, api_key_note: str = "") -> dict[str, object]:
        val, stale = self.lookup_feature(entity_id, "risk_score", now_ts)
        use_canary = self.canary_pct > 0 and ((req_idx % 100) < self.canary_pct)
        model_ver = self.canary_version if use_canary else self.stable_version
        base_lat = 42.0 if not use_canary else 48.0
        latency = round(base_lat + (12.0 if stale else 0.0), 2)
        self.latencies_ms.append(latency)

        score = round(min(0.99, max(0.01, val * (1.02 if use_canary else 1.0))), 4)
        self.audit_logs.append(
            {
                "req_idx": req_idx,
                "model": model_ver,
                "stale_feature": stale,
                "note": redact_secrets(api_key_note),
            }
        )
        return {"model": model_ver, "score": score, "latency_ms": latency, "stale": stale}

    def run_health_and_drift_loop(
        self,
        canary_err_rate: float,
        ref_scores: list[float],
        prod_scores: list[float],
        rps: int,
    ) -> dict[str, object]:
        # 1. Dynamic replica scaling estimate (70% utilization @ 50 RPS/replica)
        self.replicas = max(2, min(16, math.ceil(rps / (50.0 * 0.70))))

        # 2. Automated canary rollback check
        rolled_back = False
        if self.canary_pct > 0 and canary_err_rate > 0.02:
            self.canary_pct = 0
            rolled_back = True

        # 3. Drift check and retraining trigger
        psi = compute_psi(ref_scores, prod_scores)
        retrain_triggered = False
        if psi >= 0.25:
            retrain_triggered = True
            self.retraining_jobs.append({"target_model": self.stable_version, "psi": psi, "status": "QUEUED"})

        sorted_lat = sorted(self.latencies_ms) or [0.0]
        p95 = sorted_lat[min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1))))]
        hourly_cost = self.replicas * 0.39  # Spot INT8 GPU pricing
        cost_per_1m = round((hourly_cost / (max(1, rps) * 3600.0)) * 1_000_000.0, 4)

        return {
            "replicas": self.replicas,
            "canary_pct": self.canary_pct,
            "canary_rolled_back": rolled_back,
            "psi": psi,
            "retrain_triggered": retrain_triggered,
            "p95_ms": p95,
            "cost_per_1m_usd": cost_per_1m,
        }


def main() -> int:
    rng = random.Random(42)
    platform = ProductionMLPlatform()
    platform.upsert_feature("cust-7", "risk_score", 0.32, ts=1000, ttl=600)

    outputs = [
        platform.predict(i, "cust-7", now_ts=1200, api_key_note="auth sk-secretkey99887766")
        for i in range(10)
    ]
    print("Sample Prediction Output:", outputs[0])

    ref = [rng.gauss(0.32, 0.08) for _ in range(250)]
    drifted = [rng.gauss(0.66, 0.12) for _ in range(250)]
    health = platform.run_health_and_drift_loop(
        canary_err_rate=0.041,
        ref_scores=ref,
        prod_scores=drifted,
        rps=210,
    )
    print("Platform Self-Healing Snapshot:", health)
    print("Retraining Queue:", platform.retraining_jobs)

    assert all("sk-secretkey99887766" not in str(log["note"]) for log in platform.audit_logs)
    assert health["canary_rolled_back"] is True and health["canary_pct"] == 0
    assert health["retrain_triggered"] is True and len(platform.retraining_jobs) == 1
    assert health["replicas"] >= 6
    print("Station 20 unified ML platform checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
