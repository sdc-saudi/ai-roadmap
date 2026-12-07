#!/usr/bin/env python3
"""Starter capstone for Level 2: End-to-end CI/CD Model Deployment orchestrator."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelCandidate:
    tag: str
    eval_f1: float
    p95_latency_ms: float
    dataset_bytes: bytes
    weights_bytes: bytes
    approved_by: str
    green_probe_healthy: bool = True


@dataclass
class CICDDeploymentOrchestrator:
    db: sqlite3.Connection = field(default_factory=lambda: sqlite3.connect(":memory:"))
    objects: dict[str, bytes] = field(default_factory=dict)
    registry_stages: dict[str, str] = field(default_factory=dict)
    champion_tag: str | None = None
    champion_f1: float = 0.0
    history: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS experiment_runs "
            "(tag TEXT PRIMARY KEY, eval_f1 REAL, p95_ms REAL, data_sha TEXT, model_sha TEXT, status TEXT)"
        )

    def _put_blob(self, raw: bytes) -> str:
        digest = hashlib.sha256(raw).hexdigest()
        self.objects.setdefault(digest, raw)
        return digest

    def deploy_candidate(self, cand: ModelCandidate, max_p95_ms: float = 25.0) -> dict[str, object]:
        data_sha = self._put_blob(cand.dataset_bytes)
        model_sha = self._put_blob(cand.weights_bytes)

        # 1. Log experiment to SQLite
        self.db.execute(
            "INSERT OR REPLACE INTO experiment_runs VALUES (?, ?, ?, ?, ?, ?)",
            (cand.tag, cand.eval_f1, cand.p95_latency_ms, data_sha, model_sha, "EVALUATED"),
        )
        self.db.commit()

        # 2. CI metric regression gate against current champion
        if cand.eval_f1 < self.champion_f1 or cand.p95_latency_ms > max_p95_ms:
            self.registry_stages[cand.tag] = "Rejected"
            self.history.append(f"BLOCK {cand.tag}: F1={cand.eval_f1:.3f}, p95={cand.p95_latency_ms:.1f}ms")
            return {"deployed": False, "active_champion": self.champion_tag, "reason": "ci_gate_failed"}

        # 3. Registry Staging -> Cloud Blue/Green readiness probe
        self.registry_stages[cand.tag] = "Staging"
        if not cand.green_probe_healthy:
            self.registry_stages[cand.tag] = "Archived"
            self.history.append(f"ROLLBACK {cand.tag}: readiness probe failed; kept {self.champion_tag}")
            return {"deployed": False, "active_champion": self.champion_tag, "reason": "readiness_probe_failed"}

        # 4. Atomic promotion & archive previous champion
        prev = self.champion_tag
        if prev is not None:
            self.registry_stages[prev] = "Archived"
        self.registry_stages[cand.tag] = "Production"
        self.champion_tag = cand.tag
        self.champion_f1 = cand.eval_f1
        self.history.append(f"PROMOTE {cand.tag}: Production @champion (archived={prev})")
        return {
            "deployed": True,
            "active_champion": self.champion_tag,
            "data_sha": data_sha[:12],
            "model_sha": model_sha[:12],
        }


def main() -> int:
    orch = CICDDeploymentOrchestrator()
    ds_v1 = b"id,feat,label\n1,0.5,1\n2,0.1,0\n"
    ds_v2 = ds_v1 + b"3,0.9,1\n"

    r1 = orch.deploy_candidate(
        ModelCandidate("v1.0.0", 0.860, 12.0, ds_v1, b'{"w": [0.7]}', "mlops-lead", green_probe_healthy=True)
    )
    r2 = orch.deploy_candidate(
        ModelCandidate("v1.1.0-bad-metric", 0.810, 11.0, ds_v2, b'{"w": [0.4]}', "mlops-lead", green_probe_healthy=True)
    )
    r3 = orch.deploy_candidate(
        ModelCandidate("v1.2.0-bad-probe", 0.890, 10.5, ds_v2, b'{"w": [0.8]}', "mlops-lead", green_probe_healthy=False)
    )
    r4 = orch.deploy_candidate(
        ModelCandidate("v1.2.1-healthy", 0.895, 10.2, ds_v2, b'{"w": [0.85]}', "mlops-lead", green_probe_healthy=True)
    )

    for tag, res in [("v1.0.0", r1), ("v1.1.0-bad-metric", r2), ("v1.2.0-bad-probe", r3), ("v1.2.1-healthy", r4)]:
        print(f"{tag:<18} -> {json.dumps(res)}")

    print("\nDeployment History:")
    for item in orch.history:
        print(" ", item)

    rows = orch.db.execute("SELECT COUNT(*) FROM experiment_runs").fetchone()[0]
    assert rows == 4
    assert r1["deployed"] is True
    assert r2["deployed"] is False and r2["reason"] == "ci_gate_failed"
    assert r3["deployed"] is False and r3["reason"] == "readiness_probe_failed"
    assert r4["deployed"] is True and orch.champion_tag == "v1.2.1-healthy"
    assert orch.registry_stages["v1.0.0"] == "Archived"
    assert orch.registry_stages["v1.2.1-healthy"] == "Production"
    print("\nLevel 2 Capstone (CI/CD Model Deployment) starter checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
