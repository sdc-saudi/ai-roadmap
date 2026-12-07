#!/usr/bin/env python3
"""Station 10 Example: Config-Driven Reproducible Analytical Workflow Runner with SHA-256 Fingerprints."""

from __future__ import annotations

import hashlib
import json
import random
import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class AnalysisConfig:
    project_name: str
    seed: int
    n_records: int
    iqr_multiplier: float
    min_sample_size: int

    @classmethod
    def from_json(cls, raw_json: str) -> "AnalysisConfig":
        data = json.loads(raw_json)
        return cls(
            project_name=str(data["project_name"]),
            seed=int(data["seed"]),
            n_records=int(data["n_records"]),
            iqr_multiplier=float(data["iqr_multiplier"]),
            min_sample_size=int(data["min_sample_size"]),
        )

    def config_hash(self) -> str:
        canonical = json.dumps(self.__dict__, sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def run_reproducible_pipeline(cfg: AnalysisConfig) -> dict[str, object]:
    """Execute deterministic 4-stage analytical pipeline: Ingest -> Validate -> Analyze -> Manifest."""
    rng = random.Random(cfg.seed)
    raw_orders = [
        {"order_id": f"O-{i:04d}", "amount_sar": round(rng.lognormvariate(5.4, 0.55), 2)}
        for i in range(1, cfg.n_records + 1)
    ]

    # Stage 2: Contract Gate
    if len(raw_orders) < cfg.min_sample_size:
        raise ValueError(f"Insufficient sample size: {len(raw_orders)} < {cfg.min_sample_size}")

    # Stage 3: IQR outlier flagging & KPI calculation
    amounts = sorted(float(r["amount_sar"]) for r in raw_orders)
    q1 = amounts[int(0.25 * (len(amounts) - 1))]
    q3 = amounts[int(0.75 * (len(amounts) - 1))]
    upper_fence = q3 + cfg.iqr_multiplier * (q3 - q1)
    outliers = [a for a in amounts if a > upper_fence]

    summary = {
        "n_records": len(amounts),
        "total_revenue_sar": round(sum(amounts), 2),
        "mean_sar": round(statistics.mean(amounts), 2),
        "median_sar": round(statistics.median(amounts), 2),
        "upper_fence_sar": round(upper_fence, 2),
        "outlier_count": len(outliers),
    }

    # Stage 4: Reproducibility Manifest
    result_hash = hashlib.sha256(json.dumps(summary, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    data_hash = hashlib.sha256(json.dumps(raw_orders, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return {
        "project": cfg.project_name,
        "config_hash": cfg.config_hash(),
        "data_hash": data_hash,
        "result_hash": result_hash,
        "summary": summary,
    }


def main() -> int:
    config_json = json.dumps(
        {
            "project_name": "q1_order_benchmark",
            "seed": 42,
            "n_records": 150,
            "iqr_multiplier": 1.5,
            "min_sample_size": 100,
        }
    )
    cfg = AnalysisConfig.from_json(config_json)
    run_1 = run_reproducible_pipeline(cfg)
    run_2 = run_reproducible_pipeline(cfg)

    print("=== Reproducible Analytical Workflow Manifest ===")
    print(json.dumps(run_1, indent=2))

    assert run_1["data_hash"] == run_2["data_hash"]
    assert run_1["result_hash"] == run_2["result_hash"]
    assert run_1["config_hash"] == run_2["config_hash"]
    print("\nDeterminism check passed: Run 1 and Run 2 produced identical SHA-256 hashes!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
