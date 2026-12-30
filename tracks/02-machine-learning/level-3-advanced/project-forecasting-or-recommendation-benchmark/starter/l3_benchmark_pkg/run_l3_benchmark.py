#!/usr/bin/env python3
"""Unified CLI runner emitting a strict Pydantic v2 L3BenchmarkReport."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from l3_benchmark_pkg.forecasting_bench import (
        ForecastingBenchConfig,
        ForecastingBenchResult,
        run_forecasting_benchmark,
    )
    from l3_benchmark_pkg.recsys_bench import (
        RecSysBenchConfig,
        RecSysBenchResult,
        run_recsys_benchmark,
    )
else:
    from .forecasting_bench import (
        ForecastingBenchConfig,
        ForecastingBenchResult,
        run_forecasting_benchmark,
    )
    from .recsys_bench import (
        RecSysBenchConfig,
        RecSysBenchResult,
        run_recsys_benchmark,
    )


class L3BenchmarkReport(BaseModel):
    """Unified strict Pydantic v2 report for Track 02 Level 3 Capstone."""

    model_config = ConfigDict(extra="forbid")

    seed: int
    forecasting: ForecastingBenchResult
    recsys: RecSysBenchResult
    all_gates_passed: bool


def run_l3_benchmark(seed: int = 42) -> L3BenchmarkReport:
    """Execute both forecasting and two-stage recommender benchmarks and evaluate acceptance gates."""
    fc_res = run_forecasting_benchmark(ForecastingBenchConfig(seed=seed))
    rec_res = run_recsys_benchmark(RecSysBenchConfig(seed=seed))

    fc_ok = (
        fc_res.zero_leakage_verified
        and fc_res.global_lgbm_mean_mase < fc_res.seasonal_naive_mean_mase
        and fc_res.global_lgbm_mean_mase < 0.70
        and fc_res.cqr_non_crossing_verified
        and 0.65 <= fc_res.cqr_empirical_coverage <= 0.99
    )
    rec_ok = (
        rec_res.temporal_leakage_violations == 0
        and rec_res.seen_mask_violations == 0
        and rec_res.stage2_ndcg_lift_over_popularity > 0.05
        and rec_res.stage2_ndcg_lift_over_best_stage1 > 0.0
        and rec_res.cold_start.all_valid_length
        and rec_res.cold_start.cold_item_exposures > 0
    )

    return L3BenchmarkReport(
        seed=seed,
        forecasting=fc_res,
        recsys=rec_res,
        all_gates_passed=bool(fc_ok and rec_ok),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track 02 Level 3 Capstone Dual Benchmark Runner")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42)")
    parser.add_argument("--json", action="store_true", help="Emit full L3BenchmarkReport as JSON")
    args = parser.parse_args(argv)

    report = run_l3_benchmark(seed=args.seed)
    if args.json:
        print(report.model_dump_json(indent=2))
        return 0 if report.all_gates_passed else 1

    fc = report.forecasting
    rc = report.recsys
    print(
        f"Forecasting ({fc.n_series} series x {fc.n_days} days, horizon={fc.horizon}): "
        f"Zero-Leakage={fc.zero_leakage_verified} | "
        f"SeasonalNaive MASE={fc.seasonal_naive_mean_mase:.4f} -> GlobalLightGBM MASE={fc.global_lgbm_mean_mase:.4f} | "
        f"sMAPE={fc.global_lgbm_mean_smape:.2f}% | "
        f"MAPIE CQR({fc.cqr_confidence_level:.0%}) cov={fc.cqr_empirical_coverage:.2%} width={fc.cqr_mean_interval_width:.2f}"
    )
    print(
        f"RecSys ({rc.n_users} users x {rc.n_items} items, {rc.n_interactions} events, sparsity={rc.matrix_sparsity:.1%}): "
        f"Temporal-Leaks={rc.temporal_leakage_violations} | Seen-Violations={rc.seen_mask_violations}"
    )
    for name, m in rc.metrics.items():
        print(
            f"  {name:<18} -> Recall@{rc.top_k}={m.recall_at_k:.4f} | NDCG@{rc.top_k}={m.ndcg_at_k:.4f} | "
            f"Coverage={m.catalog_coverage:.2%} | ARP={m.avg_rec_popularity:.1f} | Gini={m.exposure_gini:.3f}"
        )
    print(
        f"Cold-Start Fallback -> valid={rc.cold_start.all_valid_length} | "
        f"cat_match={rc.cold_start.mean_category_match_rate:.2%} | "
        f"cold_item_exposures={rc.cold_start.cold_item_exposures}"
    )
    print(f"L3BenchmarkReport all_gates_passed={report.all_gates_passed}")
    return 0 if report.all_gates_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
