#!/usr/bin/env python3
"""CLI entrypoint for the Track 02 Level 2 Capstone 3-Model Tabular Benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from benchmark_pkg.calibration_and_threshold import run_calibration_and_threshold_pipeline
    from benchmark_pkg.dataset import DatasetConfig, generate_imbalanced_grouped_dataset
    from benchmark_pkg.explain_and_slice import (
        BenchmarkReport,
        ModelLeaderboardEntry,
        run_treeshap_and_error_slicing,
    )
    from benchmark_pkg.models_and_hpo import HPOConfig, build_lgbm_pipeline, run_three_model_benchmark_with_optuna
else:
    from .calibration_and_threshold import run_calibration_and_threshold_pipeline
    from .dataset import DatasetConfig, generate_imbalanced_grouped_dataset
    from .explain_and_slice import (
        BenchmarkReport,
        ModelLeaderboardEntry,
        run_treeshap_and_error_slicing,
    )
    from .models_and_hpo import HPOConfig, build_lgbm_pipeline, run_three_model_benchmark_with_optuna


def run_full_benchmark(seed: int = 42, n_optuna_trials: int = 14) -> BenchmarkReport:
    """Execute the full reproducible Level 2 Capstone pipeline and return a validated BenchmarkReport."""
    ds_cfg = DatasetConfig(n_entities=400, rows_per_entity=5, target_prevalence=0.04, missing_rate=0.04, seed=seed)
    split = generate_imbalanced_grouped_dataset(ds_cfg)

    hpo_cfg = HPOConfig(n_splits=4, n_optuna_trials=n_optuna_trials, seed=seed)
    model_suite = run_three_model_benchmark_with_optuna(
        split.X_train_val, split.y_train_val, split.groups_train_val, config=hpo_cfg
    )

    best_lgbm_unfitted = build_lgbm_pipeline(seed=seed, **model_suite.optuna_best_params)
    cal_res = run_calibration_and_threshold_pipeline(
        base_estimator=best_lgbm_unfitted,
        X_train_val=split.X_train_val,
        y_train_val=split.y_train_val,
        groups_train_val=split.groups_train_val,
        X_test=split.X_test,
        y_test=split.y_test,
        cost_fp=1.0,
        cost_fn=20.0,
        n_splits=hpo_cfg.n_splits,
        seed=seed,
    )

    diag = run_treeshap_and_error_slicing(
        fitted_lgbm_pipeline=model_suite.fitted_lgbm_pipeline,
        X_test=split.X_test,
        y_test=split.y_test,
        calibrated_test_probs=cal_res.calibrated_test_probs,
        tuned_test_preds=cal_res.tuned_test_preds,
        cohorts_test=split.cohorts_test,
    )

    return BenchmarkReport(
        dataset_rows_train_val=len(split.y_train_val),
        dataset_rows_test=len(split.y_test),
        overall_prevalence=split.overall_prevalence,
        shared_entity_count=split.shared_entity_count,
        identical_folds_verified=model_suite.identical_folds_verified,
        fold_signature=model_suite.fold_signature,
        leaderboard=[ModelLeaderboardEntry(**row) for row in model_suite.leaderboard],
        optuna_best_params=model_suite.optuna_best_params,
        optuna_best_cv_pr_auc=model_suite.optuna_best_cv_pr_auc,
        selected_calibration_method=cal_res.selected_method,
        calibrated_test_brier=cal_res.calibrated_test_brier,
        calibrated_test_ece=cal_res.calibrated_test_ece,
        calibrated_test_pr_auc=cal_res.calibrated_test_pr_auc,
        calibrated_test_roc_auc=cal_res.calibrated_test_roc_auc,
        tuned_threshold=cal_res.tuned_threshold,
        default_050_test_cost=cal_res.default_050_test_cost,
        tuned_test_cost=cal_res.tuned_test_cost,
        cost_reduction_pct=cal_res.cost_reduction_pct,
        treeshap_max_additivity_error=diag["treeshap_max_additivity_error"],
        top_global_drivers=diag["top_global_drivers"],
        cohort_slices=diag["cohort_slices"],
        worst_cohort=diag["worst_cohort"].cohort,
        worst_cohort_fn_rate=diag["worst_cohort"].fn_rate,
        best_cohort=diag["best_cohort"].cohort,
        best_cohort_fn_rate=diag["best_cohort"].fn_rate,
    )


def main() -> int:
    report = run_full_benchmark(seed=42, n_optuna_trials=14)
    print("=== Track 02 Level 2 Capstone: 3-Model Benchmark + Optuna + Calibration + TreeSHAP ===")
    print(
        f"Dataset: train_val={report.dataset_rows_train_val}, locked_test={report.dataset_rows_test}, "
        f"prevalence={report.overall_prevalence:.2%}, shared_entities={report.shared_entity_count}"
    )
    print(f"Identical StratifiedGroupKFold Verified={report.identical_folds_verified} (sig={report.fold_signature})")
    print("3-Model CV Leaderboard:")
    for entry in report.leaderboard:
        print(
            f"  {entry.model_name:<20} | OOF PR-AUC={entry.oof_pr_auc:.4f} | "
            f"ROC-AUC={entry.oof_roc_auc:.4f} | Brier={entry.oof_brier:.5f} | Time={entry.cv_time_ms:.1f} ms"
        )
    print(
        f"Calibration ({report.selected_calibration_method}) & TunedThresholdClassifierCV on Locked Test: "
        f"PR-AUC={report.calibrated_test_pr_auc:.4f}, Brier={report.calibrated_test_brier:.5f}, "
        f"ECE={report.calibrated_test_ece:.5f}, t*={report.tuned_threshold:.4f}, "
        f"Cost={report.tuned_test_cost:.4f} vs t=0.50 Cost={report.default_050_test_cost:.4f} "
        f"(Reduction={report.cost_reduction_pct:.1f}%)"
    )
    print(
        f"Exact TreeSHAP Additivity Max Error={report.treeshap_max_additivity_error:.2e} | "
        f"Top Driver={report.top_global_drivers[0]['feature']}"
    )
    print(
        f"Cohort Error Slicing: Worst={report.worst_cohort} (FNR={report.worst_cohort_fn_rate:.2%}) "
        f"vs Best={report.best_cohort} (FNR={report.best_cohort_fn_rate:.2%})"
    )
    print(json.dumps({"fold_signature": report.fold_signature, "worst_cohort": report.worst_cohort}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
