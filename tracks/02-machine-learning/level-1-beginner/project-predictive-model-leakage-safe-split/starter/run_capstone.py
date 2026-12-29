#!/usr/bin/env python3
"""CLI entrypoint for Track 02 Level 1 Capstone: Leakage-Safe Tabular Churn Prediction."""

from __future__ import annotations

import argparse

from leakage_safe_pkg import run_capstone_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Track 02 Level 1 Leakage-Safe Capstone Benchmark")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    args = parser.parse_args(argv)

    results = run_capstone_benchmark(seed=args.seed)
    tv_audit = results["train_val_vs_test_audit"]
    te_proof = results["target_encoding_leakage_proof"]

    print(
        f"Dataset: {results['n_rows']} rows | {results['n_entities']} entities | "
        f"splits={results['split_sizes']}"
    )
    print(
        f"Locked Test Audit: shared_entities={tv_audit.shared_entities} | "
        f"max_dev_day={tv_audit.max_train_time} -> min_test_day={tv_audit.min_eval_time} "
        f"(gap={tv_audit.actual_gap_days}d > required={tv_audit.required_gap_days}d)"
    )
    print(
        f"CV Audits Passed: StratifiedGroupKFold={results['sgkf_folds_audited']} folds | "
        f"PurgedEmbargoedTimeSeriesSplit={results['purged_cv_folds_audited']} folds"
    )
    print(
        f"Zero Target-Encoding Leakage Proof: train_identical={te_proof['train_transform_identical_under_test_label_flip']} | "
        f"cross_fitted_oof={te_proof['cross_fitted_oof_active']}"
    )
    print("\nLocked Future/Unseen-Entity Test Evaluation (Validation-Tuned Thresholds):")
    for model_name, m in results["locked_test_results"].items():
        print(
            f"  {model_name:24s} | tau*={m['threshold']:.3f} | PR-AUC={m['pr_auc']:.4f} | "
            f"ROC-AUC={m['roc_auc']:.4f} | MCC={m['mcc']:.4f} | LogLoss={m['log_loss']:.4f} | "
            f"Brier={m['brier_score']:.4f} | Cost={m['cost']['total_cost_sar']:,.0f} SAR"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
