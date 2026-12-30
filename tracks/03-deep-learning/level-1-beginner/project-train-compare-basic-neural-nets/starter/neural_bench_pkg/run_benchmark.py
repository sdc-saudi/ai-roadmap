#!/usr/bin/env python3
"""CLI entrypoint for Track 03 Level 1 Capstone: Train and Compare Basic Neural Nets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    # Allow direct invocation: python3 starter/neural_bench_pkg/run_benchmark.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from neural_bench_pkg.trainer import BenchmarkConfig, run_neural_benchmark
else:
    from .trainer import BenchmarkConfig, run_neural_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track 03 L1 Capstone: PyTorch Neural Architecture Benchmark")
    parser.add_argument("--epochs", type=int, default=55, help="Maximum training epochs per architecture.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument(
        "--ckpt-dir",
        type=str,
        default=None,
        help="Optional directory to persist SafeTensors checkpoints (defaults to ephemeral temp dir).",
    )
    parser.add_argument(
        "--report-json",
        type=str,
        default=None,
        help="Optional output path to export the Pydantic NeuralBenchmarkReport JSON.",
    )
    args = parser.parse_args(argv)

    cfg = BenchmarkConfig(epochs=args.epochs, seed=args.seed)
    report = run_neural_benchmark(config=cfg, checkpoint_dir=args.ckpt_dir)

    print("=== Track 03 Level 1 Capstone: Neural Architecture Benchmark ===")
    print(
        f"Splits: train={report.n_train} | val={report.n_val} | locked_test={report.n_locked_test} | "
        f"leakage_audit_passed={report.leakage_audit_passed} (max |corr(x, r^2)|={report.max_abs_corr_with_r_squared:.4f})"
    )
    ov = report.overfit_sanity
    print(
        f"Overfit-1-Batch Gate ({ov.model_name}): {ov.initial_loss:.4f} -> {ov.final_loss:.4f} "
        f"(acc={ov.final_acc:.2%}, passed={ov.passed})\n"
    )
    print(f"{'Architecture':<18} | {'Params':>6} | {'BestEp':>6} | {'ValLoss':>8} | {'ValAcc':>7} | {'TestAcc':>7} | {'SHA-256 (prefix)':<16}")
    print("-" * 86)
    for row in report.results:
        print(
            f"{row.model_name:<18} | {row.num_params:>6} | {row.best_epoch:>6} | "
            f"{row.best_val_loss:>8.4f} | {row.best_val_acc:>6.1%} | {row.locked_test_acc:>6.1%} | "
            f"{row.checkpoint.sha256[:16]}"
        )
    print(f"\nWinner (selected strictly by validation loss): {report.winner_by_val_loss}")

    if args.report_json is not None:
        out_path = Path(args.report_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"Exported validated NeuralBenchmarkReport JSON to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
