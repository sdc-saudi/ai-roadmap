#!/usr/bin/env python3
"""CLI entrypoint for Track 03 Level 3 Capstone: PEFT (Full-FT, LoRA, DoRA), KD & SafeTensors Benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from l3_peft_pkg.peft_and_kd import L3PEFTBenchmarkConfig, run_l3_peft_benchmark
else:
    from .peft_and_kd import L3PEFTBenchmarkConfig, run_l3_peft_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Level 3 Capstone: SwiGLU PEFT & KD Benchmark Harness")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--artifacts-dir", type=str, default=None, help="Optional directory for SafeTensors artifacts.")
    parser.add_argument("--report-json", type=str, default=None, help="Optional path to write Pydantic JSON report.")
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    report = run_l3_peft_benchmark(
        config=L3PEFTBenchmarkConfig(seed=args.seed),
        artifacts_dir=args.artifacts_dir,
    )

    print(
        f"Level 3 PEFT & KD Benchmark | device={report.device} | "
        f"source_acc={report.source_pretrain_acc:.2%} | zero_shot_target={report.zero_shot_target_acc:.2%}"
    )
    print(f"{'Strategy':<8} | {'Trainable':>11} | {'State KiB':>9} | {'Merge Diff':>10} | {'Val Acc':>7}")
    print("-" * 58)
    for row in (report.full_ft, report.lora, report.dora):
        print(
            f"{row.strategy.upper():<8} | {row.trainable_params:>5}/{row.total_params:<5} | "
            f"{row.bf16_adamw_state_kib:>9.2f} | {row.merge_max_abs_diff:>10.2e} | {row.val_accuracy:>6.2%}"
        )
    kd = report.distillation
    print(
        f"\nDistillation ({kd.compression_ratio:.1f}x smaller): Teacher={kd.teacher_val_acc:.2%} | "
        f"Scratch={kd.scratch_student_val_acc:.2%} | Distilled={kd.distilled_student_val_acc:.2%} (+{kd.kd_gain_pp:.1f} pp)"
    )
    ck = report.checkpoint_audit
    print(
        f"SafeTensors Audit: adapter={ck.adapter_file_bytes:,} B vs merged={ck.merged_file_bytes:,} B "
        f"(-{ck.adapter_vs_merged_reduction_pct:.1f}%) | reload_diff={ck.adapter_reload_max_abs_diff:.2e}"
    )

    if args.report_json:
        out_p = Path(args.report_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"Wrote JSON report to {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
