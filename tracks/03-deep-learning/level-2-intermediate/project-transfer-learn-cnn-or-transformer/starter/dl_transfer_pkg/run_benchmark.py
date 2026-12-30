#!/usr/bin/env python3
"""CLI entrypoint for Track 03 Level 2 Capstone Transfer Benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dl_transfer_pkg.transfer_and_export import TransferBenchmarkConfig, run_transfer_benchmark

torch.set_num_threads(1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Level 2 Capstone: Matched-Budget Transfer Learning Benchmark")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional path to write JSON benchmark report.")
    parser.add_argument("--artifacts-dir", type=Path, default=None, help="Optional directory to persist checkpoints & ONNX.")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = run_transfer_benchmark(config=TransferBenchmarkConfig(), artifacts_dir=args.artifacts_dir, device=device)

    print(f"{'Backbone':<17} | {'Params':>6} | {'SrcAcc':>6} | {'Scratch':>7} | {'Frozen':>7} | {'Diff-LR':>7}")
    print("-" * 66)
    for arch, bb in report.backbones.items():
        print(
            f"{arch:<17} | {bb.backbone_params:>6} | {bb.source_pretrain_acc:>5.1%} | "
            f"{bb.scratch.val_acc:>6.1%} | {bb.frozen_linear_probe.val_acc:>6.1%} | "
            f"{bb.differential_lr_finetune.val_acc:>6.1%}"
        )
    print(
        f"\nWinner: {report.winner_arch} ({report.winner_strategy}) val_acc={report.winner_val_acc:.1%} | "
        f"budget_spread={report.param_budget_spread_ratio:.1%} | "
        f"bf16_diff={report.amp_bf16_max_diff:.2e} | onnx_diff={report.onnx_runtime_max_abs_diff:.2e}"
    )

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"Wrote JSON report to {args.report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
