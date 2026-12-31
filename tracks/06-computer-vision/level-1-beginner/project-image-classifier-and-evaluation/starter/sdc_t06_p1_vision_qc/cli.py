"""CLI entry point for the Track 06 Level 1 Vision QC Capstone (exit 0 pass / 1 gate fail)."""

from __future__ import annotations

import argparse
from pathlib import Path

from .evaluator import evaluate_vision_qc_pipeline
from .schemas import VisionQCConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SDC Track 06 Level 1 Capstone: Vision Quality Inspection & Release Gate CLI"
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument("--epochs", type=int, default=15, help="PyTorch CNN training epochs")
    parser.add_argument("--min-f1", type=float, default=0.82, help="Minimum clean Macro-F1 release gate")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/sdc_t06_p1_artifacts"),
        help="Directory for SafeTensors checkpoint and JSON report",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional explicit path for the structured VisionQCReport JSON file",
    )
    args = parser.parse_args(argv)

    cfg = VisionQCConfig(
        seed=args.seed,
        epochs=args.epochs,
        min_clean_macro_f1=args.min_f1,
    )
    report = evaluate_vision_qc_pipeline(config=cfg, output_dir=args.output_dir)

    report_path = args.report_json or (args.output_dir / "vision_qc_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    print("=== SDC Track 06 Level 1 Capstone: Vision QC Release Gate ===")
    print(f"EXIF Tag-6 Fix: {report.exif_audit.raw_shape} -> {report.exif_audit.transposed_shape}")
    print(
        f"Anti-Shortcut: color_probe_acc={report.leakage_audit.color_luminance_probe_acc:.3f} | "
        f"lum_spread={report.leakage_audit.luminance_spread:.2f} | "
        f"pHash_leaks={report.leakage_audit.train_test_phash_leaks}"
    )
    for m in report.models:
        print(
            f"Model [{m.model_name:25s}]: Acc={m.clean_accuracy:.3f} | "
            f"Macro-F1={m.clean_macro_f1:.3f} | ECE={m.clean_ece:.3f} | t={m.train_seconds:.2f}s"
        )
    print(
        f"SafeTensors SHA-256={report.checkpoint.sha256[:12]}... | "
        f"reload_diff={report.checkpoint.reload_max_abs_diff:.2e} | "
        f"Grad-CAM FG={report.gradcam_fg_attribution_ratio:.3f}"
    )
    gate = report.release_gate
    status = "PASS" if gate.passed else f"FAIL ({', '.join(gate.failed_checks)})"
    print(f"Release Gate: {status} | Report: {report_path}")
    return 0 if gate.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
