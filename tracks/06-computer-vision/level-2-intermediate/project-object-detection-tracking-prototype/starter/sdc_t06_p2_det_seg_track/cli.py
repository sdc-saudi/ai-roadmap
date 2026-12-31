"""CLI entry point for Track 06 Level 2 Capstone (`exit 0` on release-gate PASS, `exit 1` on FAIL)."""

from __future__ import annotations

import argparse
from pathlib import Path

from .evaluator import evaluate_capstone_pipeline
from .schemas import CapstoneP2Config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Track 06 Level 2 Capstone — FPN Detection, U-Net Segmentation & ByteTrack Gate"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frame-size", type=int, default=64)
    parser.add_argument("--train-clips", type=int, default=2)
    parser.add_argument("--frames-per-clip", type=int, default=8)
    parser.add_argument("--det-epochs", type=int, default=15)
    parser.add_argument("--seg-epochs", type=int, default=13)
    parser.add_argument("--skip-onnx", action="store_true")
    parser.add_argument("--min-map", type=float, default=0.45)
    parser.add_argument("--min-miou", type=float, default=0.70)
    parser.add_argument("--min-idf1", type=float, default=0.82)
    parser.add_argument("--max-idsw", type=int, default=1)
    parser.add_argument("--output-dir", type=str, default="/tmp/sdc_t06_p2_artifacts")
    parser.add_argument("--report-json", type=str, default=None)
    args = parser.parse_args(argv)

    cfg = CapstoneP2Config(
        seed=args.seed,
        frame_size=args.frame_size,
        train_clips=args.train_clips,
        frames_per_clip=args.frames_per_clip,
        det_epochs=args.det_epochs,
        seg_epochs=args.seg_epochs,
        min_map_50_95=args.min_map,
        min_miou=args.min_miou,
        min_idf1=args.min_idf1,
        max_id_switches=args.max_idsw,
        verify_onnx=not args.skip_onnx,
    )
    out_dir = Path(args.output_dir)
    report = evaluate_capstone_pipeline(config=cfg, output_dir=out_dir)

    report_path = Path(args.report_json) if args.report_json else (out_dir / "det_seg_track_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    verdict = "PASS" if report.release_gate.passed else "FAIL"
    print(
        f"[Detection COCO] mAP@[.50:.95]={report.detection.map_50_95:.3f} | mAP@.50={report.detection.map_50:.3f} "
        f"(S={report.detection.map_small:.3f}, M={report.detection.map_medium:.3f}, L={report.detection.map_large:.3f})"
    )
    print(
        f"[Segmentation  ] mIoU={report.segmentation.miou:.3f} | BoundaryF1={report.segmentation.boundary_f1:.3f}"
    )
    print(
        f"[ByteTrack MOT ] IDF1={report.tracking.bytetrack_idf1:.3f} | MOTA={report.tracking.bytetrack_mota:.3f} | "
        f"IDSW={report.tracking.bytetrack_id_switches} (vs SORT IDSW={report.tracking.sort_high_id_switches})"
    )
    print(
        f"[Parity Gates  ] SafeTensors_diff={report.safetensors.detector_reload_max_diff:.2e} | "
        f"ONNXRuntime_diff={report.onnx_runtime.detector_onnx_max_diff:.2e}"
    )
    print(f"Release Gate: {verdict} (failed={report.release_gate.failed_checks}) -> {report_path}")
    return 0 if report.release_gate.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
