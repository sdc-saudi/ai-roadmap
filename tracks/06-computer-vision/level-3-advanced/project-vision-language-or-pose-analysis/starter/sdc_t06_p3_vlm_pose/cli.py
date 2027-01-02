"""CLI entrypoint & Pydantic v2 Release Gate for Track 06 Level 3 Capstone."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2
import torch

from sdc_t06_p3_vlm_pose.pose_video import evaluate_pose_and_video_pillar
from sdc_t06_p3_vlm_pose.robustness_audit import audit_safetensors_checkpoints, evaluate_robustness_pillar
from sdc_t06_p3_vlm_pose.schemas import CapstoneConfig, CapstoneReport, ReleaseGateDecision
from sdc_t06_p3_vlm_pose.vlm_grounding import evaluate_vlm_grounding_pillar

cv2.setNumThreads(1)
torch.set_num_threads(1)


def run_capstone_evaluation(config: CapstoneConfig, output_dir: Path) -> CapstoneReport:
    """Execute all 3 L3 Capstone pillars, SafeTensors parity audit, and Pydantic release gate."""
    pose_metrics, pose_model, action_model, pose_probe, action_probe = evaluate_pose_and_video_pillar(
        pose_epochs=config.pose_epochs,
        action_epochs=config.action_epochs,
        seed=config.seed,
    )
    vlm_metrics = evaluate_vlm_grounding_pillar(seed=config.seed, fast=(config.pose_epochs <= 2))
    rob_metrics = evaluate_robustness_pillar(
        epochs=config.robust_epochs,
        pgd_steps=config.pgd_steps,
        seed=config.seed,
    )
    st_audit = audit_safetensors_checkpoints(
        pose_model,
        action_model,
        pose_probe,
        action_probe,
        output_dir=output_dir,
    )

    checks = {
        "pose_pck_ok": pose_metrics.pose_pck_015 >= config.min_pck,
        "pose_oks_ok": pose_metrics.pose_coco_oks >= config.min_oks,
        "action_grouped_acc_ok": pose_metrics.action_grouped_acc >= config.min_action_grouped_acc,
        "video_leakage_audit_ok": pose_metrics.leakage_audit_detected,
        "vlm_tiling_psnr_ok": vlm_metrics.psnr_gain_db > 3.5,
        "vlm_pixelshuffle_4x_ok": vlm_metrics.pixelshuffle_compression_ratio == 4.0,
        "vlm_grounding_iou_ok": vlm_metrics.mean_grounding_iou >= config.min_grounding_iou,
        "vlm_pope_hallucination_ok": vlm_metrics.pope_grounded_hallucination <= config.max_pope_hallucination,
        "patchcore_auroc_ok": rob_metrics.patchcore_image_auroc >= config.min_patchcore_auroc,
        "visual_drift_monitor_ok": (not rob_metrics.drift_clean_alert) and rob_metrics.drift_defocus_alert,
        "subgroup_worst_acc_ok": rob_metrics.subgroup_hardened_worst_acc >= config.min_worst_group_acc,
        "subgroup_disparity_gap_ok": rob_metrics.subgroup_hardened_acc_gap <= config.max_disparity_gap,
        "safetensors_reload_parity_ok": st_audit.reload_parity_passed,
    }
    failed = [k for k, ok in checks.items() if not ok]
    gate = ReleaseGateDecision(passed=(len(failed) == 0), failed_checks=failed)

    return CapstoneReport(
        seed=config.seed,
        pose_video=pose_metrics,
        vlm_grounding=vlm_metrics,
        robustness=rob_metrics,
        safetensors=st_audit,
        release_gate=gate,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning exit 0 on Release Gate PASS and exit 1 on FAIL."""
    parser = argparse.ArgumentParser(description="Track 06 Level 3 Capstone Multimodal VLM + Pose + Robustness Gate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pose-epochs", type=int, default=24)
    parser.add_argument("--action-epochs", type=int, default=16)
    parser.add_argument("--robust-epochs", type=int, default=6)
    parser.add_argument("--pgd-steps", type=int, default=7)
    parser.add_argument("--min-pck", type=float, default=0.80)
    parser.add_argument("--min-oks", type=float, default=0.65)
    parser.add_argument("--min-action-acc", type=float, default=0.85)
    parser.add_argument("--min-grounding-iou", type=float, default=0.85)
    parser.add_argument("--min-patchcore-auroc", type=float, default=0.90)
    parser.add_argument("--min-worst-group-acc", type=float, default=0.82)
    parser.add_argument("--max-disparity-gap", type=float, default=0.14)
    parser.add_argument("--output-dir", type=str, default="/tmp/sdc_t06_p3_artifacts")
    parser.add_argument("--report-json", type=str, default=None)
    args = parser.parse_args(argv)

    cfg = CapstoneConfig(
        seed=args.seed,
        pose_epochs=args.pose_epochs,
        action_epochs=args.action_epochs,
        robust_epochs=args.robust_epochs,
        pgd_steps=args.pgd_steps,
        min_pck=args.min_pck,
        min_oks=args.min_oks,
        min_action_grouped_acc=args.min_action_acc,
        min_grounding_iou=args.min_grounding_iou,
        min_patchcore_auroc=args.min_patchcore_auroc,
        min_worst_group_acc=args.min_worst_group_acc,
        max_disparity_gap=args.max_disparity_gap,
    )
    out_dir = Path(args.output_dir)
    report = run_capstone_evaluation(cfg, output_dir=out_dir)

    report_path = Path(args.report_json) if args.report_json else (out_dir / "vlm_pose_robustness_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    status_str = "PASS" if report.release_gate.passed else "FAIL"
    print(
        f"[Pose+Action] flow={report.pose_video.farneback_mean_flow_mag:.2f} | "
        f"PCK@0.15={report.pose_video.pose_pck_015:.3f} | OKS={report.pose_video.pose_coco_oks:.3f} | "
        f"action_acc={report.pose_video.action_grouped_acc:.3f} | leak_gap={report.pose_video.leakage_inflation_gap:.3f}"
    )
    print(
        f"[VLM+POPE] psnr_gain=+{report.vlm_grounding.psnr_gain_db:.2f}dB | "
        f"PixelShuffle={report.vlm_grounding.pixelshuffle_compression_ratio:.1f}x | "
        f"box_iou={report.vlm_grounding.mean_grounding_iou:.3f} | "
        f"POPE_halluc={report.vlm_grounding.pope_grounded_hallucination:.3f}"
    )
    print(
        f"[Robustness+SafeTensors] PatchCore_AUROC={report.robustness.patchcore_image_auroc:.3f} | "
        f"adv={report.robustness.adv_std_patched_acc:.2f}->{report.robustness.adv_defended_patched_acc:.2f} | "
        f"worst_grp={report.robustness.subgroup_hardened_worst_acc:.3f} | "
        f"st_parity={report.safetensors.reload_parity_passed}"
    )
    print(f"Release Gate: {status_str} (failed={report.release_gate.failed_checks})")
    return 0 if report.release_gate.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
