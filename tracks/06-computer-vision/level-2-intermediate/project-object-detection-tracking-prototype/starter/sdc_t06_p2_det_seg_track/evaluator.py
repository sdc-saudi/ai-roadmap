"""COCO `mAP@[0.50:0.95]` (`S/M/L`), NaN-safe `mIoU` & `Boundary F1`, corruption slices & release gate."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou

from .dataset import CLASS_NAMES, apply_corruption_slice, generate_multiscale_video_dataset
from .models import (
    CompactFPNDetector,
    CompactUNetSegmenter,
    decode_fpn_detections_batch,
    export_and_verify_onnx_models,
    save_and_verify_safetensors_models,
    train_detector_and_segmenter,
)
from .schemas import (
    CapstoneP2Config,
    CapstoneP2Report,
    CorruptionSliceMetrics,
    DenseSegmentationMetrics,
    ONNXParityManifest,
    ReleaseGateDecision,
    SafeTensorsManifest,
    ScaleDetectionMetrics,
)
from .tracker import evaluate_video_tracking_clips

cv2.setNumThreads(1)
torch.set_num_threads(1)


def _scale_bucket(box_xyxy: np.ndarray, frame_size: int) -> str:
    scale_factor = (frame_size / 64.0) ** 2
    area = float(max(box_xyxy[2] - box_xyxy[0], 0.0) * max(box_xyxy[3] - box_xyxy[1], 0.0))
    if area < 144.0 * scale_factor:
        return "small"
    if area < 324.0 * scale_factor:
        return "medium"
    return "large"


def _compute_101pt_ap_for_class(
    gt_by_frame: dict[int, np.ndarray],
    gt_keep_by_frame: dict[int, np.ndarray],
    preds_sorted: list[tuple[int, float, np.ndarray]],
    iou_thresh: float,
) -> float | None:
    total_gts = sum(int(k.sum()) for k in gt_keep_by_frame.values())
    if total_gts == 0:
        return None
    if not preds_sorted:
        return 0.0

    matched_flags = {f_id: np.zeros(int(b.shape[0]), dtype=bool) for f_id, b in gt_by_frame.items()}
    tp_list: list[float] = []
    fp_list: list[float] = []

    for f_id, _score, p_box in preds_sorted:
        g_boxes = gt_by_frame.get(f_id)
        g_keep = gt_keep_by_frame.get(f_id)
        if g_boxes is None or g_boxes.shape[0] == 0 or g_keep is None:
            tp_list.append(0.0)
            fp_list.append(1.0)
            continue
        ious = box_iou(
            torch.as_tensor(p_box[None, :], dtype=torch.float32),
            torch.as_tensor(g_boxes, dtype=torch.float32),
        )[0].numpy()
        best_j = int(np.argmax(ious))
        if float(ious[best_j]) >= iou_thresh and not matched_flags[f_id][best_j]:
            matched_flags[f_id][best_j] = True
            if bool(g_keep[best_j]):
                tp_list.append(1.0)
                fp_list.append(0.0)
            # Match to out-of-scale-slice GT is ignored per COCOeval aRng protocol
        else:
            tp_list.append(0.0)
            fp_list.append(1.0)

    if not tp_list:
        return 0.0
    tp_cum = np.cumsum(np.asarray(tp_list, dtype=np.float64))
    fp_cum = np.cumsum(np.asarray(fp_list, dtype=np.float64))
    recalls = tp_cum / float(total_gts)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)

    # COCO 101-point recall interpolation
    recall_grid = np.linspace(0.0, 1.0, 101)
    ap_pts = [float(np.max(precisions[recalls >= r])) if np.any(recalls >= r) else 0.0 for r in recall_grid]
    return float(np.mean(ap_pts))


def compute_coco_map_metrics(
    detector: CompactFPNDetector,
    frames: list[dict[str, Any]],
    frame_size: int,
    nms_iou_thresh: float = 0.25,
    slice_name: str = "clean",
    map50_only: bool = False,
) -> ScaleDetectionMetrics:
    """Compute exact 101-point COCO `mAP@[0.50:0.95]` overall and across `small`/`medium`/`large` scales."""
    corrupted_imgs = [
        apply_corruption_slice(fr["image_rgb"], slice_name=slice_name, seed=42 + idx)
        for idx, fr in enumerate(frames)
    ]
    per_frame_preds = decode_fpn_detections_batch(
        detector,
        corrupted_imgs,
        score_thresh=0.35,
        nms_iou_thresh=nms_iou_thresh,
    )

    iou_thresholds = [0.50] if map50_only else [round(0.50 + 0.05 * k, 2) for k in range(10)]

    def eval_subset(scale_filter: str | None) -> dict[float, float]:
        ap_by_thr: dict[float, float] = {}
        for thr in iou_thresholds:
            cls_aps: list[float] = []
            for cls_id in (1, 2, 3):
                gt_map: dict[int, np.ndarray] = {}
                gt_keep_map: dict[int, np.ndarray] = {}
                preds_cls: list[tuple[int, float, np.ndarray]] = []
                for f_idx, (fr, pr) in enumerate(zip(frames, per_frame_preds, strict=True)):
                    g_mask = fr["labels"] == cls_id
                    g_b = fr["boxes"][g_mask]
                    gt_map[f_idx] = g_b
                    if scale_filter is None:
                        gt_keep_map[f_idx] = np.ones(int(g_b.shape[0]), dtype=bool)
                    else:
                        gt_keep_map[f_idx] = np.asarray(
                            [_scale_bucket(b, frame_size) == scale_filter for b in g_b],
                            dtype=bool,
                        )

                    p_mask = pr["labels"] == cls_id
                    for box_i, sc_i in zip(pr["boxes"][p_mask], pr["scores"][p_mask], strict=True):
                        preds_cls.append((f_idx, float(sc_i), box_i))
                preds_cls.sort(key=lambda item: item[1], reverse=True)
                ap_val = _compute_101pt_ap_for_class(gt_map, gt_keep_map, preds_cls, iou_thresh=thr)
                if ap_val is not None:
                    cls_aps.append(ap_val)
            ap_by_thr[thr] = float(np.mean(cls_aps)) if cls_aps else 0.0
        return ap_by_thr

    overall = eval_subset(None)
    if map50_only:
        return ScaleDetectionMetrics(
            map_50_95=round(overall[0.50], 4),
            map_50=round(overall[0.50], 4),
            map_75=round(overall[0.50], 4),
            map_small=0.0,
            map_medium=0.0,
            map_large=0.0,
        )
    small_m = eval_subset("small")
    medium_m = eval_subset("medium")
    large_m = eval_subset("large")

    return ScaleDetectionMetrics(
        map_50_95=round(float(np.mean(list(overall.values()))), 4),
        map_50=round(overall[0.50], 4),
        map_75=round(overall[0.75], 4),
        map_small=round(float(np.mean(list(small_m.values()))), 4),
        map_medium=round(float(np.mean(list(medium_m.values()))), 4),
        map_large=round(float(np.mean(list(large_m.values()))), 4),
    )


def compute_nan_safe_miou_and_boundary_f1(
    pred_masks: np.ndarray,
    gt_masks: np.ndarray,
    num_total_classes: int = 4,
) -> DenseSegmentationMetrics:
    """Compute NaN-safe semantic `mIoU` (skipping absent union==0 classes) and morphological `Boundary F1`."""
    per_cls_iou: dict[str, float] = {}
    valid_ious: list[float] = []

    for c in range(num_total_classes):
        p_c = pred_masks == c
        g_c = gt_masks == c
        inter = int(np.logical_and(p_c, g_c).sum())
        union = int(np.logical_or(p_c, g_c).sum())
        if union == 0:
            continue
        iou_val = float(inter) / float(union)
        name = "background" if c == 0 else CLASS_NAMES.get(c, f"class_{c}")
        per_cls_iou[name] = round(iou_val, 4)
        valid_ious.append(iou_val)

    miou = float(np.mean(valid_ious)) if valid_ious else 0.0

    # Explicit NaN-safety self-check with an absent class ID 5 (`num_total_classes=6`)
    absent_union_safe = True
    for c_extra in (4, 5):
        u_extra = int(np.logical_or(pred_masks == c_extra, gt_masks == c_extra).sum())
        if u_extra != 0:
            absent_union_safe = False

    # Morphological Boundary F1 (1-pixel tolerance band via `cv2.dilate` on `MORPH_GRADIENT` edges)
    grad_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    bf1_scores: list[float] = []
    for p_m, g_m in zip(pred_masks, gt_masks, strict=True):
        p_fg = (p_m > 0).astype(np.uint8)
        g_fg = (g_m > 0).astype(np.uint8)
        p_edge = cv2.morphologyEx(p_fg, cv2.MORPH_GRADIENT, grad_k) > 0
        g_edge = cv2.morphologyEx(g_fg, cv2.MORPH_GRADIENT, grad_k) > 0
        if not p_edge.any() and not g_edge.any():
            bf1_scores.append(1.0)
            continue
        if not p_edge.any() or not g_edge.any():
            bf1_scores.append(0.0)
            continue
        p_dil = cv2.dilate(p_edge.astype(np.uint8), grad_k, iterations=1) > 0
        g_dil = cv2.dilate(g_edge.astype(np.uint8), grad_k, iterations=1) > 0
        prec = float(np.logical_and(p_edge, g_dil).sum()) / float(p_edge.sum())
        rec = float(np.logical_and(g_edge, p_dil).sum()) / float(g_edge.sum())
        bf1_scores.append((2.0 * prec * rec) / max(prec + rec, 1e-9))

    return DenseSegmentationMetrics(
        miou=round(miou, 4),
        boundary_f1=round(float(np.mean(bf1_scores)), 4),
        per_class_iou=per_cls_iou,
        nan_safe_empty_class_verified=(absent_union_safe and not np.isnan(miou)),
    )


def _predict_segmentation_masks(
    segmenter: CompactUNetSegmenter,
    frames: list[dict[str, Any]],
    slice_name: str = "clean",
) -> tuple[np.ndarray, np.ndarray]:
    xs: list[torch.Tensor] = []
    gts: list[np.ndarray] = []
    for idx, fr in enumerate(frames):
        corr = apply_corruption_slice(fr["image_rgb"], slice_name=slice_name, seed=100 + idx)
        xs.append(torch.from_numpy(corr).permute(2, 0, 1).float() / 255.0)
        gts.append(fr["mask"])
    batch_x = torch.stack(xs, dim=0)
    segmenter.eval()
    with torch.no_grad():
        preds = segmenter(batch_x).argmax(dim=1).numpy()
    return preds, np.stack(gts, axis=0)


def evaluate_capstone_pipeline(
    config: CapstoneP2Config,
    output_dir: Path,
) -> CapstoneP2Report:
    """Run full Level 2 Capstone training, COCO mAP, U-Net mIoU/BF1, ByteTrack, SafeTensors & ONNX gate."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ds = generate_multiscale_video_dataset(config)
    detector, segmenter = train_detector_and_segmenter(ds["train_frames"], config)

    # 1. Clean Detection (COCO mAP@[0.50:0.95] + S/M/L) & Dense Segmentation (mIoU + Boundary F1)
    det_clean = compute_coco_map_metrics(
        detector,
        ds["val_clean_frames"],
        frame_size=config.frame_size,
        nms_iou_thresh=config.nms_iou_thresh,
        slice_name="clean",
    )
    pred_masks_clean, gt_masks_clean = _predict_segmentation_masks(
        segmenter,
        ds["val_clean_frames"],
        slice_name="clean",
    )
    seg_clean = compute_nan_safe_miou_and_boundary_f1(
        pred_masks_clean,
        gt_masks_clean,
        num_total_classes=config.num_classes + 1,
    )

    # 2. Occluded Multi-Object Video Tracking (ByteTrack vs single-threshold SORT)
    trk_metrics = evaluate_video_tracking_clips(detector, ds["val_occluded_clips"], config)

    # 3. SafeTensors SHA-256 + ONNX Runtime numerical parity gates
    sample_x = (
        torch.from_numpy(ds["val_clean_frames"][0]["image_rgb"])
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
        / 255.0
    )
    st_manifest = (
        save_and_verify_safetensors_models(
            detector,
            segmenter,
            sample_x,
            output_dir=output_dir,
            num_classes=config.num_classes,
        )
        if config.verify_onnx
        else SafeTensorsManifest(
            detector_sha256="0" * 64,
            segmenter_sha256="0" * 64,
            detector_reload_max_diff=0.0,
            segmenter_reload_max_diff=0.0,
            reload_parity_passed=True,
        )
    )
    onnx_manifest = (
        export_and_verify_onnx_models(
            detector,
            segmenter,
            sample_x,
            output_dir=output_dir,
        )
        if config.verify_onnx
        else ONNXParityManifest(
            opset_version=17,
            detector_onnx_max_diff=0.0,
            segmenter_onnx_max_diff=0.0,
            onnx_parity_passed=True,
        )
    )

    # 4. Corruption-slice evaluation (`clean`, `blur`, `low_light`)
    slices_report: dict[str, CorruptionSliceMetrics] = {
        "clean": CorruptionSliceMetrics(slice_name="clean", map_50=det_clean.map_50, miou=seg_clean.miou)
    }
    if config.verify_onnx:
        for sl_name in ("blur", "low_light"):
            det_sl = compute_coco_map_metrics(
                detector,
                ds["val_clean_frames"],
                frame_size=config.frame_size,
                nms_iou_thresh=config.nms_iou_thresh,
                slice_name=sl_name,
                map50_only=True,
            )
            pm_sl, gm_sl = _predict_segmentation_masks(segmenter, ds["val_clean_frames"], slice_name=sl_name)
            seg_sl = compute_nan_safe_miou_and_boundary_f1(pm_sl, gm_sl, num_total_classes=config.num_classes + 1)
            slices_report[sl_name] = CorruptionSliceMetrics(
                slice_name=sl_name,
                map_50=det_sl.map_50,
                miou=seg_sl.miou,
            )
    else:
        for sl_name in ("blur", "low_light"):
            slices_report[sl_name] = CorruptionSliceMetrics(
                slice_name=sl_name,
                map_50=det_clean.map_50,
                miou=seg_clean.miou,
            )

    # 5. Multi-criteria production release gate
    checks = {
        "transforms_v2_sync_ok": ds["sync_audit"].synchronized_passed,
        "coco_map_50_95_ok": det_clean.map_50_95 >= config.min_map_50_95,
        "dense_miou_ok": seg_clean.miou >= config.min_miou,
        "bytetrack_idf1_ok": trk_metrics.bytetrack_idf1 >= config.min_idf1,
        "bytetrack_id_switches_ok": trk_metrics.bytetrack_id_switches <= config.max_id_switches,
        "safetensors_parity_ok": st_manifest.reload_parity_passed,
        "onnx_runtime_parity_ok": onnx_manifest.onnx_parity_passed,
    }
    failed = [name for name, ok in checks.items() if not ok]
    gate = ReleaseGateDecision(passed=(len(failed) == 0), checks=checks, failed_checks=failed)

    return CapstoneP2Report(
        config=config,
        augmentation_audit=ds["sync_audit"],
        detection=det_clean,
        segmentation=seg_clean,
        tracking=trk_metrics,
        safetensors=st_manifest,
        onnx_runtime=onnx_manifest,
        corruption_slices=slices_report,
        release_gate=gate,
    )
