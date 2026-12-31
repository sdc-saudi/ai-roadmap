"""Multi-scale RGB video scene synthesis, `transforms.v2` box+mask sync, and `cv2` corruptions."""

from __future__ import annotations

import os
from typing import Any

os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import numpy as np
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

from .schemas import AugmentationSyncAudit, CapstoneP2Config

cv2.setNumThreads(1)
torch.set_num_threads(1)

CLASS_NAMES = {1: "small_beacon", 2: "medium_rover", 3: "large_carrier"}


def _draw_textured_object(
    canvas: np.ndarray,
    mask: np.ndarray,
    cls_id: int,
    box_xyxy: np.ndarray,
    rng: np.random.Generator,
) -> None:
    """Draw a structurally distinct object (`small`, `medium`, or `large`) without trivial color shortcuts."""
    H, W, _ = canvas.shape
    x1 = int(np.clip(round(box_xyxy[0]), 0, W - 2))
    y1 = int(np.clip(round(box_xyxy[1]), 0, H - 2))
    x2 = int(np.clip(round(box_xyxy[2]), x1 + 2, W))
    y2 = int(np.clip(round(box_xyxy[3]), y1 + 2, H))

    # Industrial target material signatures with randomized per-instance brightness & channel jitter
    jitter = rng.integers(-28, 29, size=3)
    if cls_id == 1:
        base_rgb = np.array([225, 135, 75], dtype=np.int32)
        acc_rgb = np.array([95, 50, 35], dtype=np.int32)
    elif cls_id == 2:
        base_rgb = np.array([75, 195, 215], dtype=np.int32)
        acc_rgb = np.array([35, 85, 105], dtype=np.int32)
    else:
        base_rgb = np.array([155, 215, 95], dtype=np.int32)
        acc_rgb = np.array([65, 105, 45], dtype=np.int32)
    c_main = tuple(int(v) for v in np.clip(base_rgb + jitter, 45, 248))
    c_accent = tuple(int(v) for v in np.clip(acc_rgb + jitter // 2, 20, 180))

    if cls_id == 1:
        # Small Beacon (~10x10, area < 144): circular disc + inner crosshair
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        rad = max(min(x2 - x1, y2 - y1) // 2, 3)
        cv2.circle(canvas, (cx, cy), rad, c_main, thickness=-1)
        cv2.circle(canvas, (cx, cy), max(rad - 2, 1), c_accent, thickness=1)
        cv2.line(canvas, (x1 + 1, cy), (x2 - 1, cy), (245, 245, 250), 1)
        cv2.line(canvas, (cx, y1 + 1), (cx, y2 - 1), (245, 245, 250), 1)
        cv2.circle(mask, (cx, cy), rad, int(cls_id), thickness=-1)
    elif cls_id == 2:
        # Medium Rover (~16x14, area in [144, 324)): diamond/triangle wedge polygon + horizontal stripes
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        pts = np.array([[cx, y1], [x2 - 1, cy], [cx, y2 - 1], [x1, cy]], dtype=np.int32)
        cv2.fillConvexPoly(canvas, pts, c_main)
        cv2.line(canvas, (x1 + 2, cy), (x2 - 3, cy), c_accent, 2)
        cv2.polylines(canvas, [pts], isClosed=True, color=(240, 245, 250), thickness=1)
        cv2.fillConvexPoly(mask, pts, int(cls_id))
    else:
        # Large Carrier (~22x18, area >= 324): rectangular cargo frame with diagonal X-brace
        cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), c_main, thickness=-1)
        cv2.line(canvas, (x1 + 1, y1 + 1), (x2 - 2, y2 - 2), c_accent, 2)
        cv2.line(canvas, (x1 + 1, y2 - 2), (x2 - 2, y1 + 1), c_accent, 2)
        cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), (240, 245, 250), 1)
        mask[y1:y2, x1:x2] = int(cls_id)


def _generate_single_video_clip(
    clip_idx: int,
    num_frames: int,
    frame_size: int,
    rng: np.random.Generator,
    with_occlusion_pillar: bool,
    randomize_colors_per_frame: bool = False,
) -> list[dict[str, Any]]:
    """Synthesize one multi-frame RGB video clip containing 1 small, 1 medium, and 1 large moving target."""
    S = frame_size
    scale = S / 64.0
    pillar_x1 = int(round(27 * scale))
    pillar_x2 = int(round(37 * scale))

    # Fixed per-object colors within a single continuous video clip, randomized across clips
    obj_rng_seeds = [int(rng.integers(0, 100_000)) for _ in range(3)]
    direction = 1.0 if (clip_idx % 2 == 0) else -1.0

    # Three non-overlapping vertical lanes so small/medium/large trajectories cleanly cross the pillar
    trajectories = [
        {
            "track_id": 1,
            "cls_id": 1,
            "w": 10.0 * scale,
            "h": 10.0 * scale,
            "x_start": (8.0 if direction > 0 else 56.0) * scale,
            "vx": direction * (48.0 / max(num_frames - 1, 1)) * scale,
            "y_base": (10.0 + (clip_idx % 3) * 1.5) * scale,
            "vy": 0.15 * scale,
        },
        {
            "track_id": 2,
            "cls_id": 2,
            "w": 16.0 * scale,
            "h": 14.0 * scale,
            "x_start": (54.0 if direction > 0 else 10.0) * scale,
            "vx": -direction * (44.0 / max(num_frames - 1, 1)) * scale,
            "y_base": (28.0 + ((clip_idx + 1) % 2) * 1.5) * scale,
            "vy": -0.10 * scale,
        },
        {
            "track_id": 3,
            "cls_id": 3,
            "w": 22.0 * scale,
            "h": 18.0 * scale,
            "x_start": (12.0 if direction > 0 else 52.0) * scale,
            "vx": direction * (40.0 / max(num_frames - 1, 1)) * scale,
            "y_base": 49.0 * scale,
            "vy": -0.12 * scale,
        },
    ]

    clip_frames: list[dict[str, Any]] = []
    bg_tone = rng.integers(22, 46, size=3)

    for t in range(num_frames):
        canvas = np.full((S, S, 3), bg_tone, dtype=np.uint8)
        for g in range(0, S, 16):
            cv2.line(canvas, (g, 0), (g, S - 1), tuple(int(v + 10) for v in bg_tone), 1)
            cv2.line(canvas, (0, g), (S - 1, g), tuple(int(v + 10) for v in bg_tone), 1)

        sem_mask = np.zeros((S, S), dtype=np.uint8)
        boxes_list: list[np.ndarray] = []
        labels_list: list[int] = []
        track_ids_list: list[int] = []
        occ_ratios: list[float] = []

        for idx, tr in enumerate(trajectories):
            cx = tr["x_start"] + tr["vx"] * t
            cy = tr["y_base"] + tr["vy"] * t
            w, h = tr["w"], tr["h"]
            x1 = float(np.clip(cx - 0.5 * w, 1.0, S - w - 1.0))
            y1 = float(np.clip(cy - 0.5 * h, 1.0, S - h - 1.0))
            box = np.array([x1, y1, x1 + w, y1 + h], dtype=np.float32)

            local_rng = (
                np.random.default_rng(int(rng.integers(0, 1_000_000)))
                if randomize_colors_per_frame
                else np.random.default_rng(obj_rng_seeds[idx])
            )
            _draw_textured_object(canvas, sem_mask, tr["cls_id"], box, local_rng)

            if with_occlusion_pillar:
                inter_w = max(0.0, min(float(box[2]), float(pillar_x2)) - max(float(box[0]), float(pillar_x1)))
                occ = inter_w / max(w, 1.0)
            else:
                occ = 0.0

            boxes_list.append(box)
            labels_list.append(int(tr["cls_id"]))
            track_ids_list.append(int(tr["track_id"]))
            occ_ratios.append(float(occ))

        if with_occlusion_pillar:
            # Semi-translucent pillar so FPN detects attenuated features inside the occlusion zone
            overlay = canvas.copy()
            cv2.rectangle(overlay, (pillar_x1, 0), (pillar_x2, S - 1), (72, 78, 92), thickness=-1)
            cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0.0, dst=canvas)

        noise = rng.integers(-5, 6, size=canvas.shape)
        canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        clip_frames.append(
            {
                "clip_id": clip_idx,
                "frame_idx": t,
                "image_rgb": canvas,
                "boxes": np.stack(boxes_list, axis=0),
                "labels": np.asarray(labels_list, dtype=np.int64),
                "track_ids": np.asarray(track_ids_list, dtype=np.int64),
                "mask": sem_mask.astype(np.int64),
                "occ_ratios": np.asarray(occ_ratios, dtype=np.float32),
            }
        )
    return clip_frames


def apply_synchronized_v2_flip(
    image_chw: torch.Tensor,
    boxes_xyxy: torch.Tensor,
    mask_hw: torch.Tensor,
    p_flip: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply `torchvision.transforms.v2` synchronized horizontal flip to Image + BoundingBoxes + Mask."""
    _, H, W = image_chw.shape
    tv_img = tv_tensors.Image(image_chw)
    tv_boxes = tv_tensors.BoundingBoxes(boxes_xyxy, format="XYXY", canvas_size=(H, W))
    tv_mask = tv_tensors.Mask(mask_hw)

    transform = v2.Compose([v2.RandomHorizontalFlip(p=p_flip)])
    out_img, out_boxes, out_mask = transform(tv_img, tv_boxes, tv_mask)
    return torch.as_tensor(out_img), torch.as_tensor(out_boxes), torch.as_tensor(out_mask)


def verify_transforms_v2_sync_contract(frame_sample: dict[str, Any]) -> AugmentationSyncAudit:
    """Verify exact geometric synchronization between flipped RGB image, XYXY boxes, and pixel mask."""
    rgb = frame_sample["image_rgb"]
    H, W, _ = rgb.shape
    img_t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    boxes_t = torch.from_numpy(frame_sample["boxes"]).float()
    mask_t = torch.from_numpy(frame_sample["mask"]).long()

    f_img, f_boxes, f_mask = apply_synchronized_v2_flip(img_t, boxes_t, mask_t, p_flip=1.0)

    expected_boxes = boxes_t.clone()
    expected_boxes[:, 0] = float(W) - boxes_t[:, 2]
    expected_boxes[:, 2] = float(W) - boxes_t[:, 0]
    box_flip_exact = bool(torch.allclose(f_boxes, expected_boxes, atol=1e-4))

    expected_mask = torch.flip(mask_t, dims=[1])
    expected_img = torch.flip(img_t, dims=[2])
    diff = float(max((f_mask - expected_mask).abs().max().item(), (f_img - expected_img).abs().max().item()))
    return AugmentationSyncAudit(
        box_flip_exact=box_flip_exact,
        mask_image_pixel_diff=round(diff, 6),
        synchronized_passed=(box_flip_exact and diff == 0.0),
    )


def apply_corruption_slice(image_rgb: np.ndarray, slice_name: str, seed: int = 42) -> np.ndarray:
    """Apply deterministic `cv2` camera corruption (`clean`, `blur`, `low_light`)."""
    if slice_name == "clean":
        return image_rgb.copy()
    if slice_name == "blur":
        return cv2.GaussianBlur(image_rgb, (3, 3), 0.85)
    if slice_name == "low_light":
        rng = np.random.default_rng(seed)
        norm = image_rgb.astype(np.float32) / 255.0
        darkened = np.power(np.clip(norm, 0.0, 1.0), 1.45) * 0.78
        noisy = darkened + rng.normal(0.0, 0.02, size=darkened.shape).astype(np.float32)
        return np.clip(noisy * 255.0, 0, 255).astype(np.uint8)
    raise ValueError(f"Unknown corruption slice: {slice_name!r}")


def generate_multiscale_video_dataset(config: CapstoneP2Config) -> dict[str, Any]:
    """Generate deterministic multi-clip train (clean + v2 augmented) and occluded val video clips."""
    rng = np.random.default_rng(config.seed)
    train_clips: list[list[dict[str, Any]]] = []
    for c_idx in range(config.train_clips):
        train_clips.append(
            _generate_single_video_clip(
                clip_idx=c_idx,
                num_frames=config.frames_per_clip,
                frame_size=config.frame_size,
                rng=rng,
                with_occlusion_pillar=False,
                randomize_colors_per_frame=True,
            )
        )

    val_clean_clips: list[list[dict[str, Any]]] = []
    val_occluded_clips: list[list[dict[str, Any]]] = []
    for c_idx in range(config.val_clips):
        val_clean_clips.append(
            _generate_single_video_clip(
                clip_idx=100 + c_idx,
                num_frames=config.frames_per_clip,
                frame_size=config.frame_size,
                rng=np.random.default_rng(config.seed + 500 + c_idx),
                with_occlusion_pillar=False,
            )
        )
        val_occluded_clips.append(
            _generate_single_video_clip(
                clip_idx=100 + c_idx,
                num_frames=config.frames_per_clip,
                frame_size=config.frame_size,
                rng=np.random.default_rng(config.seed + 500 + c_idx),
                with_occlusion_pillar=True,
            )
        )

    train_frames = [fr for clip in train_clips for fr in clip]
    val_clean_frames = [fr for clip in val_clean_clips for fr in clip]
    sync_audit = verify_transforms_v2_sync_contract(train_frames[0])

    return {
        "train_frames": train_frames,
        "val_clean_frames": val_clean_frames,
        "val_occluded_clips": val_occluded_clips,
        "sync_audit": sync_audit,
    }
