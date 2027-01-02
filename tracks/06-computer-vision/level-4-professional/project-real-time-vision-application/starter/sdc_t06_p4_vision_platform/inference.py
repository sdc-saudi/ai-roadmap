"""Skew-free Pillow EXIF/RGB ingestion, GroupNorm PyTorch detector, SafeTensors SHA-256
checkpointing (<1e-6 parity), ONNX Runtime export (<1e-4 parity), and SAHI tiled batched_nms.
"""

from __future__ import annotations

import hashlib
import io
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors.torch import load_file, save_file
from torchvision.ops import batched_nms, box_iou

from .schemas import DetectedObjectSchema

cv2.setNumThreads(1)
torch.set_num_threads(1)

PLATFORM_CLASSES = ("forklift", "safety_beacon")
Box = tuple[int, int, int, int]


def set_platform_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def decode_skew_free_rgb(image_bytes: bytes) -> tuple[np.ndarray, bool, int]:
    """Decode JPEG/PNG via Pillow, apply ImageOps.exif_transpose, and return canonical RGB uint8."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        orig_orient = int(img.getexif().get(274, 1))
        fixed = ImageOps.exif_transpose(img)
        rgb = np.asarray(fixed.convert("RGB"), dtype=np.uint8).copy()
    return rgb, (orig_orient != 1), orig_orient


def encode_rgb_jpeg(rgb_arr: np.ndarray, quality: int = 92, exif_orientation: int = 1) -> bytes:
    """Encode canonical RGB uint8 numpy array to JPEG bytes with optional EXIF Orientation tag."""
    pil_img = Image.fromarray(rgb_arr)
    buf = io.BytesIO()
    if exif_orientation != 1:
        exif = Image.Exif()
        exif[274] = exif_orientation
        pil_img.save(buf, format="JPEG", quality=quality, exif=exif)
    else:
        pil_img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def draw_industrial_target(canvas: np.ndarray, cls_id: int, cx: int, cy: int) -> Box:
    """Render a 12x12 small industrial object (0=emerald forklift, 1=cyan safety beacon)."""
    h = 6
    x1, y1, x2, y2 = cx - h, cy - h, cx + h, cy + h
    if cls_id == 0:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (24, 232, 84), thickness=-1)
        cv2.rectangle(canvas, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), (18, 120, 48), thickness=1)
    else:
        cv2.circle(canvas, (cx, cy), h, (25, 205, 245), thickness=-1)
        cv2.circle(canvas, (cx, cy), 2, (240, 250, 255), thickness=-1)
    return (x1, y1, x2, y2)


class PlatformSahiDetectorNet(nn.Module):
    """Cross-CPU deterministic GroupNorm stride-8 anchor-free FCN spatial detector."""

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 12, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 12),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, 12, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 12),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, num_classes + 1, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def train_platform_detector(tile_size: int = 64, steps: int = 22, seed: int = 42) -> PlatformSahiDetectorNet:
    """Deterministically train GroupNorm spatial detector on 64x64 industrial tiles."""
    set_platform_seed(seed)
    rng = np.random.default_rng(seed)
    n_tiles = 18
    stride = 8
    grid_n = tile_size // stride

    xs = np.zeros((n_tiles, tile_size, tile_size, 3), dtype=np.uint8)
    ys = np.zeros((n_tiles, grid_n, grid_n), dtype=np.int64)

    for i in range(n_tiles):
        tile = np.full((tile_size, tile_size, 3), (46, 52, 62), dtype=np.uint8)
        # Background distractors (warm skin oval & white plate rectangle) stay class 0
        if i % 3 == 0:
            cv2.ellipse(tile, (16, 48), (8, 9), 0, 0, 360, (216, 168, 136), thickness=-1)
        elif i % 3 == 1:
            cv2.rectangle(tile, (10, 46), (42, 56), (238, 238, 232), thickness=-1)

        used: set[tuple[int, int]] = set()
        for k in range(2):
            cls_id = (i + k) % 2
            gx = 1 + ((i * 3 + k * 2) % (grid_n - 2))
            gy = 1 + ((i * 2 + k * 3) % (grid_n - 4))
            if (gx, gy) in used:
                gx = min(grid_n - 2, gx + 1)
            used.add((gx, gy))
            draw_industrial_target(tile, cls_id, gx * stride + 4, gy * stride + 4)
            ys[i, gy, gx] = cls_id + 1

        xs[i] = np.clip(tile.astype(np.float32) + rng.normal(0.0, 2.5, size=tile.shape), 0, 255).astype(np.uint8)

    x_t = torch.from_numpy(xs.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    y_t = torch.from_numpy(ys)

    model = PlatformSahiDetectorNet(num_classes=len(PLATFORM_CLASSES)).train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.05, weight_decay=1e-4)
    weights = torch.tensor([1.0, 16.0, 16.0], dtype=torch.float32)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(model(x_t), y_t, weight=weights)
        loss.backward()
        opt.step()

    return model.eval()


@dataclass(frozen=True)
class ExportedInferenceArtifacts:
    ort_session: ort.InferenceSession
    safetensors_path: Path
    onnx_path: Path
    safetensors_sha256: str
    onnx_sha256: str
    safetensors_bytes: int
    onnx_bytes: int
    safetensors_reload_max_diff: float
    onnx_ort_max_diff: float


def checkpoint_safetensors_and_export_onnx(
    model: PlatformSahiDetectorNet,
    artifact_dir: Path,
    tile_size: int = 64,
    seed: int = 42,
) -> ExportedInferenceArtifacts:
    """Save/verify SafeTensors (<1e-6 parity) + export ONNX Runtime session (<1e-4 parity)."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    st_path = artifact_dir / "detector_groupnorm.safetensors"
    onnx_path = artifact_dir / "detector_groupnorm.onnx"

    save_file(model.state_dict(), str(st_path))
    st_bytes = st_path.read_bytes()
    st_sha = hashlib.sha256(st_bytes).hexdigest()

    reloaded = PlatformSahiDetectorNet(num_classes=len(PLATFORM_CLASSES)).eval()
    reloaded.load_state_dict(load_file(str(st_path)), strict=True)

    set_platform_seed(seed)
    probe = torch.rand((2, 3, tile_size, tile_size), dtype=torch.float32)
    with torch.no_grad():
        orig_out = model(probe)
        reload_out = reloaded(probe)
    st_diff = float(torch.max(torch.abs(orig_out - reload_out)).item())

    dummy = torch.zeros((1, 3, tile_size, tile_size), dtype=torch.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        torch.onnx.export(
            reloaded,
            (dummy,),
            str(onnx_path),
            input_names=["tile_rgb"],
            output_names=["grid_logits"],
            dynamic_axes={"tile_rgb": {0: "batch"}, "grid_logits": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )

    onnx_raw = onnx_path.read_bytes()
    onnx_sha = hashlib.sha256(onnx_raw).hexdigest()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    ort_out = np.asarray(session.run(None, {"tile_rgb": probe.numpy()})[0], dtype=np.float32)
    ort_diff = float(np.max(np.abs(orig_out.numpy() - ort_out)))

    return ExportedInferenceArtifacts(
        ort_session=session,
        safetensors_path=st_path,
        onnx_path=onnx_path,
        safetensors_sha256=st_sha,
        onnx_sha256=onnx_sha,
        safetensors_bytes=len(st_bytes),
        onnx_bytes=len(onnx_raw),
        safetensors_reload_max_diff=st_diff,
        onnx_ort_max_diff=ort_diff,
    )


def _tile_origins(scene_h: int, scene_w: int, tile_size: int, overlap: float) -> list[tuple[int, int]]:
    step = max(8, int(round(tile_size * (1.0 - overlap))))
    xs = list(range(0, max(1, scene_w - tile_size + 1), step))
    if xs[-1] + tile_size < scene_w:
        xs.append(scene_w - tile_size)
    ys = list(range(0, max(1, scene_h - tile_size + 1), step))
    if ys[-1] + tile_size < scene_h:
        ys.append(scene_h - tile_size)
    return [(x0, y0) for y0 in ys for x0 in xs]


def infer_sahi_tiled_onnx(
    rgb_scene: np.ndarray,
    ort_session: ort.InferenceSession,
    tile_size: int = 64,
    overlap: float = 0.25,
    conf_thresh: float = 0.52,
    nms_iou_thresh: float = 0.35,
) -> list[DetectedObjectSchema]:
    """Run overlapping SAHI tiled inference via ONNX Runtime + TorchVision batched_nms."""
    h, w, _ = rgb_scene.shape
    if h < tile_size or w < tile_size:
        return infer_naive_downscale_onnx(rgb_scene, ort_session, tile_size=tile_size, conf_thresh=conf_thresh)

    origins = _tile_origins(h, w, tile_size=tile_size, overlap=overlap)
    batch_np = np.stack(
        [
            (rgb_scene[y0 : y0 + tile_size, x0 : x0 + tile_size].astype(np.float32) / 255.0).transpose(2, 0, 1)
            for (x0, y0) in origins
        ],
        axis=0,
    )
    logits = np.asarray(ort_session.run(None, {"tile_rgb": batch_np})[0], dtype=np.float32)
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()

    boxes: list[list[float]] = []
    scores: list[float] = []
    labels: list[int] = []
    for t_i, (x0, y0) in enumerate(origins):
        for c_i in range(len(PLATFORM_CLASSES)):
            ys, xs = np.where(probs[t_i, c_i + 1] >= conf_thresh)
            for gy, gx in zip(ys.tolist(), xs.tolist(), strict=True):
                cx = float(x0 + gx * 8 + 4)
                cy = float(y0 + gy * 8 + 4)
                boxes.append([max(0.0, cx - 7.0), max(0.0, cy - 7.0), min(float(w), cx + 7.0), min(float(h), cy + 7.0)])
                scores.append(float(probs[t_i, c_i + 1, gy, gx]))
                labels.append(c_i)

    if not boxes:
        return []

    boxes_t = torch.tensor(boxes, dtype=torch.float32)
    scores_t = torch.tensor(scores, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.int64)
    keep = batched_nms(boxes_t, scores_t, labels_t, iou_threshold=nms_iou_thresh)

    return [
        DetectedObjectSchema(
            class_id=int(labels_t[k].item()),
            class_name=PLATFORM_CLASSES[int(labels_t[k].item())],
            confidence=round(float(scores_t[k].item()), 4),
            box=[round(float(v), 2) for v in boxes_t[k].tolist()],
        )
        for k in keep.tolist()
    ]


def infer_naive_downscale_onnx(
    rgb_scene: np.ndarray,
    ort_session: ort.InferenceSession,
    tile_size: int = 64,
    conf_thresh: float = 0.52,
) -> list[DetectedObjectSchema]:
    """Full-frame resize to 64x64 baseline demonstrating tiny-object recall drop without SAHI."""
    h, w, _ = rgb_scene.shape
    resized = cv2.resize(rgb_scene, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
    inp = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    logits = np.asarray(ort_session.run(None, {"tile_rgb": inp})[0], dtype=np.float32)
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()[0]

    sx, sy = w / float(tile_size), h / float(tile_size)
    out: list[DetectedObjectSchema] = []
    for c_i in range(len(PLATFORM_CLASSES)):
        ys, xs = np.where(probs[c_i + 1] >= conf_thresh)
        for gy, gx in zip(ys.tolist(), xs.tolist(), strict=True):
            cx = (gx * 8 + 4) * sx
            cy = (gy * 8 + 4) * sy
            out.append(
                DetectedObjectSchema(
                    class_id=c_i,
                    class_name=PLATFORM_CLASSES[c_i],
                    confidence=round(float(probs[c_i + 1, gy, gx]), 4),
                    box=[round(cx - 7.0, 2), round(cy - 7.0, 2), round(cx + 7.0, 2), round(cy + 7.0, 2)],
                )
            )
    return out


def compute_scene_recall(preds: list[DetectedObjectSchema], gt_targets: list[tuple[int, Box]]) -> float:
    if not gt_targets:
        return 1.0
    if not preds:
        return 0.0
    pb = torch.tensor([p.box for p in preds], dtype=torch.float32)
    pc = [p.class_id for p in preds]
    hits = 0
    for cid, gb in gt_targets:
        gt_t = torch.tensor([[float(gb[0]), float(gb[1]), float(gb[2]), float(gb[3])]], dtype=torch.float32)
        ious = box_iou(gt_t, pb)[0].tolist()
        if any(iou >= 0.25 and p_cls == cid for iou, p_cls in zip(ious, pc, strict=True)):
            hits += 1
    return hits / float(len(gt_targets))
