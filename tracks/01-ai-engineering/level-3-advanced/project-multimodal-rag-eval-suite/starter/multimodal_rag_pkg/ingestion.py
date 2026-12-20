"""Real Multimodal Ingestion using Pillow + PyMuPDF over binary PNG, digital PDF, and scanned PDF fixtures."""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # type: ignore[no-redef]

from .schemas import IngestedAsset, ModalityRoute

DEFAULT_FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"
DEFAULT_MANIFEST_PATH = DEFAULT_FIXTURES_DIR / "multimodal_assets_manifest.json"
MAX_ASSET_BYTES = 10 * 1024 * 1024
SCANNED_PDF_MIN_CHARS = 25

ALLOWED_EXTENSION_MIMES: dict[str, set[str]] = {
    ".png": {"image/png"},
    ".jpg": {"image/jpeg"},
    ".jpeg": {"image/jpeg"},
    ".pdf": {"application/pdf"},
}


class MultimodalIngestionError(ValueError):
    """Raised when an uploaded binary asset fails integrity, signature, or size validation."""


class MimeSpoofingError(MultimodalIngestionError):
    """Raised when binary file signatures contradict the declared filename extension."""


def sniff_file_signature(raw_bytes: bytes) -> str:
    """Detect canonical MIME type strictly from binary file signatures."""
    if not raw_bytes:
        raise MultimodalIngestionError("Empty binary payload cannot be ingested.")
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes.startswith(b"%PDF-"):
        return "application/pdf"
    raise MimeSpoofingError("Unsupported or unrecognized binary file signature.")


def compute_vision_tile_budget(width: int, height: int) -> dict[str, int]:
    """Compute OpenAI high-detail 512x512 vision tiling budget (85 base + 170/tile)."""
    tiles_x = max(1, math.ceil(width / 512))
    tiles_y = max(1, math.ceil(height / 512))
    total_tiles = tiles_x * tiles_y
    return {
        "width": width,
        "height": height,
        "tiles": total_tiles,
        "estimated_vision_tokens": 85 + 170 * total_tiles,
    }


def ingest_binary_asset(
    *,
    asset_id: str,
    filename: str,
    raw_bytes: bytes,
    tenant_id: str,
    allowed_roles: list[str],
    clearance_level: int,
    topic: str,
    title: str,
    vision_caption: str = "",
) -> IngestedAsset:
    """Validate binary signature, parse image via Pillow or PDF via PyMuPDF, and route modality."""
    if len(raw_bytes) > MAX_ASSET_BYTES:
        raise MultimodalIngestionError(f"Asset {asset_id} exceeds {MAX_ASSET_BYTES} bytes limit.")

    detected_mime = sniff_file_signature(raw_bytes)
    ext = Path(filename).suffix.lower()
    expected_mimes = ALLOWED_EXTENSION_MIMES.get(ext)
    if not expected_mimes or detected_mime not in expected_mimes:
        raise MimeSpoofingError(
            f"Extension {ext!r} contradicts binary file signature {detected_mime!r} for asset {asset_id}."
        )

    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()[:16]
    meta: dict[str, Any] = {
        "filename": filename,
        "size_bytes": len(raw_bytes),
        "sha256_prefix": sha256_hex,
    }

    if detected_mime in {"image/png", "image/jpeg"}:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img_fixed = ImageOps.exif_transpose(img)
                width, height = img_fixed.size
                color_mode = img_fixed.mode
        except UnidentifiedImageError as exc:
            raise MultimodalIngestionError(f"Corrupt image payload for {asset_id}") from exc

        tile_info = compute_vision_tile_budget(width, height)
        meta.update({"color_mode": color_mode, **tile_info})
        modality: ModalityRoute = "vision_llm"
        extracted_text = vision_caption.strip() or f"Image asset {title} ({width}x{height})"
    else:
        # Real PyMuPDF digital-vs-scanned PDF routing
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        try:
            page_count = doc.page_count
            extracted_pages = [page.get_text("text").strip() for page in doc]
        finally:
            doc.close()

        combined_pdf_text = "\n".join(p for p in extracted_pages if p).strip()
        meta.update({"page_count": page_count, "extracted_char_count": len(combined_pdf_text)})
        if len(combined_pdf_text) >= SCANNED_PDF_MIN_CHARS:
            modality = "document_parser"
            extracted_text = combined_pdf_text
        else:
            modality = "scanned_pdf_vision"
            extracted_text = vision_caption.strip() or f"Scanned PDF ({page_count} pages): {title}"

    return IngestedAsset(
        asset_id=asset_id,
        tenant_id=tenant_id,
        allowed_roles=[r.lower() for r in allowed_roles],
        clearance_level=clearance_level,
        modality=modality,
        mime_type=detected_mime,
        title=title,
        topic=topic,
        extracted_text=extracted_text,
        metadata=meta,
    )


def load_manifest_assets(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    fixtures_dir: Path | None = None,
) -> tuple[list[IngestedAsset], int]:
    """Load and parse all real binary PNG/PDF assets plus bilingual policy chunks from manifest."""
    base_dir = fixtures_dir if fixtures_dir is not None else manifest_path.parent
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    assets: list[IngestedAsset] = []
    binary_count = 0

    for item in raw.get("binary_assets", []):
        file_path = base_dir / item["filename"]
        asset = ingest_binary_asset(
            asset_id=item["asset_id"],
            filename=item["filename"],
            raw_bytes=file_path.read_bytes(),
            tenant_id=item["tenant_id"],
            allowed_roles=item["allowed_roles"],
            clearance_level=int(item["clearance_level"]),
            topic=item["topic"],
            title=item["title"],
            vision_caption=item.get("vision_caption", ""),
        )
        assets.append(asset)
        binary_count += 1

    for item in raw.get("text_assets", []):
        assets.append(
            IngestedAsset(
                asset_id=item["asset_id"],
                tenant_id=item["tenant_id"],
                allowed_roles=[r.lower() for r in item["allowed_roles"]],
                clearance_level=int(item["clearance_level"]),
                modality="text_chunk",
                mime_type="text/plain",
                title=item["title"],
                topic=item["topic"],
                extracted_text=item["content"],
                metadata={"source": "manifest_text"},
            )
        )

    return assets, binary_count
