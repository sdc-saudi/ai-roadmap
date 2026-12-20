#!/usr/bin/env python3
"""Station 11: Production Multimodal Integrations — Binary File Signature Guard,
Pillow Image Processing & 512x512 Vision Tiling Math, PyMuPDF Scanned-vs-Digital PDF Router,
Strict OpenAI Vision Structured Outputs, and Audio Speech-to-Text (STT) Contract.

Dual-Mode Contract:
- `MODE=LIVE_API`: Resolves `OPENAI_API_KEY` via Google Colab Secrets (`google.colab.userdata`)
  first, then environment variables, and sends real `httpx.Client` requests to
  `POST https://api.openai.com/v1/responses` (Vision Structured Outputs) and
  `POST https://api.openai.com/v1/audio/transcriptions` (Audio STT).
- `MODE=OFFLINE_VCR_CASSETTE`: Mounts an isolated `respx.MockRouter` replaying calibrated
  recorded OpenAI JSON responses (`examples/fixtures/recorded_multimodal_cassette.json`)
  against real Pillow/PyMuPDF/WAV binary fixtures for zero-cost deterministic CI & Colab labs.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import math
import os
import struct
import wave
from pathlib import Path
from typing import Any, Literal

import httpx
import respx
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # type: ignore[no-redef]

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
OPENAI_TRANSCRIPTIONS_URL = "https://api.openai.com/v1/audio/transcriptions"
DEFAULT_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
DEFAULT_CASSETTE_PATH = DEFAULT_FIXTURES_DIR / "recorded_multimodal_cassette.json"

MAX_ASSET_BYTES = 10 * 1024 * 1024  # 10 MB ingestion guardrail
MAX_IMAGE_EDGE = 2048
VISION_INPUT_PRICE_PER_1M_USD = 0.40  # gpt-4.1-mini vision input reference rate

RuntimeMode = Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]
VisionDetail = Literal["low", "high"]
IngestRoute = Literal["vision_llm", "document_parser", "scanned_pdf_vision", "audio_stt"]

ALLOWED_EXTENSION_MIMES: dict[str, set[str]] = {
    ".png": {"image/png"},
    ".jpg": {"image/jpeg"},
    ".jpeg": {"image/jpeg"},
    ".webp": {"image/webp"},
    ".pdf": {"application/pdf"},
    ".wav": {"audio/wav"},
    ".mp3": {"audio/mpeg"},
}


# ---------------------------------------------------------------------------
# Custom Exceptions & Dual-Mode Credential Resolution
# ---------------------------------------------------------------------------


class MultimodalValidationError(ValueError):
    """Base error raised when an uploaded binary asset violates signature, integrity, or size rules."""


class MimeSpoofingError(MultimodalValidationError):
    """Raised when binary file signatures are unsupported or contradict the claimed file extension."""


class PayloadTooLargeError(MultimodalValidationError):
    """Raised when an asset exceeds the configured `max_bytes` guardrail."""


def resolve_api_key(secret_name: str = "OPENAI_API_KEY") -> str | None:
    """Resolve provider credentials via Google Colab Secrets (`userdata`) first, then env vars."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        val = userdata.get(secret_name)
        if val:
            return str(val).strip()
    except Exception:
        pass
    env_val = os.getenv(secret_name)
    return env_val.strip() if env_val else None


def build_runtime_mode_banner(*, force_offline: bool = False) -> str:
    """Return an explicit runtime banner separating Live Provider APIs from Offline VCR Cassettes."""
    key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
    if key:
        return (
            "MODE=LIVE_API (OPENAI_API_KEY resolved via Colab Secrets / env; "
            "live httpx Vision Structured Outputs + Audio STT enabled)"
        )
    return (
        "MODE=OFFLINE_VCR_CASSETTE (recorded OpenAI Responses + Audio Transcriptions JSON cassette "
        "mounted via respx over real Pillow/PyMuPDF/WAV binary fixtures — set OPENAI_API_KEY for Live API)"
    )


# ---------------------------------------------------------------------------
# Pillar 1: Binary File Signature & Size Guard
# ---------------------------------------------------------------------------


def sniff_file_signature(raw_bytes: bytes) -> str:
    """Detect canonical MIME type exclusively from binary file signatures (magic bytes)."""
    if not raw_bytes:
        raise MultimodalValidationError("Empty binary payload cannot be ingested.")
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    if raw_bytes.startswith(b"%PDF-"):
        return "application/pdf"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        return "audio/wav"
    if raw_bytes.startswith(b"ID3") or (len(raw_bytes) >= 2 and raw_bytes[:2] in {b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"}):
        return "audio/mpeg"
    raise MimeSpoofingError("Unsupported or spoofed binary file signature.")


def validate_binary_payload(
    raw_bytes: bytes,
    *,
    filename: str | None = None,
    max_bytes: int = MAX_ASSET_BYTES,
) -> tuple[str, str]:
    """Validate payload size, binary file signature, and claimed filename extension; returns (mime, sha256)."""
    if not raw_bytes:
        raise MultimodalValidationError("Empty file payload.")
    if len(raw_bytes) > max_bytes:
        raise PayloadTooLargeError(
            f"Asset size {len(raw_bytes)} bytes exceeds guardrail max_bytes={max_bytes}."
        )

    detected_mime = sniff_file_signature(raw_bytes)
    if filename:
        ext = Path(filename).suffix.lower()
        allowed = ALLOWED_EXTENSION_MIMES.get(ext)
        if ext and allowed is not None and detected_mime not in allowed:
            raise MimeSpoofingError(
                f"MIME Type Spoofing detected: filename {filename!r} claims {ext!r}, "
                f"but binary signature matches {detected_mime!r}."
            )

    digest = hashlib.sha256(raw_bytes).hexdigest()
    return detected_mime, digest


# ---------------------------------------------------------------------------
# Strict Pydantic v2 Contracts (`extra="forbid"`) & Recursive OpenAI Strict Schema
# ---------------------------------------------------------------------------


def enforce_openai_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively normalize a Pydantic JSON Schema for OpenAI `strict: true` Structured Outputs.

    Enforces across root, nested objects, `$defs`, `items`, and `anyOf`/`oneOf`/`allOf`:
    1. `additionalProperties: false`
    2. Every key in `properties` listed in `required`
    3. Zero `default` keys on strict property nodes
    """
    strict_copy: dict[str, Any] = json.loads(json.dumps(schema))

    def _visit(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if node.get("type") == "object" or "properties" in node:
            node["additionalProperties"] = False
            props = node.get("properties")
            if isinstance(props, dict):
                node["required"] = list(props.keys())
                for prop_schema in props.values():
                    if isinstance(prop_schema, dict):
                        prop_schema.pop("default", None)
                        _visit(prop_schema)
        for defs_key in ("$defs", "definitions"):
            defs = node.get(defs_key)
            if isinstance(defs, dict):
                for sub in defs.values():
                    _visit(sub)
        if isinstance(node.get("items"), dict):
            _visit(node["items"])
        for comb_key in ("anyOf", "oneOf", "allOf"):
            comb = node.get(comb_key)
            if isinstance(comb, list):
                for sub in comb:
                    _visit(sub)

    _visit(strict_copy)
    return strict_copy


class VisionTilingEstimate(BaseModel):
    """Exact OpenAI-style 512x512 resolution tiling & token-cost calculation."""

    model_config = ConfigDict(extra="forbid")

    original_width: int = Field(..., ge=1)
    original_height: int = Field(..., ge=1)
    scaled_width: int = Field(..., ge=1)
    scaled_height: int = Field(..., ge=1)
    detail: VisionDetail
    tiles_x: int = Field(..., ge=0)
    tiles_y: int = Field(..., ge=0)
    tile_count: int = Field(..., ge=0)
    estimated_vision_tokens: int = Field(..., ge=85)
    estimated_cost_usd: float = Field(..., ge=0.0)


class VisionImagePayload(BaseModel):
    """Verified, EXIF-transposed, RGB-normalized image ready for a Vision LLM."""

    model_config = ConfigDict(extra="forbid")

    source_mime: str = Field(..., min_length=1)
    normalized_mime: Literal["image/png", "image/jpeg"]
    sha256: str = Field(..., min_length=64, max_length=64)
    byte_size: int = Field(..., ge=1)
    exif_transposed: bool
    tiling: VisionTilingEstimate
    data_uri: str = Field(..., min_length=20)


class PdfPageInspection(BaseModel):
    """Per-page analysis determining whether a PDF page is native digital or scanned raster."""

    model_config = ConfigDict(extra="forbid")

    page_number: int = Field(..., ge=1)
    extractable_chars: int = Field(..., ge=0)
    image_count: int = Field(..., ge=0)
    image_coverage_ratio: float = Field(..., ge=0.0, le=1.0)
    is_scanned: bool
    extracted_text: str = ""
    table_rows: list[list[str]] = Field(default_factory=list)


class PdfInspectionReport(BaseModel):
    """Full PyMuPDF inspection report routing scanned pages to Vision rasterization."""

    model_config = ConfigDict(extra="forbid")

    page_count: int = Field(..., ge=1)
    scanned_page_numbers: list[int] = Field(default_factory=list)
    digital_page_numbers: list[int] = Field(default_factory=list)
    classification: Literal["digital_pdf", "scanned_pdf", "hybrid_pdf"]
    extracted_text: str = ""
    extracted_tables: list[list[list[str]]] = Field(default_factory=list)
    pages: list[PdfPageInspection]


class InvoiceLineItem(BaseModel):
    """Single invoice line item extracted via Vision Structured Outputs."""

    model_config = ConfigDict(extra="forbid")

    description: str = Field(..., min_length=1)
    quantity: int = Field(..., ge=1)
    unit_price_sar: float = Field(..., ge=0.0)
    line_total_sar: float = Field(..., ge=0.0)


class InvoiceExtraction(BaseModel):
    """Strict VLM Structured Output contract with deterministic arithmetic invariant."""

    model_config = ConfigDict(extra="forbid")

    invoice_number: str = Field(..., min_length=1)
    vendor_name: str = Field(..., min_length=1)
    issue_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    currency: Literal["SAR", "USD", "EUR"] = "SAR"
    subtotal_amount: float = Field(..., ge=0.0)
    vat_amount: float = Field(..., ge=0.0)
    total_amount: float = Field(..., ge=0.0)
    line_items: list[InvoiceLineItem] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _verify_invoice_totals(self) -> InvoiceExtraction:
        expected_total = round(self.subtotal_amount + self.vat_amount, 2)
        if abs(expected_total - self.total_amount) > 0.02:
            raise ValueError(
                f"Invoice arithmetic mismatch: subtotal ({self.subtotal_amount}) + "
                f"vat ({self.vat_amount}) = {expected_total} != total ({self.total_amount})."
            )
        return self


class AudioSegment(BaseModel):
    """Timestamped segment returned by Speech-to-Text (`STT`)."""

    model_config = ConfigDict(extra="forbid")

    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., ge=0.0)
    text: str = Field(..., min_length=1)


class AudioTranscriptionResult(BaseModel):
    """Typed Speech-to-Text contract for `/v1/audio/transcriptions`."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(..., min_length=1)
    language: str = Field(..., min_length=2)
    duration_seconds: float = Field(..., gt=0.0)
    text: str = Field(..., min_length=1)
    segments: list[AudioSegment] = Field(default_factory=list)


class UnifiedMultimodalRecord(BaseModel):
    """Canonical RAG-ready record produced across Image, Digital PDF, Scanned PDF, and Audio routes."""

    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(..., min_length=1)
    filename: str = Field(..., min_length=1)
    detected_mime: str = Field(..., min_length=1)
    sha256: str = Field(..., min_length=64, max_length=64)
    byte_size: int = Field(..., ge=1)
    route: IngestRoute
    mode: RuntimeMode
    estimated_vision_tokens: int = Field(..., ge=0)
    searchable_text: str = Field(..., min_length=1)
    image_payloads: list[VisionImagePayload] = Field(default_factory=list)
    pdf_report: PdfInspectionReport | None = None
    invoice_extraction: InvoiceExtraction | None = None
    audio_transcription: AudioTranscriptionResult | None = None

    @computed_field
    @property
    def estimated_vision_cost_usd(self) -> float:
        return round((self.estimated_vision_tokens * VISION_INPUT_PRICE_PER_1M_USD) / 1_000_000.0, 6)


# ---------------------------------------------------------------------------
# Pillar 2: Pillow Image Verification, EXIF Normalization & 512x512 Tiling Math
# ---------------------------------------------------------------------------


def calculate_vision_tokens(
    width: int,
    height: int,
    *,
    detail: VisionDetail = "high",
    price_per_1m_usd: float = VISION_INPUT_PRICE_PER_1M_USD,
) -> VisionTilingEstimate:
    """Compute OpenAI-style 512x512 high/low detail vision tiling and token cost.

    - `detail == "low"`: fixed 85 tokens (0 high-res tiles).
    - `detail == "high"`:
      1. Fit inside 2048x2048 preserving aspect ratio.
      2. Scale so the shortest side is at most 768px.
      3. Tile into 512x512 squares: `85 + 170 * ceil(w/512) * ceil(h/512)`.
    """
    if width < 1 or height < 1:
        raise ValueError(f"Image dimensions must be positive, got ({width}, {height}).")

    if detail == "low":
        tokens = 85
        return VisionTilingEstimate(
            original_width=width,
            original_height=height,
            scaled_width=min(width, 512),
            scaled_height=min(height, 512),
            detail="low",
            tiles_x=0,
            tiles_y=0,
            tile_count=0,
            estimated_vision_tokens=tokens,
            estimated_cost_usd=round((tokens * price_per_1m_usd) / 1_000_000.0, 6),
        )

    w, h = float(width), float(height)
    # Step 1: fit inside 2048 x 2048
    if max(w, h) > 2048.0:
        scale_2048 = 2048.0 / max(w, h)
        w *= scale_2048
        h *= scale_2048

    # Step 2: scale shortest side down to 768 if > 768
    if min(w, h) > 768.0:
        scale_768 = 768.0 / min(w, h)
        w *= scale_768
        h *= scale_768

    scaled_w = max(1, int(round(w)))
    scaled_h = max(1, int(round(h)))
    tiles_x = math.ceil(scaled_w / 512)
    tiles_y = math.ceil(scaled_h / 512)
    tile_count = tiles_x * tiles_y
    tokens = 85 + 170 * tile_count
    return VisionTilingEstimate(
        original_width=width,
        original_height=height,
        scaled_width=scaled_w,
        scaled_height=scaled_h,
        detail="high",
        tiles_x=tiles_x,
        tiles_y=tiles_y,
        tile_count=tile_count,
        estimated_vision_tokens=tokens,
        estimated_cost_usd=round((tokens * price_per_1m_usd) / 1_000_000.0, 6),
    )


def process_image_asset(
    raw_bytes: bytes,
    *,
    source_mime: str,
    detail: VisionDetail = "high",
    max_edge: int = MAX_IMAGE_EDGE,
    output_format: Literal["PNG", "JPEG"] = "PNG",
) -> VisionImagePayload:
    """Verify image integrity via `Pillow`, transpose EXIF orientation, normalize RGB, and encode Data URI."""
    # Pass 1: strict integrity verification catches truncated/corrupted images even with valid headers
    try:
        with Image.open(io.BytesIO(raw_bytes)) as verifier_img:
            verifier_img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise MultimodalValidationError(f"Corrupted or unreadable image payload: {exc}") from exc

    # Pass 2: reopen for pixel operations (Pillow requires reopening after .verify())
    with Image.open(io.BytesIO(raw_bytes)) as img:
        orig_exif = img.getexif()
        orientation_tag = orig_exif.get(274, 1) if orig_exif else 1
        exif_transposed = orientation_tag != 1
        transposed = ImageOps.exif_transpose(img)
        rgb_img = transposed.convert("RGB")
        if max(rgb_img.width, rgb_img.height) > max_edge:
            rgb_img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)

        tiling = calculate_vision_tokens(rgb_img.width, rgb_img.height, detail=detail)
        buf = io.BytesIO()
        save_kwargs: dict[str, Any] = {"optimize": True}
        if output_format == "JPEG":
            save_kwargs["quality"] = 88
        rgb_img.save(buf, format=output_format, **save_kwargs)
        encoded_bytes = buf.getvalue()

    norm_mime: Literal["image/png", "image/jpeg"] = "image/png" if output_format == "PNG" else "image/jpeg"
    b64 = base64.b64encode(encoded_bytes).decode("ascii")
    return VisionImagePayload(
        source_mime=source_mime,
        normalized_mime=norm_mime,
        sha256=hashlib.sha256(encoded_bytes).hexdigest(),
        byte_size=len(encoded_bytes),
        exif_transposed=exif_transposed,
        tiling=tiling,
        data_uri=f"data:{norm_mime};base64,{b64}",
    )


# ---------------------------------------------------------------------------
# Pillar 3: PyMuPDF (`fitz`) Document Inspector & Scanned-vs-Digital Auto-Routing
# ---------------------------------------------------------------------------


def inspect_pdf_document(
    raw_bytes: bytes,
    *,
    max_pages: int = 20,
    min_digital_chars: int = 40,
    scanned_image_coverage_threshold: float = 0.35,
    raster_dpi: int = 150,
    vision_detail: VisionDetail = "high",
) -> tuple[PdfInspectionReport, list[VisionImagePayload]]:
    """Inspect PDF pages with PyMuPDF (`fitz`), extract text/tables, and rasterize scanned pages for Vision."""
    try:
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
    except Exception as exc:
        raise MultimodalValidationError(f"Corrupted or unreadable PDF document: {exc}") from exc

    with doc:
        total_pages = len(doc)
        if total_pages == 0:
            raise MultimodalValidationError("PDF document contains 0 pages.")
        if total_pages > max_pages:
            raise MultimodalValidationError(
                f"PDF page count {total_pages} exceeds guardrail max_pages={max_pages}."
            )

        page_inspections: list[PdfPageInspection] = []
        scanned_pages: list[int] = []
        digital_pages: list[int] = []
        all_text_parts: list[str] = []
        all_tables: list[list[list[str]]] = []
        rasterized_payloads: list[VisionImagePayload] = []

        for page_idx in range(total_pages):
            page = doc[page_idx]
            page_num = page_idx + 1
            text = page.get_text("text").strip()
            non_ws_chars = len("".join(text.split()))

            page_rect = page.rect
            page_area = max(float(page_rect.width * page_rect.height), 1.0)
            image_infos = page.get_image_info(xrefs=True)
            covered_area = 0.0
            for info in image_infos:
                bbox = info.get("bbox")
                if bbox and len(bbox) == 4:
                    w_img = max(0.0, float(bbox[2]) - float(bbox[0]))
                    h_img = max(0.0, float(bbox[3]) - float(bbox[1]))
                    covered_area += w_img * h_img
            coverage_ratio = round(min(1.0, covered_area / page_area), 4)

            is_scanned = non_ws_chars < min_digital_chars and (
                coverage_ratio >= scanned_image_coverage_threshold or len(image_infos) >= 1
            )

            # Extract structured tables on digital pages when present
            page_table_rows: list[list[str]] = []
            if not is_scanned:
                digital_pages.append(page_num)
                if text:
                    all_text_parts.append(f"[Page {page_num}]\n{text}")
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        finder = page.find_tables()
                    for tbl in finder.tables:
                        rows = [[str(cell or "").strip() for cell in row] for row in tbl.extract()]
                        non_empty_rows = [r for r in rows if any(r)]
                        if non_empty_rows:
                            all_tables.append(non_empty_rows)
                            page_table_rows.extend(non_empty_rows)
                except Exception:
                    pass
            else:
                scanned_pages.append(page_num)
                pix = page.get_pixmap(dpi=raster_dpi)
                png_bytes = pix.tobytes("png")
                img_payload = process_image_asset(
                    png_bytes,
                    source_mime="image/png",
                    detail=vision_detail,
                    output_format="PNG",
                )
                rasterized_payloads.append(img_payload)

            page_inspections.append(
                PdfPageInspection(
                    page_number=page_num,
                    extractable_chars=non_ws_chars,
                    image_count=len(image_infos),
                    image_coverage_ratio=coverage_ratio,
                    is_scanned=is_scanned,
                    extracted_text=text,
                    table_rows=page_table_rows,
                )
            )

    if scanned_pages and not digital_pages:
        classification: Literal["digital_pdf", "scanned_pdf", "hybrid_pdf"] = "scanned_pdf"
    elif digital_pages and not scanned_pages:
        classification = "digital_pdf"
    else:
        classification = "hybrid_pdf"

    report = PdfInspectionReport(
        page_count=total_pages,
        scanned_page_numbers=scanned_pages,
        digital_page_numbers=digital_pages,
        classification=classification,
        extracted_text="\n\n".join(all_text_parts),
        extracted_tables=all_tables,
        pages=page_inspections,
    )
    return report, rasterized_payloads


# ---------------------------------------------------------------------------
# Pillar 4: Dual-Mode VLM Structured Extractor + Audio STT Contract
# ---------------------------------------------------------------------------


def load_multimodal_cassette(cassette_path: Path | None = None) -> dict[str, Any]:
    """Load recorded OpenAI Vision + Audio STT VCR cassette fixture."""
    target = cassette_path or DEFAULT_CASSETTE_PATH
    return json.loads(target.read_text(encoding="utf-8"))


class MultimodalGatewayClient:
    """Dual-mode multimodal ingestion & extraction client (`LIVE_API` vs `OFFLINE_VCR_CASSETTE`)."""

    def __init__(
        self,
        *,
        cassette_path: Path | None = None,
        api_key: str | None = None,
        vision_model: str = "gpt-4.1-mini",
        stt_model: str = "gpt-4o-mini-transcribe",
        force_offline: bool = False,
        timeout_seconds: float = 20.0,
    ) -> None:
        self.cassette = load_multimodal_cassette(cassette_path)
        self.vision_model = vision_model
        self.stt_model = stt_model
        self.timeout_seconds = timeout_seconds
        resolved = None if force_offline else (api_key or resolve_api_key("OPENAI_API_KEY"))
        self._api_key = resolved
        self.mode: RuntimeMode = "LIVE_API" if resolved else "OFFLINE_VCR_CASSETTE"

    def build_vision_request_payload(
        self,
        image_payload: VisionImagePayload,
        *,
        asset_id: str,
        prompt: str = "Extract invoice fields strictly matching the JSON schema.",
    ) -> dict[str, Any]:
        """Build OpenAI `/v1/responses` Vision payload with recursive `strict: true` JSON Schema."""
        strict_schema = enforce_openai_strict_schema(InvoiceExtraction.model_json_schema())
        return {
            "model": self.vision_model,
            "metadata": {"asset_id": asset_id},
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {
                            "type": "input_image",
                            "image_url": image_payload.data_uri,
                            "detail": image_payload.tiling.detail,
                        },
                    ],
                }
            ],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "invoice_extraction",
                    "strict": True,
                    "schema": strict_schema,
                }
            },
        }

    def _vcr_vision_handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        fmt = body.get("text", {}).get("format", {})
        if fmt.get("strict") is not True or "schema" not in fmt:
            return httpx.Response(400, json={"error": {"message": "Strict JSON schema is required."}})
        asset_id = str(body.get("metadata", {}).get("asset_id", "default"))
        recordings: dict[str, Any] = self.cassette.get("vision_responses", {})
        recorded = recordings.get(asset_id) or recordings.get("default")
        return httpx.Response(200, json=recorded)

    def _vcr_stt_handler(self, request: httpx.Request) -> httpx.Response:
        raw_body = request.content
        if b"audio/wav" not in raw_body and b"audio/mpeg" not in raw_body and b"file" not in raw_body:
            return httpx.Response(400, json={"error": {"message": "Missing multipart audio file field."}})
        recordings: dict[str, Any] = self.cassette.get("audio_transcriptions", {})
        recorded = recordings.get("default")
        return httpx.Response(200, json=recorded)

    def extract_invoice_from_image(
        self,
        image_payload: VisionImagePayload,
        *,
        asset_id: str,
    ) -> InvoiceExtraction:
        """Execute Vision Structured Outputs request and strictly validate `InvoiceExtraction`."""
        payload = self.build_vision_request_payload(image_payload, asset_id=asset_id)

        if self.mode == "LIVE_API":
            headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(OPENAI_RESPONSES_URL, headers=headers, json=payload)
                resp.raise_for_status()
            data = resp.json()
        else:
            with respx.MockRouter(assert_all_called=True) as mock_router:
                mock_router.post(OPENAI_RESPONSES_URL).mock(side_effect=self._vcr_vision_handler)
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(
                        OPENAI_RESPONSES_URL,
                        headers={"Authorization": "Bearer offline-vcr-cassette", "Content-Type": "application/json"},
                        json=payload,
                    )
                    resp.raise_for_status()
            data = resp.json()

        raw_json_str = data["output"][0]["content"][0]["text"]
        return InvoiceExtraction.model_validate_json(raw_json_str)

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        *,
        filename: str,
        detected_mime: str,
    ) -> AudioTranscriptionResult:
        """Execute Audio Speech-to-Text (`POST /v1/audio/transcriptions`) and return typed result."""
        files = {"file": (filename, audio_bytes, detected_mime)}
        form_data = {"model": self.stt_model, "response_format": "verbose_json"}

        if self.mode == "LIVE_API":
            headers = {"Authorization": f"Bearer {self._api_key}"}
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(OPENAI_TRANSCRIPTIONS_URL, headers=headers, data=form_data, files=files)
                resp.raise_for_status()
            data = resp.json()
        else:
            with respx.MockRouter(assert_all_called=True) as mock_router:
                mock_router.post(OPENAI_TRANSCRIPTIONS_URL).mock(side_effect=self._vcr_stt_handler)
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(
                        OPENAI_TRANSCRIPTIONS_URL,
                        headers={"Authorization": "Bearer offline-vcr-cassette"},
                        data=form_data,
                        files=files,
                    )
                    resp.raise_for_status()
            data = resp.json()

        return AudioTranscriptionResult.model_validate(data)

    def ingest_asset(
        self,
        *,
        asset_id: str,
        raw_bytes: bytes,
        filename: str,
        detail: VisionDetail = "high",
        max_bytes: int = MAX_ASSET_BYTES,
    ) -> UnifiedMultimodalRecord:
        """Full multimodal ingestion router: Signature Guard -> Pillow / PyMuPDF / STT -> Unified Record."""
        detected_mime, sha256 = validate_binary_payload(raw_bytes, filename=filename, max_bytes=max_bytes)

        if detected_mime in {"image/png", "image/jpeg", "image/webp"}:
            img_payload = process_image_asset(raw_bytes, source_mime=detected_mime, detail=detail)
            extraction = self.extract_invoice_from_image(img_payload, asset_id=asset_id)
            searchable = (
                f"[Vision Invoice {extraction.invoice_number}] Vendor={extraction.vendor_name} | "
                f"Date={extraction.issue_date} | Total={extraction.total_amount:.2f} {extraction.currency}"
            )
            return UnifiedMultimodalRecord(
                asset_id=asset_id,
                filename=filename,
                detected_mime=detected_mime,
                sha256=sha256,
                byte_size=len(raw_bytes),
                route="vision_llm",
                mode=self.mode,
                estimated_vision_tokens=img_payload.tiling.estimated_vision_tokens,
                searchable_text=searchable,
                image_payloads=[img_payload],
                invoice_extraction=extraction,
            )

        if detected_mime == "application/pdf":
            pdf_report, rasterized = inspect_pdf_document(raw_bytes, vision_detail=detail)
            if pdf_report.classification == "digital_pdf":
                return UnifiedMultimodalRecord(
                    asset_id=asset_id,
                    filename=filename,
                    detected_mime=detected_mime,
                    sha256=sha256,
                    byte_size=len(raw_bytes),
                    route="document_parser",
                    mode=self.mode,
                    estimated_vision_tokens=0,
                    searchable_text=pdf_report.extracted_text,
                    pdf_report=pdf_report,
                )

            # Scanned or hybrid PDF: route rasterized pages through Vision Structured Outputs
            vision_tokens = sum(p.tiling.estimated_vision_tokens for p in rasterized)
            extraction = self.extract_invoice_from_image(rasterized[0], asset_id=asset_id)
            searchable = (
                f"[Scanned PDF -> Vision {extraction.invoice_number}] Vendor={extraction.vendor_name} | "
                f"Total={extraction.total_amount:.2f} {extraction.currency} | "
                f"ScannedPages={pdf_report.scanned_page_numbers}"
            )
            return UnifiedMultimodalRecord(
                asset_id=asset_id,
                filename=filename,
                detected_mime=detected_mime,
                sha256=sha256,
                byte_size=len(raw_bytes),
                route="scanned_pdf_vision",
                mode=self.mode,
                estimated_vision_tokens=vision_tokens,
                searchable_text=searchable,
                image_payloads=rasterized,
                pdf_report=pdf_report,
                invoice_extraction=extraction,
            )

        # Audio route (WAV / MP3) -> Speech-to-Text
        stt_result = self.transcribe_audio(raw_bytes, filename=filename, detected_mime=detected_mime)
        return UnifiedMultimodalRecord(
            asset_id=asset_id,
            filename=filename,
            detected_mime=detected_mime,
            sha256=sha256,
            byte_size=len(raw_bytes),
            route="audio_stt",
            mode=self.mode,
            estimated_vision_tokens=0,
            searchable_text=f"[Audio STT ({stt_result.language}, {stt_result.duration_seconds:.1f}s)] {stt_result.text}",
            audio_transcription=stt_result,
        )


# ---------------------------------------------------------------------------
# Deterministic Real Binary Fixture Builders (Pillow + PyMuPDF + stdlib wave)
# ---------------------------------------------------------------------------


def build_sample_invoice_png_bytes(
    *,
    width: int = 1600,
    height: int = 1200,
    invoice_number: str = "INV-2026-0841",
    vendor: str = "SDC Cloud Services Ltd.",
) -> bytes:
    """Render a real high-resolution RGB invoice PNG image using Pillow."""
    img = Image.new("RGB", (width, height), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(40, 40), (width - 40, 170)], fill=(15, 23, 42))
    draw.text((70, 85), f"TAX INVOICE  |  {vendor}  |  {invoice_number}", fill=(255, 255, 255))
    draw.rectangle([(40, 200), (width - 40, height - 60)], outline=(148, 163, 184), width=3)
    lines = [
        f"Invoice No : {invoice_number}",
        "Issue Date : 2026-11-15",
        "Currency   : SAR",
        "---------------------------------------------------------------",
        "1. Managed Qdrant Vector Cluster (1 mo)   Qty: 1   2500.00 SAR",
        "2. GPU Reranker Inference Node  (1 mo)    Qty: 1   1500.00 SAR",
        "---------------------------------------------------------------",
        "Subtotal   : 4000.00 SAR",
        "VAT (15%)  :  600.00 SAR",
        "TOTAL DUE  : 4600.00 SAR",
    ]
    y = 250
    for line in lines:
        draw.text((80, y), line, fill=(15, 23, 42))
        y += 65
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def build_sample_digital_pdf_bytes() -> bytes:
    """Create a real 2-page native digital PDF with selectable text and a structured SLA table via PyMuPDF."""
    doc = fitz.open()
    page1 = doc.new_page(width=595, height=842)
    page1.insert_text(
        (50, 60),
        "SDC AI Engineering - Multimodal Ingestion Policy (Digital PDF)\n"
        "Document ID: POL-MM-2026 | Effective: 2026-11-01\n\n"
        "Section 1: Digital PDFs MUST be parsed with PyMuPDF before invoking Vision LLMs.\n"
        "Routing selectable digital documents directly saves 100% of vision token overhead\n"
        "while preserving exact table structure and numeric precision for RAG indexing.",
        fontsize=11,
    )
    # Draw an explicit bordered table so page.find_tables() detects structured rows cleanly
    headers = ["Route", "Input Type", "Vision Tokens", "p95 SLA"]
    rows = [
        ["Document Parser", "Digital PDF", "0", "35ms"],
        ["Vision LLM", "PNG / JPEG", "85 - 1105", "1800ms"],
        ["Scanned PDF Vision", "Scanned PDF", "765 / page", "2400ms"],
        ["Audio STT", "WAV / MP3", "0 (Audio)", "1200ms"],
    ]
    x0, y0 = 50, 220
    col_widths = [130, 120, 120, 100]
    row_h = 28
    all_rows = [headers, *rows]
    for r_idx, row in enumerate(all_rows):
        cx = x0
        cy = y0 + r_idx * row_h
        for c_idx, cell in enumerate(row):
            rect = fitz.Rect(cx, cy, cx + col_widths[c_idx], cy + row_h)
            page1.draw_rect(rect, color=(0.2, 0.2, 0.2), width=0.8)
            page1.insert_text((cx + 6, cy + 18), cell, fontsize=9.5)
            cx += col_widths[c_idx]

    page2 = doc.new_page(width=595, height=842)
    page2.insert_text(
        (50, 60),
        "Section 2: Security & Size Guardrails\n"
        "- Verify binary file signatures (magic bytes) before trusting file extensions.\n"
        "- Reject MIME Type Spoofing and files exceeding 10 MB.\n"
        "- Enforce OpenAI strict JSON Schema (additionalProperties: false, zero default keys).",
        fontsize=11,
    )
    pdf_bytes = doc.tobytes(deflate=True)
    doc.close()
    return pdf_bytes


def build_sample_scanned_pdf_bytes() -> bytes:
    """Create a real scanned PDF whose page consists solely of a rasterized receipt JPEG (0 selectable text)."""
    receipt_png = build_sample_invoice_png_bytes(
        width=900,
        height=1200,
        invoice_number="RCPT-2026-0192",
        vendor="Riyadh Data Center Co.",
    )
    with Image.open(io.BytesIO(receipt_png)) as im:
        jpg_buf = io.BytesIO()
        im.convert("RGB").save(jpg_buf, format="JPEG", quality=82, optimize=True)
        receipt_jpg = jpg_buf.getvalue()
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(fitz.Rect(30, 30, 565, 812), stream=receipt_jpg)
    pdf_bytes = doc.tobytes(deflate=True)
    doc.close()
    return pdf_bytes


def build_sample_wav_bytes(*, duration_sec: float = 0.2, sample_rate: int = 16000) -> bytes:
    """Create a real valid 16kHz mono PCM WAV binary clip using Python stdlib `wave`."""
    num_frames = int(duration_sec * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        # Subtle 440Hz sine tone (valid PCM samples, ~6.4 KB)
        samples = [
            int(2000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            for i in range(num_frames)
        ]
        wf.writeframes(struct.pack(f"<{num_frames}h", *samples))
    return buf.getvalue()


def main() -> int:
    print(build_runtime_mode_banner(force_offline=True))
    client = MultimodalGatewayClient(force_offline=True)

    fixtures = [
        ("IMG-INV-01", "sample_invoice.png", DEFAULT_FIXTURES_DIR / "sample_invoice.png"),
        ("PDF-DIG-01", "sample_digital_policy.pdf", DEFAULT_FIXTURES_DIR / "sample_digital_policy.pdf"),
        ("PDF-SCN-01", "sample_scanned_receipt.pdf", DEFAULT_FIXTURES_DIR / "sample_scanned_receipt.pdf"),
        ("AUD-STT-01", "sample_support_call.wav", DEFAULT_FIXTURES_DIR / "sample_support_call.wav"),
    ]

    header = f"{'Asset ID':<12} | {'MIME Type':<17} | {'Route':<20} | {'Vision Toks':>11} | {'Est. USD':>9}"
    print("\n" + header)
    print("-" * len(header))
    for asset_id, fname, fpath in fixtures:
        raw = fpath.read_bytes()
        record = client.ingest_asset(asset_id=asset_id, raw_bytes=raw, filename=fname, detail="high")
        print(
            f"{record.asset_id:<12} | {record.detected_mime:<17} | {record.route:<20} | "
            f"{record.estimated_vision_tokens:>11d} | ${record.estimated_vision_cost_usd:>8.6f}"
        )

    # Demonstrate spoofing rejection
    try:
        validate_binary_payload(b"MZ\x90\x00spoofed_executable", filename="fake_invoice.png")
        raise AssertionError("Spoofed EXE must be rejected")
    except MimeSpoofingError as exc:
        print(f"\nSecurity Guard OK -> Rejected spoofed upload: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
