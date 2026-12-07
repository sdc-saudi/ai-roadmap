#!/usr/bin/env python3
"""Station 11 Example: Multimodal file magic-byte validator, size guard, and unified payload builder."""

from __future__ import annotations

import base64
from dataclasses import dataclass

MAX_ASSET_BYTES = 5 * 1024 * 1024  # 5 MB safety limit


@dataclass(frozen=True)
class UnifiedIngestItem:
    asset_id: str
    detected_mime: str
    route: str  # "vision_llm" | "document_parser"
    searchable_summary: str
    data_uri: str | None = None


def sniff_magic_mime(raw_bytes: bytes) -> str:
    """Inspect binary file signatures instead of trusting user-supplied extensions."""
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes.startswith(b"%PDF-"):
        return "application/pdf"
    raise ValueError("Unsupported or spoofed binary file signature.")


def route_multimodal_asset(
    asset_id: str,
    raw_bytes: bytes,
    max_bytes: int = MAX_ASSET_BYTES,
) -> UnifiedIngestItem:
    if not raw_bytes:
        raise ValueError("Empty file payload.")
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"Asset exceeds max allowed size ({max_bytes} bytes).")

    mime = sniff_magic_mime(raw_bytes)
    if mime in {"image/png", "image/jpeg"}:
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        return UnifiedIngestItem(
            asset_id=asset_id,
            detected_mime=mime,
            route="vision_llm",
            searchable_summary=f"[Image Asset {asset_id}] Ready for vision captioning & OCR.",
            data_uri=f"data:{mime};base64,{b64}",
        )

    # PDF path routes to document/table extraction
    return UnifiedIngestItem(
        asset_id=asset_id,
        detected_mime=mime,
        route="document_parser",
        searchable_summary=f"[PDF Document {asset_id}] Extracted structured text & tables ({len(raw_bytes)} bytes).",
        data_uri=None,
    )


def main() -> int:
    # Minimal valid headers for PNG and PDF
    fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    fake_pdf = b"%PDF-1.7\n%SDC sample\n"
    spoofed_exe = b"MZ\x90\x00not_a_png"

    img_item = route_multimodal_asset("IMG-01", fake_png)
    pdf_item = route_multimodal_asset("DOC-01", fake_pdf)
    print("Image routed:", img_item.route, "| MIME:", img_item.detected_mime, "| URI prefix:", str(img_item.data_uri)[:35])
    print("PDF routed  :", pdf_item.route, "| MIME:", pdf_item.detected_mime)

    assert img_item.route == "vision_llm" and str(img_item.data_uri).startswith("data:image/png;base64,")
    assert pdf_item.route == "document_parser" and pdf_item.data_uri is None

    try:
        route_multimodal_asset("BAD-01", spoofed_exe)
        raise AssertionError("Spoofed binary header must be rejected")
    except ValueError as exc:
        print("Spoofed file rejected cleanly:", exc)

    try:
        route_multimodal_asset("BIG-01", fake_png, max_bytes=16)
        raise AssertionError("Oversized payload must be rejected")
    except ValueError as exc:
        print("Oversized file rejected cleanly:", exc)

    print("All multimodal validation & routing checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
