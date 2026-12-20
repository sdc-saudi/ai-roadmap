"""Proof-of-Build Checkpoint Tests for Track 01 / Station 11 (Multimodal Integrations)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from PIL import Image
from pydantic import ValidationError


def _assert_openai_strict_schema_tree(node: Any, path: str = "$") -> None:
    """Recursively verify every object node satisfies OpenAI `strict: true` JSON Schema rules."""
    if not isinstance(node, dict):
        return
    if node.get("type") == "object" or "properties" in node:
        assert node.get("additionalProperties") is False, f"{path}: missing additionalProperties=False"
        props = node.get("properties", {})
        assert set(node.get("required", [])) == set(props.keys()), f"{path}: required keys mismatch"
        for prop_name, prop_schema in props.items():
            assert "default" not in prop_schema, f"{path}.properties.{prop_name}: forbidden 'default' key"
            _assert_openai_strict_schema_tree(prop_schema, f"{path}.properties.{prop_name}")
    for defs_key in ("$defs", "definitions"):
        for def_name, def_schema in node.get(defs_key, {}).items():
            _assert_openai_strict_schema_tree(def_schema, f"{path}.{defs_key}.{def_name}")
    if isinstance(node.get("items"), dict):
        _assert_openai_strict_schema_tree(node["items"], f"{path}.items")
    for comb_key in ("anyOf", "oneOf", "allOf"):
        for idx, sub in enumerate(node.get(comb_key, [])):
            _assert_openai_strict_schema_tree(sub, f"{path}.{comb_key}[{idx}]")


def test_file_signature_detection_and_spoofing_guard(multimodal_mod: Any, fixtures_dir: Path) -> None:
    png_bytes = (fixtures_dir / "sample_invoice.png").read_bytes()
    pdf_bytes = (fixtures_dir / "sample_digital_policy.pdf").read_bytes()
    wav_bytes = (fixtures_dir / "sample_support_call.wav").read_bytes()

    assert multimodal_mod.sniff_file_signature(png_bytes) == "image/png"
    assert multimodal_mod.sniff_file_signature(pdf_bytes) == "application/pdf"
    assert multimodal_mod.sniff_file_signature(wav_bytes) == "audio/wav"
    assert multimodal_mod.sniff_file_signature(b"\xff\xd8\xff\xe0" + b"\x00" * 16) == "image/jpeg"
    assert multimodal_mod.sniff_file_signature(b"RIFF\x24\x00\x00\x00WEBP" + b"\x00" * 8) == "image/webp"
    assert multimodal_mod.sniff_file_signature(b"ID3\x03\x00\x00") == "audio/mpeg"

    # Reject spoofed executable & HTML disguised as PNG
    with pytest.raises(multimodal_mod.MimeSpoofingError):
        multimodal_mod.validate_binary_payload(b"MZ\x90\x00spoofed", filename="invoice.png")
    with pytest.raises(multimodal_mod.MimeSpoofingError):
        multimodal_mod.validate_binary_payload(b"<html>bad</html>", filename="scan.pdf")
    # Reject genuine PDF bytes uploaded with misleading .png extension
    with pytest.raises(multimodal_mod.MimeSpoofingError, match="MIME Type Spoofing"):
        multimodal_mod.validate_binary_payload(pdf_bytes, filename="actually_a_pdf.png")
    # Reject empty & oversized payloads
    with pytest.raises(multimodal_mod.MultimodalValidationError):
        multimodal_mod.validate_binary_payload(b"", filename="empty.png")
    with pytest.raises(multimodal_mod.PayloadTooLargeError):
        multimodal_mod.validate_binary_payload(png_bytes, filename="big.png", max_bytes=64)


def test_pillow_verify_rejects_corrupted_png_with_valid_header(multimodal_mod: Any) -> None:
    truncated_png = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0dIHDR" + b"\xff" * 8
    assert multimodal_mod.sniff_file_signature(truncated_png) == "image/png"
    with pytest.raises(multimodal_mod.MultimodalValidationError, match="Corrupted or unreadable image"):
        multimodal_mod.process_image_asset(truncated_png, source_mime="image/png")


def test_pillow_exif_transpose_and_rgba_to_rgb_normalization(multimodal_mod: Any) -> None:
    # Create an EXIF-rotated 400x200 JPEG (Orientation=6 -> 90 deg CW -> upright 200x400)
    raw_img = Image.new("RGB", (400, 200), color=(30, 64, 175))
    exif = raw_img.getexif()
    exif[274] = 6  # Rotate 90 CW
    buf = io.BytesIO()
    raw_img.save(buf, format="JPEG", exif=exif.tobytes())
    payload = multimodal_mod.process_image_asset(buf.getvalue(), source_mime="image/jpeg", detail="high")
    assert payload.exif_transposed is True
    assert payload.tiling.original_width == 200
    assert payload.tiling.original_height == 400
    assert payload.data_uri.startswith("data:image/png;base64,")

    # RGBA PNG converts cleanly to RGB without alpha crash
    rgba_img = Image.new("RGBA", (320, 240), color=(10, 20, 30, 128))
    rgba_buf = io.BytesIO()
    rgba_img.save(rgba_buf, format="PNG")
    rgba_payload = multimodal_mod.process_image_asset(rgba_buf.getvalue(), source_mime="image/png", detail="low")
    assert rgba_payload.tiling.estimated_vision_tokens == 85


def test_openai_512x512_vision_tiling_math_exactness(multimodal_mod: Any) -> None:
    low = multimodal_mod.calculate_vision_tokens(4096, 2048, detail="low")
    assert low.estimated_vision_tokens == 85
    assert low.tile_count == 0

    # 512x512 high -> 1x1 tile -> 85 + 170 = 255
    small = multimodal_mod.calculate_vision_tokens(512, 512, detail="high")
    assert (small.tiles_x, small.tiles_y, small.estimated_vision_tokens) == (1, 1, 255)

    # 1024x1024 high -> shortest side scaled to 768x768 -> 2x2 tiles -> 85 + 170*4 = 765
    sq = multimodal_mod.calculate_vision_tokens(1024, 1024, detail="high")
    assert (sq.scaled_width, sq.scaled_height, sq.tiles_x, sq.tiles_y, sq.estimated_vision_tokens) == (
        768,
        768,
        2,
        2,
        765,
    )

    # 4096x2048 high -> fit 2048x1024 -> shortest side 768 -> 1536x768 -> 3x2 tiles -> 85 + 170*6 = 1105
    wide = multimodal_mod.calculate_vision_tokens(4096, 2048, detail="high")
    assert (wide.scaled_width, wide.scaled_height, wide.tiles_x, wide.tiles_y, wide.estimated_vision_tokens) == (
        1536,
        768,
        3,
        2,
        1105,
    )


def test_pymupdf_digital_pdf_extracts_text_and_tables_with_zero_vision_tokens(
    multimodal_mod: Any,
    offline_gateway: Any,
    fixtures_dir: Path,
) -> None:
    pdf_bytes = (fixtures_dir / "sample_digital_policy.pdf").read_bytes()
    report, rasterized = multimodal_mod.inspect_pdf_document(pdf_bytes)
    assert report.page_count == 2
    assert report.classification == "digital_pdf"
    assert report.scanned_page_numbers == []
    assert rasterized == []
    assert "POL-MM-2026" in report.extracted_text
    assert len(report.extracted_tables) >= 1
    assert any("Document Parser" in row for table in report.extracted_tables for row in table)

    record = offline_gateway.ingest_asset(
        asset_id="PDF-DIG-01",
        raw_bytes=pdf_bytes,
        filename="sample_digital_policy.pdf",
    )
    assert record.route == "document_parser"
    assert record.estimated_vision_tokens == 0
    assert record.estimated_vision_cost_usd == 0.0


def test_pymupdf_scanned_pdf_auto_routes_to_vision_rasterization(
    multimodal_mod: Any,
    offline_gateway: Any,
    fixtures_dir: Path,
) -> None:
    scanned_bytes = (fixtures_dir / "sample_scanned_receipt.pdf").read_bytes()
    report, rasterized = multimodal_mod.inspect_pdf_document(scanned_bytes)
    assert report.page_count == 1
    assert report.classification == "scanned_pdf"
    assert report.scanned_page_numbers == [1]
    assert len(rasterized) == 1
    assert rasterized[0].tiling.estimated_vision_tokens > 85

    record = offline_gateway.ingest_asset(
        asset_id="PDF-SCN-01",
        raw_bytes=scanned_bytes,
        filename="sample_scanned_receipt.pdf",
    )
    assert record.route == "scanned_pdf_vision"
    assert record.estimated_vision_tokens == rasterized[0].tiling.estimated_vision_tokens
    assert record.invoice_extraction is not None
    assert record.invoice_extraction.invoice_number == "RCPT-2026-0192"


def test_recursive_openai_strict_schema_enforces_invariants_across_nested_defs(multimodal_mod: Any) -> None:
    raw_schema = multimodal_mod.InvoiceExtraction.model_json_schema()
    # Pydantic emits 'default': 'SAR' on currency before strict normalization
    assert "default" in raw_schema["properties"]["currency"]

    strict_schema = multimodal_mod.enforce_openai_strict_schema(raw_schema)
    _assert_openai_strict_schema_tree(strict_schema)
    assert "InvoiceLineItem" in strict_schema.get("$defs", {})


def test_invoice_extraction_rejects_arithmetic_hallucinations_and_extra_fields(multimodal_mod: Any) -> None:
    # Hallucinated total: 4000 + 600 != 4999
    with pytest.raises(ValidationError, match="Invoice arithmetic mismatch"):
        multimodal_mod.InvoiceExtraction(
            invoice_number="INV-BAD",
            vendor_name="Vendor",
            issue_date="2026-11-15",
            currency="SAR",
            subtotal_amount=4000.0,
            vat_amount=600.0,
            total_amount=4999.0,
            line_items=[
                multimodal_mod.InvoiceLineItem(
                    description="Cluster",
                    quantity=1,
                    unit_price_sar=4000.0,
                    line_total_sar=4000.0,
                )
            ],
        )

    # Extra undeclared key forbidden
    with pytest.raises(ValidationError):
        multimodal_mod.InvoiceLineItem(
            description="Cluster",
            quantity=1,
            unit_price_sar=100.0,
            line_total_sar=100.0,
            hallucinated_extra="nope",
        )


def test_vision_structured_outputs_wire_contract_via_respx(
    multimodal_mod: Any,
    offline_gateway: Any,
    fixtures_dir: Path,
) -> None:
    png_bytes = (fixtures_dir / "sample_invoice.png").read_bytes()
    img_payload = multimodal_mod.process_image_asset(png_bytes, source_mime="image/png", detail="high")
    req_body = offline_gateway.build_vision_request_payload(img_payload, asset_id="IMG-INV-01")

    captured: list[dict[str, Any]] = []
    orig = offline_gateway._vcr_vision_handler

    def _spy(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return orig(request)

    with respx.MockRouter(assert_all_called=True) as router:
        router.post(multimodal_mod.OPENAI_RESPONSES_URL).mock(side_effect=_spy)
        with httpx.Client() as client:
            resp = client.post(multimodal_mod.OPENAI_RESPONSES_URL, json=req_body)
            assert resp.status_code == 200

    assert len(captured) == 1
    assert captured[0]["text"]["format"]["strict"] is True
    _assert_openai_strict_schema_tree(captured[0]["text"]["format"]["schema"])

    extraction = offline_gateway.extract_invoice_from_image(img_payload, asset_id="IMG-INV-01")
    assert extraction.invoice_number == "INV-2026-0841"
    assert extraction.total_amount == pytest.approx(4600.0)


def test_audio_stt_contract_processes_real_wav_fixture(
    offline_gateway: Any,
    fixtures_dir: Path,
) -> None:
    wav_bytes = (fixtures_dir / "sample_support_call.wav").read_bytes()
    record = offline_gateway.ingest_asset(
        asset_id="AUD-STT-01",
        raw_bytes=wav_bytes,
        filename="sample_support_call.wav",
    )
    assert record.route == "audio_stt"
    assert record.detected_mime == "audio/wav"
    assert record.estimated_vision_tokens == 0
    assert record.audio_transcription is not None
    assert record.audio_transcription.language == "ar"
    assert len(record.audio_transcription.segments) == 2
    assert "INV-2026-0841" in record.searchable_text


def test_end_to_end_unified_records_across_all_four_routes(
    offline_gateway: Any,
    fixtures_dir: Path,
) -> None:
    cases = [
        ("IMG-INV-01", "sample_invoice.png", "vision_llm"),
        ("PDF-DIG-01", "sample_digital_policy.pdf", "document_parser"),
        ("PDF-SCN-01", "sample_scanned_receipt.pdf", "scanned_pdf_vision"),
        ("AUD-STT-01", "sample_support_call.wav", "audio_stt"),
    ]
    seen_hashes: set[str] = set()
    for asset_id, fname, expected_route in cases:
        rec = offline_gateway.ingest_asset(
            asset_id=asset_id,
            raw_bytes=(fixtures_dir / fname).read_bytes(),
            filename=fname,
        )
        assert rec.route == expected_route
        assert len(rec.sha256) == 64
        seen_hashes.add(rec.sha256)
    assert len(seen_hashes) == 4


def test_dual_mode_banner_switches_with_openai_key(
    multimodal_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert multimodal_mod.build_runtime_mode_banner(force_offline=False).startswith("MODE=OFFLINE_VCR_CASSETTE")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-placeholder")
    assert multimodal_mod.build_runtime_mode_banner(force_offline=False).startswith("MODE=LIVE_API")
    assert multimodal_mod.build_runtime_mode_banner(force_offline=True).startswith("MODE=OFFLINE_VCR_CASSETTE")


def test_cli_main_executes_cleanly(multimodal_mod: Any, capsys: pytest.CaptureFixture[str]) -> None:
    rc = multimodal_mod.main()
    out = capsys.readouterr().out
    assert rc == 0
    assert "MODE=OFFLINE_VCR_CASSETTE" in out
    assert "scanned_pdf_vision" in out
    assert "Security Guard OK" in out
