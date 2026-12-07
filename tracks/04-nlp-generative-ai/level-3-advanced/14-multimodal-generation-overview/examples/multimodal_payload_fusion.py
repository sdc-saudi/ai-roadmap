#!/usr/bin/env python3
"""Station 14 Example: Multimodal Generation Payload Builder (Text + Image + Audio Fusion)."""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"


@dataclass(frozen=True)
class ImageAttachment:
    filename: str
    raw_bytes: bytes
    width: int
    height: int
    caption_hint: str
    detail: str = "high"  # "low" (fixed 85 tokens) or "high" (tiled)

    def detect_mime(self) -> str:
        if self.raw_bytes.startswith(PNG_MAGIC):
            return "image/png"
        if self.raw_bytes.startswith(JPEG_MAGIC):
            return "image/jpeg"
        raise ValueError(f"Unsupported or spoofed image binary signature for {self.filename}")

    def estimate_vision_tokens(self) -> int:
        if self.detail == "low":
            return 85
        tiles_w = math.ceil(self.width / 512)
        tiles_h = math.ceil(self.height / 512)
        return 85 + 170 * (tiles_w * tiles_h)


@dataclass(frozen=True)
class AudioSegment:
    clip_id: str
    duration_sec: float
    transcript: str
    language: str = "ar"

    def estimate_tokens(self) -> int:
        # Approximate ~2.5 tokens per Arabic/English word + metadata overhead
        return max(10, int(len(self.transcript.split()) * 2.5) + 8)


def build_multimodal_payload(
    *,
    instruction: str,
    image: ImageAttachment | None = None,
    audio: AudioSegment | None = None,
    max_context_tokens: int = 2048,
) -> dict[str, object]:
    """Fuse text, validated image metadata/base64, and audio transcript into a unified LLM payload."""
    parts: list[dict[str, object]] = [{"type": "text", "text": instruction.strip()}]
    token_breakdown = {"text": max(1, int(len(instruction.split()) * 1.8)), "image": 0, "audio": 0}
    modalities = ["text"]

    if image is not None:
        mime = image.detect_mime()
        img_tokens = image.estimate_vision_tokens()
        token_breakdown["image"] = img_tokens
        modalities.append("image")
        parts.append(
            {
                "type": "image_url",
                "mime": mime,
                "detail": image.detail,
                "caption_hint": image.caption_hint,
                "data_uri_prefix": f"data:{mime};base64,{base64.b64encode(image.raw_bytes[:12]).decode('ascii')}...",
            }
        )

    if audio is not None:
        aud_tokens = audio.estimate_tokens()
        token_breakdown["audio"] = aud_tokens
        modalities.append("audio")
        parts.append(
            {
                "type": "audio_transcript",
                "clip_id": audio.clip_id,
                "duration_sec": audio.duration_sec,
                "language": audio.language,
                "text": audio.transcript,
            }
        )

    total_tokens = sum(token_breakdown.values())
    if total_tokens > max_context_tokens:
        raise ValueError(f"Multimodal payload ({total_tokens} tokens) exceeds limit {max_context_tokens}")

    # Cross-modal fusion summary check
    fusion_summary = (
        f"Modalities={'+'.join(modalities)} | TotalTokens={total_tokens} | "
        f"ContextFocus={instruction[:40]}"
    )
    return {
        "modalities": modalities,
        "parts": parts,
        "token_breakdown": token_breakdown,
        "total_tokens": total_tokens,
        "fusion_summary": fusion_summary,
    }


def main() -> int:
    img = ImageAttachment(
        filename="invoice_scan.png",
        raw_bytes=PNG_MAGIC + b"FAKE_IMAGE_STREAM_DATA",
        width=1024,
        height=768,
        caption_hint="فاتورة خدمة سحابية بقيمة 1250 ريال مع رمز ضريبي",
        detail="high",
    )

    aud = AudioSegment(
        clip_id="CALL-09",
        duration_sec=18.5,
        transcript="العميل يطلب مطابقة مبلغ الفاتورة المصورة مع خصم الشهر الماضي في الحساب.",
        language="ar",
    )

    payload_high = build_multimodal_payload(
        instruction="طابق الفاتورة المصورة مع تفريغ المكالمة الصوتية وأصدر ملخصاً بالعربية.",
        image=img,
        audio=aud,
        max_context_tokens=2048,
    )

    img_low = ImageAttachment("invoice_scan.png", img.raw_bytes, 1024, 768, img.caption_hint, detail="low")
    payload_low = build_multimodal_payload(instruction="طابق الفاتورة باختصار.", image=img_low, audio=aud)

    print("High-detail tokens:", payload_high["token_breakdown"], "-> Total:", payload_high["total_tokens"])
    print("Low-detail tokens :", payload_low["token_breakdown"], "-> Total:", payload_low["total_tokens"])
    print("Fusion summary    :", payload_high["fusion_summary"])
    # Self-Check Assertions
    assert payload_high["modalities"] == ["text", "image", "audio"]
    assert payload_high["token_breakdown"]["image"] == 85 + 170 * (2 * 2)  # 1024x768 -> 2x2 tiles = 765
    assert payload_low["token_breakdown"]["image"] == 85
    assert payload_low["total_tokens"] < payload_high["total_tokens"]

    # Spoofed extension test (exe bytes disguised as .png)
    bad_img = ImageAttachment("fake.png", b"MZ\x90\x00EXE_HEADER", 512, 512, "malicious")
    try:
        bad_img.detect_mime()
        raise AssertionError("Should reject invalid image magic bytes")
    except ValueError:
        pass
    print("Station 14 checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
