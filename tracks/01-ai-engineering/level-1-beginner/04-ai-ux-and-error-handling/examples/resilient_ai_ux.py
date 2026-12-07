#!/usr/bin/env python3
"""Station 04 Example: Streaming TTFT measurement, fallback chain, circuit breaker, and safe UX errors."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass


class ProviderError(RuntimeError):
    def __init__(self, status_code: int, internal_detail: str) -> None:
        super().__init__(internal_detail)
        self.status_code = status_code


def map_error_to_user_message(status_code: int) -> str:
    """Translate internal HTTP/provider codes into safe, helpful Arabic user messages."""
    mapping = {
        429: "الخدمة تشهد ضغطاً حالياً؛ يرجى إعادة المحاولة بعد لحظات.",
        503: "المزوّد الأساسي غير متاح مؤقتاً؛ تم التحويل للمسار الاحتياطي.",
        504: "استغرق الطلب وقتاً أطول من المعتاد؛ حاول تقصير النص وأعد الإرسال.",
    }
    return mapping.get(status_code, "تعذّر إكمال الطلب حالياً؛ يرجى المحاولة مجدداً.")


@dataclass
class CircuitBreaker:
    failure_threshold: int = 2
    cooldown_sec: float = 0.1
    failures: int = 0
    state: str = "CLOSED"
    opened_at: float = 0.0

    def allow_request(self) -> bool:
        if self.state == "CLOSED":
            return True
        if self.state == "OPEN" and (time.monotonic() - self.opened_at) >= self.cooldown_sec:
            self.state = "HALF_OPEN"
            return True
        return self.state == "HALF_OPEN"

    def record_success(self) -> None:
        self.failures = 0
        self.state = "CLOSED"

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.state = "OPEN"
            self.opened_at = time.monotonic()


def stream_tokens(text: str, delay_per_token: float = 0.005) -> Iterator[str]:
    """Yield response chunks gradually to simulate streaming UX."""
    for word in text.split():
        time.sleep(delay_per_token)
        yield word + " "


def generate_with_resilience(prompt: str, breaker: CircuitBreaker, primary_down: bool) -> dict[str, object]:
    """Try primary provider when breaker allows; fallback cleanly on outage."""
    t0 = time.perf_counter()
    used_provider = "primary"
    notice: str | None = None

    if breaker.allow_request():
        try:
            if primary_down:
                raise ProviderError(503, "internal upstream connection refused at node-3")
            chunks = list(stream_tokens("يمكنك تفعيل البيئة عبر source .venv/bin/activate بسهولة."))
            ttft_ms = round((time.perf_counter() - t0) * 1000, 2)
            breaker.record_success()
            return {
                "provider": used_provider,
                "ttft_ms": ttft_ms,
                "text": "".join(chunks).strip(),
                "notice": notice,
            }
        except ProviderError as exc:
            breaker.record_failure()
            notice = map_error_to_user_message(exc.status_code)
    else:
        notice = "تم تفعيل المسار الاحتياطي مباشرة لحماية سرعة الاستجابة."

    used_provider = "fallback_mini"
    chunks = list(stream_tokens("رد احتياطي سريع: راجع إعداد البيئة في محطة صفر."))
    ttft_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {"provider": used_provider, "ttft_ms": ttft_ms, "text": "".join(chunks).strip(), "notice": notice}


def main() -> int:
    breaker = CircuitBreaker(failure_threshold=2, cooldown_sec=0.05)

    r1 = generate_with_resilience("كيف أفعل البيئة؟", breaker, primary_down=False)
    print("Call 1 (healthy):", r1)
    assert r1["provider"] == "primary" and breaker.state == "CLOSED"

    r2 = generate_with_resilience("طلب أثناء عطل 1", breaker, primary_down=True)
    r3 = generate_with_resilience("طلب أثناء عطل 2", breaker, primary_down=True)
    print("Call 2 (primary down -> fallback):", r2)
    print("Call 3 (opens circuit breaker):", r3, "| state=", breaker.state)
    assert r2["provider"] == "fallback_mini" and breaker.state == "OPEN"
    assert "node-3" not in str(r2["notice"])  # Never leak internal error details!

    # Wait for cooldown -> HALF_OPEN -> recovers cleanly to CLOSED
    time.sleep(0.06)
    r4 = generate_with_resilience("طلب بعد التعافي", breaker, primary_down=False)
    print("Call 4 (recovered):", r4, "| state=", breaker.state)
    assert r4["provider"] == "primary" and breaker.state == "CLOSED"
    print("\nAll AI UX, streaming TTFT, fallback & circuit breaker checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
