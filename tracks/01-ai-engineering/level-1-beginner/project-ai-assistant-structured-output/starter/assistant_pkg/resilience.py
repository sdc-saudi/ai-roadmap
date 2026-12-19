"""Tenacity exponential-backoff with full jitter, three-state Circuit Breaker, and safe Arabic notices."""

from __future__ import annotations

import time
from collections.abc import Callable
from enum import StrEnum
from typing import TypeVar

import httpx
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

T = TypeVar("T")

TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
PERMANENT_CLIENT_STATUS_CODES = frozenset({400, 401, 403, 404, 422})


class CircuitState(StrEnum):
    """Explicit three-state Circuit Breaker states."""

    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class ProviderHTTPError(RuntimeError):
    """Typed upstream provider HTTP error carrying retryability semantics."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"Provider HTTP {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail

    @property
    def is_transient(self) -> bool:
        return self.status_code in TRANSIENT_STATUS_CODES


def map_error_to_arabic_notice(code: int | str) -> str:
    """Translate HTTP and resilience error codes to safe Arabic UX messages with zero secret leaks."""
    notices: dict[int | str, str] = {
        400: "المدخلات غير صالحة لمعالجة التذكرة؛ يرجى التحقق من نص الرسالة.",
        401: "فشل التحقق من اعتماد مزوّد الذكاء الاصطناعي؛ يرجى مراجعة الفريق الهندسي.",
        403: "الصلاحيات الحالية لا تسمح بإكمال طلب التصنيف.",
        429: "تم تجاوز حد الطلبات مؤقتاً؛ جرى تفعيل إعادة المحاولة أو النموذج الاحتياطي.",
        503: "المزوّد الأساسي غير متاح مؤقتاً؛ تم التحويل إلى النموذج الاحتياطي تلقائياً.",
        "circuit_open": "قاطع الدائرة مفتوح لحماية زمن الاستجابة؛ جرى التوجيه مباشرة للنموذج الاحتياطي.",
        "budget_exceeded": "تجاوز نص التذكرة الحد الأقصى المسموح به للرموز في هذا المسار.",
    }
    return notices.get(code, "تعذّرت معالجة التذكرة عبر المسار الأساسي؛ يرجى المحاولة لاحقاً.")


class CircuitBreaker:
    """Three-state Circuit Breaker (CLOSED -> OPEN -> HALF_OPEN -> CLOSED/OPEN)."""

    def __init__(
        self,
        *,
        failure_threshold: int = 2,
        cooldown_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self.transitions: list[tuple[str, str]] = []

    @property
    def state(self) -> CircuitState:
        return self._state

    def _set_state(self, target: CircuitState) -> None:
        if self._state != target:
            self.transitions.append((self._state.value, target.value))
            self._state = target

    def allow_request(self) -> bool:
        if self._state == CircuitState.CLOSED:
            return True
        if self._state == CircuitState.OPEN:
            if (self._clock() - self._opened_at) >= self.cooldown_s:
                self._set_state(CircuitState.HALF_OPEN)
                return True
            return False
        return True

    def record_success(self) -> None:
        self._failures = 0
        self._set_state(CircuitState.CLOSED)

    def record_failure(self) -> None:
        if self._state == CircuitState.HALF_OPEN:
            self._opened_at = self._clock()
            self._set_state(CircuitState.OPEN)
            return
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._opened_at = self._clock()
            self._set_state(CircuitState.OPEN)


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, ProviderHTTPError):
        return exc.is_transient
    return isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError))


def execute_with_retry(
    operation: Callable[[], T],
    *,
    max_attempts: int = 3,
    backoff_multiplier_s: float = 0.01,
    backoff_max_s: float = 0.08,
    backoff_jitter_s: float = 0.01,
) -> tuple[T, int]:
    """Execute a synchronous provider call with tenacity exponential backoff + full jitter."""
    attempts = 0
    retrying = Retrying(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential_jitter(
            multiplier=backoff_multiplier_s,
            max=backoff_max_s,
            jitter=backoff_jitter_s,
        ),
        retry=retry_if_exception(_is_retryable),
        reraise=True,
    )
    result: T | None = None
    for attempt in retrying:
        with attempt:
            attempts = attempt.retry_state.attempt_number
            result = operation()
    assert result is not None
    return result, max(attempts, 1)
