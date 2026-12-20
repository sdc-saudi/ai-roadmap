"""Dual RPM + TPM tiktoken rate limiter (HTTP 429) and bounded concurrency load shedder (HTTP 503)."""

from __future__ import annotations

import asyncio
import math
import re
import time
from dataclasses import dataclass

import tiktoken

_FALLBACK_TOK_RE = re.compile(r"[\u0600-\u06FF]+|[A-Za-z0-9_]+|[^\s\w]", re.UNICODE)


def estimate_tokens(text: str, encoding_name: str = "o200k_base") -> int:
    """Count exact tokens via `tiktoken` (`o200k_base`) with deterministic air-gapped fallback."""
    if not text:
        return 0
    try:
        enc = tiktoken.get_encoding(encoding_name)
        return len(enc.encode(text))
    except Exception:
        total = 0
        for part in _FALLBACK_TOK_RE.findall(text):
            if any("\u0600" <= ch <= "\u06ff" for ch in part):
                total += max(1, math.ceil(len(part) / 2.2))
            else:
                total += max(1, math.ceil(len(part) / 3.8))
        return total


@dataclass
class _TokenBucket:
    capacity: float
    refill_per_sec: float
    tokens: float
    last_refill: float

    def try_consume(self, amount: float, now: float) -> tuple[bool, float]:
        elapsed = max(0.0, now - self.last_refill)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_sec)
        self.last_refill = now
        if self.tokens >= amount:
            self.tokens -= amount
            return True, 0.0
        deficit = amount - self.tokens
        retry_after = max(0.1, deficit / max(self.refill_per_sec, 1e-6))
        return False, round(retry_after, 2)


class DualRPMTPMRateLimiter:
    """Per-tenant dual Requests-Per-Minute (RPM) and Tokens-Per-Minute (TPM) limiter."""

    def __init__(self, *, rpm_limit: int = 60, tpm_limit: int = 40_000) -> None:
        self.rpm_limit = rpm_limit
        self.tpm_limit = tpm_limit
        self._rpm_buckets: dict[str, _TokenBucket] = {}
        self._tpm_buckets: dict[str, _TokenBucket] = {}

    def _get_buckets(self, tenant_id: str, now: float) -> tuple[_TokenBucket, _TokenBucket]:
        if tenant_id not in self._rpm_buckets:
            self._rpm_buckets[tenant_id] = _TokenBucket(
                capacity=float(self.rpm_limit),
                refill_per_sec=self.rpm_limit / 60.0,
                tokens=float(self.rpm_limit),
                last_refill=now,
            )
            self._tpm_buckets[tenant_id] = _TokenBucket(
                capacity=float(self.tpm_limit),
                refill_per_sec=self.tpm_limit / 60.0,
                tokens=float(self.tpm_limit),
                last_refill=now,
            )
        return self._rpm_buckets[tenant_id], self._tpm_buckets[tenant_id]

    def check_and_consume(self, tenant_id: str, token_count: int) -> tuple[bool, str | None, float]:
        """Return (allowed, rejection_reason, retry_after_seconds)."""
        now = time.monotonic()
        rpm_b, tpm_b = self._get_buckets(tenant_id, now)

        # Peek both before mutating so a TPM rejection does not burn RPM unnecessarily
        elapsed_r = max(0.0, now - rpm_b.last_refill)
        avail_r = min(rpm_b.capacity, rpm_b.tokens + elapsed_r * rpm_b.refill_per_sec)
        elapsed_t = max(0.0, now - tpm_b.last_refill)
        avail_t = min(tpm_b.capacity, tpm_b.tokens + elapsed_t * tpm_b.refill_per_sec)

        if avail_r < 1.0:
            retry = round(max(0.1, (1.0 - avail_r) / max(rpm_b.refill_per_sec, 1e-6)), 2)
            return False, "rpm_limit_exceeded", retry
        if avail_t < float(token_count):
            retry = round(
                max(0.1, (float(token_count) - avail_t) / max(tpm_b.refill_per_sec, 1e-6)),
                2,
            )
            return False, "tpm_limit_exceeded", retry

        rpm_b.try_consume(1.0, now)
        tpm_b.try_consume(float(token_count), now)
        return True, None, 0.0


class ConcurrencyLoadShedder:
    """Non-blocking asyncio.Semaphore load shedder returning immediate 503 when saturated."""

    def __init__(self, max_in_flight: int = 8) -> None:
        self.max_in_flight = max_in_flight
        self._semaphore = asyncio.Semaphore(max_in_flight)

    def try_acquire(self) -> bool:
        """Attempt immediate non-blocking slot acquisition without queueing."""
        if self._semaphore.locked():
            return False
        # Safe non-blocking decrement on single-threaded asyncio event loop
        self._semaphore._value -= 1  # noqa: SLF001
        return True

    def release(self) -> None:
        self._semaphore.release()

    @property
    def available_slots(self) -> int:
        return int(self._semaphore._value)  # noqa: SLF001
