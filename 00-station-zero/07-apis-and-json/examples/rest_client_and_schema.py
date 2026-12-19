#!/usr/bin/env python3
"""Module 07 Example: Resilient REST API client with local HTTPServer, httpx, and Pydantic v2.

Demonstrates:
1. Self-contained local HTTPServer on an ephemeral port (127.0.0.1:0) simulating:
   - 200 GET /health
   - 401 Unauthorized (fail-fast: never retry)
   - 422 Unprocessable Entity (fail-fast: never retry)
   - 429 Too Many Requests with Retry-After HTTP header (bounded retry)
   - 500 Internal Server Error transient failure (bounded exponential backoff retry)
   - 200 UTF-8 Arabic + English structured JSON response (modern schema, no legacy choices[0])
2. Explicit fix for Python's bool-as-int trap (isinstance(True, int) is True) alongside
   Pydantic v2 ConfigDict(strict=True, extra="forbid") validation.
3. Production-grade httpx.Client usage with explicit timeouts, Bearer auth, and Retry-After handling.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr

VALID_TOKEN = "sdc-demo-token-2026"
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
FAIL_FAST_STATUS_CODES: frozenset[int] = frozenset({400, 401, 403, 404, 422})


class APIRequestError(RuntimeError):
    """Raised when an HTTP API request fails permanently or exhausts bounded retries."""

    def __init__(self, status_code: int, detail: str, attempts: int) -> None:
        super().__init__(f"HTTP {status_code} after {attempts} attempt(s): {detail}")
        self.status_code = status_code
        self.detail = detail
        self.attempts = attempts


class TokenUsage(BaseModel):
    """Strict token accounting contract rejecting booleans and unknown fields."""

    model_config = ConfigDict(strict=True, extra="forbid")

    input_tokens: StrictInt = Field(ge=0)
    output_tokens: StrictInt = Field(ge=0)
    cached_tokens: StrictInt = Field(default=0, ge=0)


class TriageRequest(BaseModel):
    """Strict request contract for POST /v1/triage."""

    model_config = ConfigDict(strict=True, extra="forbid")

    text: StrictStr = Field(min_length=1, max_length=2000)
    channel: Literal["web", "mobile", "api"] = "api"


class TriageResponse(BaseModel):
    """Modern structured AI triage response validated under Pydantic v2 strict mode."""

    model_config = ConfigDict(strict=True, extra="forbid")

    request_id: StrictStr = Field(min_length=1)
    language: Literal["ar", "en", "mixed"]
    category: Literal["billing", "environment", "git_ops", "security", "general"]
    priority: StrictInt = Field(ge=1, le=5)
    confidence: float = Field(ge=0.0, le=1.0)
    char_count: StrictInt = Field(ge=1)
    summary: StrictStr = Field(min_length=1)
    usage: TokenUsage


@dataclass(frozen=True, slots=True)
class APICallResult:
    response: TriageResponse
    status_code: int
    attempts: int
    retry_delays: tuple[float, ...]
    raw_json: str


def validate_strict_int(value: Any, field_name: str, *, min_value: int = 0) -> int:
    """Manual validator explicitly guarding against Python's isinstance(True, int) == True trap."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Field '{field_name}' must be a strict int, not {type(value).__name__}")
    if value < min_value:
        raise ValueError(f"Field '{field_name}' must be >= {min_value} (got {value})")
    return value


def validate_triage_payload(payload: dict[str, Any]) -> TriageResponse:
    """Validate an untrusted JSON dict into a strict TriageResponse model."""
    return TriageResponse.model_validate(payload)


def parse_retry_after(header_value: str | None, default_delay: float, max_delay: float = 2.0) -> float:
    """Parse numeric Retry-After header safely, falling back to exponential backoff when missing/invalid."""
    if header_value is None:
        return min(default_delay, max_delay)
    try:
        parsed = float(header_value.strip())
    except ValueError:
        return min(default_delay, max_delay)
    if parsed < 0:
        return min(default_delay, max_delay)
    return min(parsed, max_delay)


class ResilientMockServer(HTTPServer):
    """HTTPServer subclass holding isolated per-instance fault-injection counters."""

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        valid_token: str = VALID_TOKEN,
        rate_limit_failures: int = 1,
        server_error_failures: int = 1,
        retry_after_seconds: float = 0.03,
    ) -> None:
        super().__init__(server_address, MockStructuredAIHandler)
        self.valid_token = valid_token
        self.rate_limit_failures_remaining = rate_limit_failures
        self.server_error_failures_remaining = server_error_failures
        self.retry_after_seconds = retry_after_seconds
        self.request_seq = 0
        self.received_attempts = 0


class MockStructuredAIHandler(BaseHTTPRequestHandler):
    """Minimal deterministic REST API simulating auth, 429 Retry-After, 500, 422, and UTF-8 JSON."""

    server: ResilientMockServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "service": "sdc-structured-ai", "schema": "v2"})
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        if self.path != "/v1/triage":
            self._send_json(404, {"error": "not_found"})
            return

        self.server.received_attempts += 1
        auth = self.headers.get("Authorization", "")
        if auth != f"Bearer {self.server.valid_token}":
            self._send_json(401, {"error": "unauthorized", "detail": "Invalid or missing Bearer token"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length).decode("utf-8")
        try:
            data = json.loads(raw_body)
        except json.JSONDecodeError:
            self._send_json(422, {"error": "invalid_json", "detail": "Request body must be valid JSON"})
            return

        text = data.get("text")
        if not isinstance(text, str) or not text.strip():
            self._send_json(422, {"error": "validation_error", "detail": "Field 'text' must be a non-empty string"})
            return

        if self.server.rate_limit_failures_remaining > 0:
            self.server.rate_limit_failures_remaining -= 1
            self._send_json(
                429,
                {"error": "rate_limited", "detail": "Too many requests; honor Retry-After"},
                extra_headers={"Retry-After": f"{self.server.retry_after_seconds:.2f}"},
            )
            return

        if self.server.server_error_failures_remaining > 0:
            self.server.server_error_failures_remaining -= 1
            self._send_json(500, {"error": "upstream_error", "detail": "Transient inference backend error"})
            return

        self.server.request_seq += 1
        clean_text = text.strip()
        has_ar = any("\u0600" <= ch <= "\u06FF" for ch in clean_text)
        has_en = any("a" <= ch.lower() <= "z" for ch in clean_text)
        language: Literal["ar", "en", "mixed"] = "mixed" if (has_ar and has_en) else ("ar" if has_ar else "en")

        low = clean_text.lower()
        if any(k in low for k in ("فاتورة", "invoice", "ضريبة", "vat")):
            category: Literal["billing", "environment", "git_ops", "security", "general"] = "billing"
            priority = 2
        elif any(k in low for k in ("sk-", "تسريب", "token", "security", "أمن")):
            category = "security"
            priority = 1
        elif any(k in low for k in ("venv", "uv", "pip", "بايثون")):
            category = "environment"
            priority = 3
        else:
            category = "general"
            priority = 3

        summary = (
            f"تصنيف التذكرة ({category}): {clean_text[:60]}"
            if has_ar
            else f"Triage ({category}): {clean_text[:60]}"
        )
        word_count = max(1, len(clean_text.split()))
        self._send_json(
            200,
            {
                "request_id": f"req-{self.server.request_seq:04d}",
                "language": language,
                "category": category,
                "priority": priority,
                "confidence": 0.94,
                "char_count": len(clean_text),
                "summary": summary,
                "usage": {
                    "input_tokens": word_count * 2,
                    "output_tokens": 18,
                    "cached_tokens": 4,
                },
            },
        )


@contextmanager
def running_mock_server(
    *,
    valid_token: str = VALID_TOKEN,
    rate_limit_failures: int = 1,
    server_error_failures: int = 1,
    retry_after_seconds: float = 0.03,
) -> Iterator[tuple[str, ResilientMockServer]]:
    """Start an isolated local HTTPServer on port 0 and guarantee clean shutdown."""
    server = ResilientMockServer(
        ("127.0.0.1", 0),
        valid_token=valid_token,
        rate_limit_failures=rate_limit_failures,
        server_error_failures=server_error_failures,
        retry_after_seconds=retry_after_seconds,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def post_triage_with_retries(
    base_url: str,
    payload: dict[str, Any],
    *,
    token: str,
    max_retries: int = 4,
    base_backoff: float = 0.02,
    timeout_seconds: float = 5.0,
) -> APICallResult:
    """Send POST /v1/triage via httpx with explicit timeout, Retry-After backoff, and Pydantic v2 validation."""
    if max_retries < 1:
        raise ValueError("max_retries must be >= 1")

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json; charset=utf-8",
        "Accept": "application/json",
    }
    timeout = httpx.Timeout(timeout_seconds, connect=min(2.0, timeout_seconds))
    retry_delays: list[float] = []

    with httpx.Client(base_url=base_url, headers=headers, timeout=timeout) as client:
        for attempt in range(1, max_retries + 1):
            try:
                body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                resp = client.post("/v1/triage", content=body_bytes)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt < max_retries:
                    delay = min(base_backoff * (2 ** (attempt - 1)), 2.0)
                    retry_delays.append(round(delay, 4))
                    time.sleep(delay)
                    continue
                raise APIRequestError(503, f"Transport failure: {exc}", attempt) from exc

            if resp.status_code == 200:
                parsed_json = resp.json()
                validated = validate_triage_payload(parsed_json)
                pretty_utf8 = json.dumps(validated.model_dump(), ensure_ascii=False)
                return APICallResult(
                    response=validated,
                    status_code=200,
                    attempts=attempt,
                    retry_delays=tuple(retry_delays),
                    raw_json=pretty_utf8,
                )

            try:
                detail = str(resp.json().get("detail") or resp.json().get("error") or resp.text)
            except ValueError:
                detail = resp.text

            if resp.status_code in FAIL_FAST_STATUS_CODES:
                raise APIRequestError(resp.status_code, detail, attempt)

            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                exp_delay = base_backoff * (2 ** (attempt - 1))
                delay = parse_retry_after(resp.headers.get("Retry-After"), default_delay=exp_delay)
                retry_delays.append(round(delay, 4))
                time.sleep(delay)
                continue

            raise APIRequestError(resp.status_code, detail, attempt)

    raise RuntimeError("Unreachable retry loop exit")


def main() -> int:
    with running_mock_server(rate_limit_failures=1, server_error_failures=1, retry_after_seconds=0.03) as (
        base_url,
        _server,
    ):
        # 1. Health endpoint via httpx
        with httpx.Client(base_url=base_url, timeout=3.0) as client:
            health = client.get("/health")
            health.raise_for_status()
            print("Health check:", health.json())

        # 2. 401 Unauthorized must fail fast in 1 attempt (zero retries!)
        try:
            post_triage_with_retries(base_url, {"text": "test"}, token="wrong-token")
            raise AssertionError("Expected 401 APIRequestError")
        except APIRequestError as exc:
            print(f"401 handled cleanly (fail-fast) -> status={exc.status_code}, attempts={exc.attempts}")
            assert exc.status_code == 401 and exc.attempts == 1

        # 3. 422 empty text must fail fast in 1 attempt (zero retries!)
        try:
            post_triage_with_retries(base_url, {"text": "   "}, token=VALID_TOKEN)
            raise AssertionError("Expected 422 APIRequestError")
        except APIRequestError as exc:
            print(f"422 handled cleanly (fail-fast) -> status={exc.status_code}, attempts={exc.attempts}")
            assert exc.status_code == 422 and exc.attempts == 1

        # 4. Arabic UTF-8 payload recovers across 429 (Retry-After) + 500 (exponential backoff) -> 200
        arabic_text = "طلب مراجعة فاتورة الاشتراك السنوي بترميز عربي سليم"
        res = post_triage_with_retries(base_url, {"text": arabic_text, "channel": "web"}, token=VALID_TOKEN)
        print(f"Recovered in {res.attempts} attempts (retry_delays={res.retry_delays}):")
        print("Validated UTF-8 JSON:", res.raw_json)
        assert res.attempts == 3
        assert res.response.language == "ar"
        assert res.response.category == "billing"
        assert res.response.char_count == len(arabic_text)
        assert "فاتورة" in res.raw_json

        # 5. Demonstrate strict bool-as-int rejection in both manual check and Pydantic v2
        try:
            validate_strict_int(True, "priority")
            raise AssertionError("Expected TypeError for bool")
        except TypeError as exc:
            print("Manual strict int rejected bool:", exc)

        print("\nAll httpx, Retry-After backoff, UTF-8 Arabic JSON, and Pydantic v2 strict checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
