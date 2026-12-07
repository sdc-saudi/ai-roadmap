#!/usr/bin/env python3
"""Module 07 Example: Self-contained local REST API mock server, JSON schema check, and retries."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

VALID_TOKEN = "sdc-demo-token"


class MockAIHandler(BaseHTTPRequestHandler):
    """Minimal REST API handler simulating auth, transient 429 rate limits, and JSON output."""

    attempt_counter = 0

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress default stderr HTTP request logs to keep example output clean
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "service": "sdc-mock-ai"})
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        if self.path != "/v1/classify":
            self._send_json(404, {"error": "not_found"})
            return

        auth = self.headers.get("Authorization", "")
        if auth != f"Bearer {VALID_TOKEN}":
            self._send_json(401, {"error": "unauthorized"})
            return

        MockAIHandler.attempt_counter += 1
        # Simulate a transient 429 rate limit on the very first authorized request
        if MockAIHandler.attempt_counter == 1:
            self._send_json(429, {"error": "rate_limited", "retry_after_ms": 50})
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        data = json.loads(raw)
        text = str(data.get("text", "")).strip()
        if not text:
            self._send_json(422, {"error": "text_must_not_be_empty"})
            return

        label = "arabic_query" if any("\u0600" <= ch <= "\u06FF" for ch in text) else "english_query"
        self._send_json(200, {"label": label, "confidence": 0.96, "chars": len(text)})


def validate_classify_response(payload: dict[str, Any]) -> None:
    """Validate expected keys, types, and bounds of the JSON API response."""
    required = {"label": str, "confidence": (int, float), "chars": int}
    for key, expected_type in required.items():
        if key not in payload:
            raise ValueError(f"Missing required field: {key}")
        if not isinstance(payload[key], expected_type):
            raise TypeError(f"Invalid type for {key}: expected {expected_type}")
    if not (0.0 <= float(payload["confidence"]) <= 1.0):
        raise ValueError("Confidence must be between 0.0 and 1.0")


def post_with_retries(url: str, payload: dict[str, Any], token: str, max_retries: int = 3) -> dict[str, Any]:
    """Send JSON POST request with timeout and bounded backoff retries on 429/5xx."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Authorization": f"Bearer {token}",
    }

    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                validate_classify_response(data)
                return data
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503) and attempt < max_retries:
                backoff = 0.05 * (2 ** (attempt - 1))
                print(f"  Attempt {attempt} received HTTP {exc.code}; retrying in {backoff:.2f}s...")
                time.sleep(backoff)
                continue
            raise

    raise RuntimeError("Exhausted retries")


def main() -> int:
    # Bind to port 0 so the OS assigns an available ephemeral port safely
    server = HTTPServer(("127.0.0.1", 0), MockAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=3.0) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        print("Health check:", health)

        # 1. Verify 401 behavior with wrong token
        try:
            post_with_retries(f"{base_url}/v1/classify", {"text": "test"}, token="wrong-token")
            raise AssertionError("Expected 401 HTTPError")
        except urllib.error.HTTPError as exc:
            print("Bad token handled cleanly -> HTTP", exc.code)
            assert exc.code == 401

        # 2. Verify transient 429 retry recovers automatically on Arabic UTF-8 payload
        result = post_with_retries(
            f"{base_url}/v1/classify",
            {"text": "مرحباً بكم في خريطة الذكاء الاصطناعي"},
            token=VALID_TOKEN,
        )
        print("Validated API response:", json.dumps(result, ensure_ascii=False))
        assert result["label"] == "arabic_query"
        assert result["confidence"] == 0.96
        print("All REST API, UTF-8 JSON, schema, and retry checks passed!")
    finally:
        server.shutdown()
        server.server_close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
