#!/usr/bin/env python3
"""Station 17 Distributed Load Testing Reference: Locust HttpUser for SSE AI Services.

Run locally against a live FastAPI SSE service (`uvicorn ... --port 8000`):
    locust -f examples/locustfile.reference.py --host http://127.0.0.1:8000 --users 40 --spawn-rate 8

Includes clean fallback stubs when `locust` is not installed so offline CI AST and contract
tests validate the class structure without requiring optional distributed runner packages.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from typing import Any

try:
    from locust import HttpUser, between, task  # type: ignore[import-not-found]

    LOCUST_INSTALLED = True
except ImportError:  # pragma: no cover - clean offline fallback when locust is not installed
    LOCUST_INSTALLED = False

    def between(min_wait: float, max_wait: float) -> Callable[[Any], float]:
        return lambda _self: (min_wait + max_wait) / 2.0

    def task(weight: int = 1) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            fn.locust_task_weight = weight  # type: ignore[attr-defined]
            return fn

        return decorator

    class HttpUser:  # type: ignore[no-redef]
        """Minimal offline stub preserving Locust HttpUser contract for CI verification."""

        wait_time: Any = None
        client: Any = None


class AISSEServiceUser(HttpUser):
    """Weighted distributed load user mixing cache-busting SSE streams, cached prompts, and health probes."""

    wait_time = between(0.2, 0.8)

    @task(4)
    def stream_cache_busting_prompt(self) -> None:
        """Realistic unique user query that bypasses response cache and exercises full prefill + decode."""
        unique_id = uuid.uuid4().hex[:8]
        payload = {
            "prompt": f"Analyze SLO error-budget burn rate scenario {unique_id}",
            "max_tokens": 16,
            "cache_bust": True,
            "fault_mode": "none",
        }
        with self.client.post(
            "/v1/stream",
            json=payload,
            stream=True,
            name="POST /v1/stream [cache_bust]",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"Unexpected HTTP {response.status_code}")
                return
            token_count = 0
            for raw_line in response.iter_lines(decode_unicode=True):
                if not raw_line or not raw_line.startswith("data:"):
                    continue
                event = json.loads(raw_line.removeprefix("data:").strip())
                if event.get("event") == "token":
                    token_count += 1
                elif event.get("event") == "error":
                    response.failure(f"Mid-stream SSE error: {event.get('detail')}")
                    return
            if token_count == 0:
                response.failure("SSE stream completed with 0 tokens")
            else:
                response.success()

    @task(1)
    def stream_cached_faq_prompt(self) -> None:
        """Repeated FAQ prompt exercising the hot response cache path."""
        payload = {
            "prompt": "Explain Google SRE error budgets concisely.",
            "max_tokens": 16,
            "cache_bust": False,
            "fault_mode": "none",
        }
        with self.client.post(
            "/v1/stream",
            json=payload,
            stream=True,
            name="POST /v1/stream [cached]",
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Cached stream failed with HTTP {response.status_code}")

    @task(1)
    def probe_health(self) -> None:
        """Lightweight liveness probe confirming service responsiveness under concurrent SSE load."""
        self.client.get("/health", name="GET /health")
