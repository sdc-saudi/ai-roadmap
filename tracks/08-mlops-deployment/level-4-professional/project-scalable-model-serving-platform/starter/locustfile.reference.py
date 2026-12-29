"""Reference Locust load-testing blueprint targeting /v1/predict and /v1/chat/completions.

Run manually against a live staging stack (not executed in offline CPU CI):
    locust -f starter/locustfile.reference.py --host http://localhost:8000
"""

from __future__ import annotations

from locust import HttpUser, LoadTestShape, between, task


class ServingPlatformUser(HttpUser):
    """Mixed tabular ONNX prediction and streaming SSE LLM gateway load profile."""

    wait_time = between(0.2, 0.8)

    @task(5)
    def predict_credit_risk(self) -> None:
        payload = {
            "request_id": "locust-req-01",
            "user_id": "locust-user-42",
            "features": [75.0, 0.31, 10.0, 1.0],
            "note": "staging load test",
        }
        with self.client.post("/v1/predict", json=payload, name="/v1/predict", catch_response=True) as resp:
            if resp.status_code == 200:
                resp.success()
            else:
                resp.failure(f"predict_failed_{resp.status_code}")

    @task(2)
    def stream_chat_completion(self) -> None:
        payload = {
            "model": "qwen3-8b-instruct-fp8",
            "messages": [{"role": "user", "content": "Provide platform SLO summary."}],
            "max_tokens": 12,
            "stream": True,
        }
        with self.client.post(
            "/v1/chat/completions",
            json=payload,
            name="/v1/chat/completions [SSE]",
            catch_response=True,
        ) as resp:
            if resp.status_code == 200 and "[DONE]" in resp.text:
                resp.success()
            else:
                resp.failure(f"sse_failed_{resp.status_code}")

    @task(1)
    def probe_readyz(self) -> None:
        self.client.get("/readyz", name="/readyz")


class StagedTrafficShape(LoadTestShape):
    """Warmup -> Peak -> Cooldown load shape for Canary & SLO burn-rate validation."""

    stages = (
        {"duration": 60, "users": 25, "spawn_rate": 5},
        {"duration": 180, "users": 100, "spawn_rate": 15},
        {"duration": 240, "users": 25, "spawn_rate": 5},
    )

    def tick(self) -> tuple[int, float] | None:
        t = self.get_run_time()
        for stage in self.stages:
            if t < stage["duration"]:
                return int(stage["users"]), float(stage["spawn_rate"])
        return None
