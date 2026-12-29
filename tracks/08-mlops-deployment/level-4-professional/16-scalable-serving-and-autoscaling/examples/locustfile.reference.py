"""Reference Locust load-test blueprint for GPU inference autoscaling & load-shedding drills.

Run manually against a live staging endpoint (not executed in CPU CI):
    locust -f examples/locustfile.reference.py --host http://localhost:8000
"""

from __future__ import annotations

from locust import HttpUser, LoadTestShape, between, task


class GPUInferenceUser(HttpUser):
    """Simulates interactive LLM traffic and records bounded-queue HTTP 503 load shedding."""

    wait_time = between(0.2, 0.8)

    @task(4)
    def generate_short_prompt(self) -> None:
        payload = {
            "prompt": "Summarize Kubernetes KEDA Prometheus scaling for GPU inference.",
            "max_tokens": 32,
        }
        with self.client.post(
            "/v1/generate",
            json=payload,
            name="/v1/generate [short]",
            catch_response=True,
        ) as resp:
            if resp.status_code == 200:
                resp.success()
            elif resp.status_code == 503 and "Retry-After" in resp.headers:
                resp.failure("load_shed_503_with_retry_after")
            else:
                resp.failure(f"unexpected_status_{resp.status_code}")

    @task(1)
    def check_health(self) -> None:
        self.client.get("/healthz", name="/healthz")


class BurstWaveShape(LoadTestShape):
    """Three-stage burst wave: warmup -> peak surge -> cooldown verification."""

    stages = (
        {"duration": 60, "users": 20, "spawn_rate": 4},
        {"duration": 180, "users": 120, "spawn_rate": 15},
        {"duration": 300, "users": 20, "spawn_rate": 5},
    )

    def tick(self) -> tuple[int, float] | None:
        run_time = self.get_run_time()
        for stage in self.stages:
            if run_time < stage["duration"]:
                return int(stage["users"]), float(stage["spawn_rate"])
        return None
