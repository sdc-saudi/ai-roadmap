#!/usr/bin/env python3
"""Starter implementation for Level 4 Capstone: Production-ready AI Service with Monitoring."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field


def redact_pii(text: str) -> str:
    text = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[EMAIL]", text)
    return re.sub(r"\bsk_[A-Za-z0-9_-]{8,}\b", "[SECRET]", text)


@dataclass
class ProductionAIService:
    rate_limit_remaining: int = 10
    cache: dict[tuple[str, str], str] = field(default_factory=dict)
    events: list[dict[str, object]] = field(default_factory=list)

    def handle(self, query: str, role: str = "member") -> dict[str, object]:
        t0 = time.perf_counter()
        if self.rate_limit_remaining <= 0:
            self.events.append({"status": 429, "ms": 0.1, "cost": 0.0, "query": redact_pii(query)})
            return {"status": 429, "error": "Rate limit exceeded. Try again shortly."}

        self.rate_limit_remaining -= 1
        key = (role, query.strip().lower())
        if key in self.cache:
            ms = round((time.perf_counter() - t0) * 1000, 3)
            self.events.append({"status": 200, "ms": ms, "cost": 0.0, "query": redact_pii(query)})
            return {"status": 200, "tier": "cache", "answer": self.cache[key]}

        lower = query.lower()
        tier = (
            "pro"
            if len(query.split()) >= 10 or any(cue in lower for cue in ("compare", "architecture", "trade-offs"))
            else "mini"
        )
        cost = 0.012 if tier == "pro" else 0.0012
        answer = f"[{tier.upper()}] Safe grounded reply for: {redact_pii(query)}"
        self.cache[key] = answer
        ms = round((time.perf_counter() - t0) * 1000, 3)
        self.events.append({"status": 200, "ms": ms, "cost": cost, "query": redact_pii(query)})
        return {"status": 200, "tier": tier, "answer": answer}

    def health(self) -> dict[str, object]:
        total = len(self.events)
        errors = sum(1 for e in self.events if int(e["status"]) >= 500)
        return {"status": "healthy" if errors == 0 else "degraded", "requests": total, "errors": errors}


def main() -> int:
    svc = ProductionAIService(rate_limit_remaining=3)

    r1 = svc.handle("How to enable Colab Secrets? contact me@sdc.sa", role="member")
    r2 = svc.handle("How to enable Colab Secrets? contact me@sdc.sa", role="member")
    r3 = svc.handle("Compare full architecture trade-offs for scalable multi-tenant AI deployments", role="admin")
    r4 = svc.handle("Fourth request hits rate limit", role="member")

    print("R1 (mini) :", r1)
    print("R2 (cache):", r2)
    print("R3 (pro)  :", r3)
    print("R4 (429)  :", r4)
    print("Health    :", svc.health())

    assert r1["tier"] == "mini" and "me@sdc.sa" not in str(r1["answer"])
    assert r2["tier"] == "cache"
    assert r3["tier"] == "pro"
    assert r4["status"] == 429
    assert svc.health()["status"] == "healthy"
    print("Starter Production AI service checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
