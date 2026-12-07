#!/usr/bin/env python3
"""Station 12 Example: Complexity-based model router and role-scoped TTL semantic cache."""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass

PRO_COST_PER_REQ = 0.012
MINI_COST_PER_REQ = 0.0012


def _vec(text: str) -> dict[str, float]:
    toks = re.findall(r"[a-z0-9]+|[\u0600-\u06FF]+", text.lower())
    grams = [f"#{w[i:i+3]}" for w in toks if len(w) >= 3 for i in range(len(w) - 2)]
    cnt = Counter(toks + grams)
    norm = math.sqrt(sum(v * v for v in cnt.values())) or 1.0
    return {k: v / norm for k, v in cnt.items()}


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    return sum(a[k] * b[k] for k in set(a) & set(b))


@dataclass
class CacheEntry:
    scope: str
    query: str
    vec: dict[str, float]
    response: str
    expires_at: float


def choose_model_tier(query: str) -> str:
    """Route complex multi-step/comparison/code prompts to 'pro'; short FAQs to 'mini'."""
    lower = query.lower()
    complex_cues = ("compare", "architecture", "debug", "refactor", "مقارنة", "معمارية", "تحليل")
    if len(query.split()) >= 14 or any(cue in lower for cue in complex_cues):
        return "pro"
    return "mini"


class RoutedCachedGateway:
    def __init__(self, sim_threshold: float = 0.88, ttl_sec: float = 60.0) -> None:
        self.sim_threshold = sim_threshold
        self.ttl_sec = ttl_sec
        self.cache: list[CacheEntry] = []
        self.total_spend = 0.0
        self.cache_hits = 0
        self.total_requests = 0

    def ask(self, query: str, role: str = "member") -> dict[str, object]:
        self.total_requests += 1
        now = time.monotonic()
        qv = _vec(query)

        # Scope-isolated semantic cache lookup (prevents cross-role data leakage)
        self.cache = [e for e in self.cache if e.expires_at > now]
        best_match: tuple[float, CacheEntry] | None = None
        for entry in self.cache:
            if entry.scope != role:
                continue
            sim = _cosine(qv, entry.vec)
            if sim >= self.sim_threshold and (best_match is None or sim > best_match[0]):
                best_match = (sim, entry)

        if best_match is not None:
            self.cache_hits += 1
            return {"source": "cache", "tier": "cache", "sim": round(best_match[0], 3), "answer": best_match[1].response}

        tier = choose_model_tier(query)
        cost = PRO_COST_PER_REQ if tier == "pro" else MINI_COST_PER_REQ
        self.total_spend += cost
        reply = f"[{tier.upper()}] Response for: {query}"
        self.cache.append(CacheEntry(role, query, qv, reply, now + self.ttl_sec))
        return {"source": "model", "tier": tier, "sim": 0.0, "answer": reply}


def main() -> int:
    gw = RoutedCachedGateway(sim_threshold=0.82, ttl_sec=5.0)

    r1 = gw.ask("How do I create a Python venv?", role="member")
    r2 = gw.ask("How do I create Python venv?", role="member")  # Should hit semantic cache
    r3 = gw.ask("How do I create Python venv?", role="admin")   # Different role -> isolated cache miss
    r4 = gw.ask("Compare architecture trade-offs between HNSW and flat vector search", role="member")

    baseline_all_pro = gw.total_requests * PRO_COST_PER_REQ
    savings_pct = (1.0 - gw.total_spend / baseline_all_pro) * 100

    print("R1:", r1)
    print("R2 (cache hit):", r2)
    print("R3 (different role isolated):", r3)
    print("R4 (complex -> pro):", r4)
    print(f"Baseline All-Pro: ${baseline_all_pro:.4f} | Actual Spend: ${gw.total_spend:.4f} | Savings: {savings_pct:.1f}%")

    assert r1["tier"] == "mini"
    assert r2["source"] == "cache"
    assert r3["source"] == "model"  # Cross-role cache isolation enforced!
    assert r4["tier"] == "pro"
    assert savings_pct > 50.0
    print("All model routing & scoped semantic cache checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
