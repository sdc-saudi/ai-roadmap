"""Deterministic sticky Canary & Shadow traffic router with automatic SLO-breach rollback."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class CanaryShadowRouter:
    """Sticky percentage router for @champion/@challenger with shadow logging and auto-rollback."""

    canary_pct: int = 20
    shadow_enabled: bool = True
    max_canary_error_rate: float = 0.05
    min_samples_before_rollback: int = 3
    canary_requests: int = 0
    canary_errors: int = 0
    rolled_back: bool = False
    shadow_comparisons: list[dict[str, float | str]] = field(default_factory=list)

    def sticky_bucket(self, user_id: str) -> int:
        """Deterministically hash user_id to [0, 99] so each user sticks to one model variant."""
        digest = hashlib.sha256(user_id.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big") % 100

    def route(self, user_id: str, *, has_challenger: bool) -> tuple[Literal["champion", "challenger"], bool]:
        """Return (primary_alias, run_shadow) deterministically."""
        if not has_challenger or self.canary_pct <= 0 or self.rolled_back:
            return "champion", (self.shadow_enabled and has_challenger and not self.rolled_back)
        bucket = self.sticky_bucket(user_id)
        if bucket < self.canary_pct:
            return "challenger", False
        return "champion", self.shadow_enabled

    def record_shadow_delta(self, request_id: str, champ_prob: float, chall_prob: float) -> float:
        delta = round(abs(champ_prob - chall_prob), 6)
        self.shadow_comparisons.append(
            {
                "request_id": request_id,
                "champion_prob": champ_prob,
                "challenger_prob": chall_prob,
                "abs_delta": delta,
            }
        )
        return delta

    def record_canary_outcome(self, *, errored: bool) -> bool:
        """Update canary error tally and trigger automatic rollback to 0% if SLO threshold breaches."""
        self.canary_requests += 1
        if errored:
            self.canary_errors += 1
        err_rate = self.canary_errors / max(1, self.canary_requests)
        if self.canary_requests >= self.min_samples_before_rollback and err_rate > self.max_canary_error_rate:
            self.canary_pct = 0
            self.rolled_back = True
            return True
        return False
