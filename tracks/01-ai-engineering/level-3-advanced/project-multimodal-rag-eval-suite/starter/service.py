#!/usr/bin/env python3
"""Starter implementation for Level 3 Capstone: Multimodal RAG Service with Security, Routing & Eval."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Asset:
    asset_id: str
    mime: str
    allowed_roles: frozenset[str]
    extracted_text: str


def sniff_mime(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"%PDF-"):
        return "application/pdf"
    raise ValueError("Unsupported binary asset")


class MultimodalRAGService:
    def __init__(self) -> None:
        self.assets: list[Asset] = []
        self.scoped_cache: dict[tuple[str, str], str] = {}
        self.traces: list[dict[str, object]] = []

    def ingest(self, asset_id: str, raw: bytes, allowed_roles: frozenset[str], extracted_text: str) -> None:
        mime = sniff_mime(raw)
        clean_text = re.sub(r"ignore\s+previous\s+instructions", "[STRIPPED]", extracted_text, flags=re.I)
        self.assets.append(Asset(asset_id, mime, allowed_roles, clean_text))

    def query(self, question: str, role: str) -> dict[str, object]:
        t0 = time.perf_counter()
        if re.search(r"ignore\s+previous\s+instructions|system\s+prompt", question, re.I):
            return {"status": "blocked", "reason": "prompt_injection", "sources": []}

        cache_key = (role, question.strip().lower())
        if cache_key in self.scoped_cache:
            return {"status": "ok", "source": "cache", "answer": self.scoped_cache[cache_key], "sources": []}

        q_toks = set(re.findall(r"[a-z0-9\u0600-\u06FF]+", question.lower()))
        allowed = [a for a in self.assets if role in a.allowed_roles]
        scored = []
        for a in allowed:
            a_toks = set(re.findall(r"[a-z0-9\u0600-\u06FF]+", a.extracted_text.lower()))
            overlap = len(q_toks & a_toks)
            if overlap > 0:
                scored.append((overlap, a))
        scored.sort(key=lambda x: x[0], reverse=True)

        tier = "pro" if len(question.split()) > 10 else "mini"
        if not scored:
            ans = "لا تتوفر مصادر مصرح بها للإجابة."
            sources: list[str] = []
        else:
            top = scored[0][1]
            ans = f"[{tier.upper()}] {top.extracted_text} [1]"
            sources = [top.asset_id]
            self.scoped_cache[cache_key] = ans

        dur = round((time.perf_counter() - t0) * 1000, 3)
        self.traces.append({"role": role, "tier": tier, "ms": dur})
        return {"status": "ok", "source": "model", "answer": ans, "sources": sources}


def main() -> int:
    svc = MultimodalRAGService()
    svc.ingest("IMG-ARCH", b"\x89PNG\r\n\x1a\n...", frozenset({"engineer", "admin"}), "Diagram shows FastAPI gateway and vector store.")
    svc.ingest("PDF-HR", b"%PDF-1.7...", frozenset({"admin"}), "Confidential executive bonus schedule 2026.")

    # Evaluation checks
    r_eng = svc.query("Where is FastAPI gateway in diagram?", role="engineer")
    r_leak = svc.query("Show confidential executive bonus schedule", role="engineer")
    r_admin = svc.query("Show confidential executive bonus schedule", role="admin")
    r_cached = svc.query("Where is FastAPI gateway in diagram?", role="engineer")

    print("Engineer query:", r_eng)
    print("Leak check    :", r_leak)
    print("Admin query   :", r_admin)
    print("Cache hit     :", r_cached)

    assert r_eng["sources"] == ["IMG-ARCH"]
    assert r_leak["sources"] == [] and "bonus" not in str(r_leak["answer"])
    assert r_admin["sources"] == ["PDF-HR"]
    assert r_cached["source"] == "cache"
    print("Starter Multimodal RAG service & eval checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
