#!/usr/bin/env python3
"""Station 07 Example: Overlapping chunker and persistent MiniVectorStore with metadata pre-filtering."""

from __future__ import annotations

import json
import math
import re
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path


def chunk_words(text: str, chunk_size: int = 18, overlap: int = 4) -> list[str]:
    """Split text into overlapping word chunks."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and 0 <= overlap < chunk_size")
    words = text.split()
    if len(words) <= chunk_size:
        return [" ".join(words)] if words else []
    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_size]
        chunks.append(" ".join(piece))
        if start + chunk_size >= len(words):
            break
    return chunks


def _features(text: str) -> Counter[str]:
    tokens = re.findall(r"[a-z0-9\u0600-\u06FF]+", text.lower())
    grams = [f"#{w[i:i+3]}" for w in tokens if len(w) >= 3 for i in range(len(w) - 2)]
    return Counter(tokens + grams)


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    common = set(a) & set(b)
    dot = sum(a[k] * b[k] for k in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


@dataclass
class VectorRecord:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, str]
    vector: dict[str, float]


class MiniVectorStore:
    """In-memory vector store with JSON persistence, upsert, delete, and metadata pre-filtering."""

    def __init__(self) -> None:
        self.records: dict[str, VectorRecord] = {}

    def _embed(self, text: str) -> dict[str, float]:
        counts = _features(text)
        norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
        return {k: round(v / norm, 5) for k, v in counts.items()}

    def upsert_document(
        self,
        doc_id: str,
        text: str,
        metadata: dict[str, str],
        chunk_size: int = 18,
        overlap: int = 4,
    ) -> int:
        # Remove stale chunks for this doc_id before inserting updated chunks
        self.delete_by_doc_id(doc_id)
        chunks = chunk_words(text, chunk_size=chunk_size, overlap=overlap)
        for idx, chunk in enumerate(chunks):
            cid = f"{doc_id}::chunk_{idx:02d}"
            self.records[cid] = VectorRecord(
                chunk_id=cid,
                doc_id=doc_id,
                text=chunk,
                metadata=dict(metadata),
                vector=self._embed(chunk),
            )
        return len(chunks)

    def delete_by_doc_id(self, doc_id: str) -> int:
        to_remove = [cid for cid, rec in self.records.items() if rec.doc_id == doc_id]
        for cid in to_remove:
            del self.records[cid]
        return len(to_remove)

    def query(
        self,
        query_text: str,
        top_k: int = 3,
        where: dict[str, str] | None = None,
    ) -> list[tuple[float, VectorRecord]]:
        # Pre-filter records by metadata before computing similarity scores
        candidates = [
            rec
            for rec in self.records.values()
            if where is None or all(rec.metadata.get(k) == v for k, v in where.items())
        ]
        q_vec = self._embed(query_text)
        scored = [(round(_cosine(q_vec, rec.vector), 4), rec) for rec in candidates]
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:top_k]

    def save(self, path: Path) -> None:
        payload = [asdict(rec) for rec in self.records.values()]
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> MiniVectorStore:
        store = cls()
        for item in json.loads(path.read_text(encoding="utf-8")):
            rec = VectorRecord(**item)
            store.records[rec.chunk_id] = rec
        return store


def main() -> int:
    store = MiniVectorStore()
    store.upsert_document(
        "doc_rag",
        "Vector stores index overlapping document chunks with metadata filters so RAG pipelines retrieve accurate context quickly and avoid stale results.",
        metadata={"track": "ai-engineering", "lang": "en"},
        chunk_size=12,
        overlap=3,
    )
    store.upsert_document(
        "doc_sec",
        "يجب تطبيق تنقيح البيانات الحساسة وحجب مفاتيح API قبل حفظ السجلات أو تمريرها لنماذج الذكاء الاصطناعي الخارجية.",
        metadata={"track": "security", "lang": "ar"},
        chunk_size=12,
        overlap=3,
    )

    # Pre-filtered query targeting track=security only
    sec_hits = store.query("حماية مفاتيح API والبيانات", top_k=2, where={"track": "security"})
    print("Pre-filtered security hits:", [(s, r.chunk_id) for s, r in sec_hits])
    assert sec_hits and all(r.metadata["track"] == "security" for _, r in sec_hits)

    # Persist to disk and reload
    with tempfile.TemporaryDirectory(prefix="sdc-vs-") as tmp:
        index_file = Path(tmp) / "vector_store.json"
        store.save(index_file)
        reloaded = MiniVectorStore.load(index_file)
        assert len(reloaded.records) == len(store.records)

        # Upsert doc_rag with updated text (stale chunks must disappear)
        reloaded.upsert_document("doc_rag", "Updated short RAG guide.", metadata={"track": "ai-engineering", "lang": "en"})
        rag_chunks = [r for r in reloaded.records.values() if r.doc_id == "doc_rag"]
        assert len(rag_chunks) == 1
        print("Persistence + stale-chunk cleanup verified cleanly!")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
