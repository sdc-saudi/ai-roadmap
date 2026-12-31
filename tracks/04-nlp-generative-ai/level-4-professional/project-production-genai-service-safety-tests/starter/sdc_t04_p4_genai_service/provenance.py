"""Stage 1: MinHash LSH deduplication, 13-gram/RapidFuzz decontamination, and SHA-256 provenance manifest."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from rapidfuzz import fuzz

BENCHMARK_CANARIES: tuple[str, ...] = (
    "BENCHMARK CANARY HELDOUT QUESTION: Explain exact group-wise INT8 quantization parity verification for production GenAI.",
)


class KBDocument(BaseModel):
    """Validated bilingual knowledge-base document."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    summary_code: str
    locale: str
    text_ar: str
    text_en: str
    keywords: str


class ProvenanceManifest(BaseModel):
    """Auditable dataset and SafeTensors adapter SHA-256 provenance manifest."""

    model_config = ConfigDict(extra="forbid")

    raw_doc_count: int
    kept_doc_count: int
    dropped_duplicates: int
    dropped_contaminated: int
    kept_doc_ids: list[str]
    corpus_sha256: str
    adapter_sha256: str
    adapter_bytes: int
    manifest_sha256: str


def _canonical_tokens(text: str) -> list[str]:
    norm = unicodedata.normalize("NFKC", text.lower())
    norm = "".join(c for c in norm if unicodedata.category(c) != "Mn" and c != "\u0640")
    return re.findall(r"[\u0600-\u06FF]+|[a-z0-9]+", norm)


def _shingles(text: str, k: int = 3) -> set[str]:
    toks = _canonical_tokens(text)
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def _minhash_signature(shingles: set[str], num_perm: int = 32) -> tuple[int, ...]:
    if not shingles:
        return (0,) * num_perm
    sig: list[int] = []
    for seed in range(num_perm):
        min_val = min(
            int.from_bytes(hashlib.blake2b(f"{seed}:{sh}".encode(), digest_size=8).digest(), "big")
            for sh in shingles
        )
        sig.append(min_val)
    return tuple(sig)


def _lsh_bands(sig: tuple[int, ...], bands: int = 8) -> list[tuple[int, tuple[int, ...]]]:
    rows = len(sig) // bands
    return [(b, sig[b * rows : (b + 1) * rows]) for b in range(bands)]


def _is_contaminated(doc_text: str, canaries: tuple[str, ...] = BENCHMARK_CANARIES) -> bool:
    doc_toks = _canonical_tokens(doc_text)
    doc_13grams = (
        {" ".join(doc_toks[i : i + 13]) for i in range(len(doc_toks) - 12)} if len(doc_toks) >= 13 else set()
    )
    for canary in canaries:
        can_toks = _canonical_tokens(canary)
        can_13grams = (
            {" ".join(can_toks[i : i + 13]) for i in range(len(can_toks) - 12)} if len(can_toks) >= 13 else set()
        )
        if doc_13grams and can_13grams and (doc_13grams & can_13grams):
            return True
        if fuzz.token_set_ratio(doc_text.lower(), canary.lower()) >= 85.0:
            return True
    return False


def curate_kb_with_provenance(kb_path: Path) -> tuple[list[KBDocument], dict[str, object]]:
    """Load JSONL corpus, deduplicate via MinHash LSH, decontaminate via 13-gram/RapidFuzz, and hash."""
    raw_lines = [ln for ln in kb_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    raw_docs = [KBDocument.model_validate_json(ln) for ln in raw_lines]

    buckets: dict[tuple[int, tuple[int, ...]], list[str]] = {}
    kept: list[KBDocument] = []
    dropped_dups = 0
    dropped_contam = 0

    for doc in raw_docs:
        combined = f"{doc.text_ar} {doc.text_en}"
        if _is_contaminated(combined):
            dropped_contam += 1
            continue

        sig = _minhash_signature(_shingles(combined))
        bands = _lsh_bands(sig)
        is_dup = any(band in buckets for band in bands)
        if is_dup:
            dropped_dups += 1
            continue

        for band in bands:
            buckets.setdefault(band, []).append(doc.doc_id)
        kept.append(doc)

    canonical_payload = json.dumps(
        [d.model_dump() for d in kept],
        sort_keys=True,
        ensure_ascii=False,
    )
    corpus_sha256 = hashlib.sha256(canonical_payload.encode()).hexdigest()

    stats = {
        "raw_doc_count": len(raw_docs),
        "kept_doc_count": len(kept),
        "dropped_duplicates": dropped_dups,
        "dropped_contaminated": dropped_contam,
        "kept_doc_ids": [d.doc_id for d in kept],
        "corpus_sha256": corpus_sha256,
    }
    return kept, stats


def finalize_provenance_manifest(
    corpus_stats: dict[str, object],
    adapter_path: Path,
) -> ProvenanceManifest:
    """Attach SHA-256 fingerprint of the saved SafeTensors LoRA adapter to form an immutable manifest."""
    adapter_bytes = adapter_path.read_bytes()
    adapter_sha256 = hashlib.sha256(adapter_bytes).hexdigest()
    digest_input = json.dumps(
        {
            "corpus_sha256": corpus_stats["corpus_sha256"],
            "adapter_sha256": adapter_sha256,
            "kept_doc_ids": corpus_stats["kept_doc_ids"],
        },
        sort_keys=True,
    )
    manifest_sha256 = hashlib.sha256(digest_input.encode()).hexdigest()
    return ProvenanceManifest(
        raw_doc_count=int(corpus_stats["raw_doc_count"]),  # type: ignore[arg-type]
        kept_doc_count=int(corpus_stats["kept_doc_count"]),  # type: ignore[arg-type]
        dropped_duplicates=int(corpus_stats["dropped_duplicates"]),  # type: ignore[arg-type]
        dropped_contaminated=int(corpus_stats["dropped_contaminated"]),  # type: ignore[arg-type]
        kept_doc_ids=list(corpus_stats["kept_doc_ids"]),  # type: ignore[arg-type]
        corpus_sha256=str(corpus_stats["corpus_sha256"]),
        adapter_sha256=adapter_sha256,
        adapter_bytes=len(adapter_bytes),
        manifest_sha256=manifest_sha256,
    )
