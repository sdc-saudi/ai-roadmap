"""Programmatic multi-layer citation, inline tag, verbatim quote, and ID-safe numeric verifier."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .embeddings import normalize_bilingual
from .schemas import GroundedQAAnswer, RetrievedEvidence

# Inline citation tags such as [POL-02], [KB-02]
INLINE_CITATION_RE = re.compile(r"\[([A-Za-z]{2,10}-\d{1,4})\]")

# Hyphenated alphanumeric identifiers (e.g., POL-02, KB-02, ERR-409, AES-256, sa-central-1, Net-30, IFRS-15)
ALPHANUM_ID_RE = re.compile(
    r"(?<![A-Za-z0-9_-])[A-Za-z][A-Za-z0-9_]*(?:-[A-Za-z0-9_]+)*-\d+(?:-[A-Za-z0-9_]+)*(?![A-Za-z0-9_-])"
)

# Standalone numbers and percentages (including Arabic-prefixed numbers such as "و99.94%")
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?:%(?![A-Za-z0-9_])|(?![A-Za-z0-9_%]|\.\d))")


class CitationVerificationError(ValueError):
    """Raised when an LLM answer fails deterministic grounding, inline citation, quote, or numeric verification."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {detail}")


def extract_grounded_numbers(text: str, known_chunk_ids: Sequence[str] = ()) -> set[str]:
    """Extract factual numbers while stripping chunk IDs (`POL-02`, `KB-02`) and hyphenated IDs (`ERR-409`, `AES-256`).

    Prevents false-positive `numeric_mismatch` when a valid claim references `POL-02` or `KB-02`,
    while strictly catching integer drift (`30` vs `60`), percentage drift (`99.95%` vs `و99.94%`),
    and Eastern Arabic-Indic digit drift (`٦٠`).
    """
    cleaned = normalize_bilingual(text)
    normalized_ids = sorted({normalize_bilingual(cid) for cid in known_chunk_ids if cid}, key=len, reverse=True)
    for cid_norm in normalized_ids:
        cleaned = re.sub(rf"(?<![A-Za-z0-9_-]){re.escape(cid_norm)}(?![A-Za-z0-9_-])", " ", cleaned)
    cleaned = ALPHANUM_ID_RE.sub(" ", cleaned)
    return set(NUMBER_RE.findall(cleaned))


def verify_grounded_answer(
    response: GroundedQAAnswer,
    retrieved: Sequence[RetrievedEvidence],
) -> GroundedQAAnswer:
    """Enforce 4 deterministic grounding gates before any RAG answer reaches an end user."""
    if response.abstained:
        return response

    chunk_map = {item.chunk.chunk_id: item.chunk for item in retrieved}
    known_ids = list(chunk_map.keys())

    # Gate 1: Verify every inline [CHUNK-ID] citation tag in answer text belongs to retrieved evidence
    inline_tags = INLINE_CITATION_RE.findall(response.answer)
    if not inline_tags:
        raise CitationVerificationError(
            "missing_inline_citation",
            "Non-abstained answer must include inline citation markers such as [POL-02].",
        )
    for tag in inline_tags:
        if tag not in chunk_map:
            raise CitationVerificationError(
                "fabricated_inline_citation",
                f"Inline citation [{tag}] does not exist in retrieved chunks {known_ids}.",
            )

    # Gate 2..4: Verify every CitedClaim's chunk_id, verbatim_quote, and ID-safe numeric grounding
    for claim in response.claims:
        if claim.chunk_id not in chunk_map:
            raise CitationVerificationError(
                "fabricated_chunk_id",
                f"Claim cites chunk_id={claim.chunk_id!r}, which is absent from retrieved set {known_ids}.",
            )
        source_chunk = chunk_map[claim.chunk_id]
        norm_source = normalize_bilingual(source_chunk.contextual_text)
        norm_quote = normalize_bilingual(claim.verbatim_quote)
        if not norm_quote or norm_quote not in norm_source:
            raise CitationVerificationError(
                "ungrounded_quote",
                f"Verbatim quote not found inside cited chunk {claim.chunk_id!r}: {claim.verbatim_quote!r}",
            )

        claim_nums = extract_grounded_numbers(claim.statement, known_chunk_ids=known_ids)
        source_nums = extract_grounded_numbers(source_chunk.contextual_text, known_chunk_ids=known_ids)
        ungrounded = sorted(claim_nums - source_nums)
        if ungrounded:
            raise CitationVerificationError(
                "numeric_mismatch",
                f"Claim introduces ungrounded number(s) {ungrounded} not present in {claim.chunk_id!r} ({sorted(source_nums)}).",
            )

    return response
