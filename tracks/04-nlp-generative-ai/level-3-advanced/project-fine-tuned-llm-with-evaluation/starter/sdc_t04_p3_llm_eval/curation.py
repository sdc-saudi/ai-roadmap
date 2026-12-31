"""Stage 1: Bilingual Corpus Quality Filter, MinHash LSH Dedup & Benchmark Decontamination."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz import fuzz

_HTML_TAG_RE = re.compile(r"<(?:script|html|body|div|style|iframe)\b", re.IGNORECASE)
_TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")


class CuratedSample(BaseModel):
    """Single clean bilingual SFT training example passing quality, dedup, and decontamination."""

    model_config = ConfigDict(extra="forbid")

    id: str
    dialect: Literal["ar_msa", "ar_gulf", "en_general"]
    evidence: str
    prompt: str
    response: str


class CurationReport(BaseModel):
    """Audit summary of Stage 1 corpus curation."""

    model_config = ConfigDict(extra="forbid")

    raw_count: int = Field(ge=0)
    dropped_quality: int = Field(ge=0)
    dropped_near_duplicate: int = Field(ge=0)
    dropped_contaminated: int = Field(ge=0)
    kept_count: int = Field(ge=0)
    dropped_ids: dict[str, list[str]]


def _normalize(text: str) -> str:
    t = _TASHKEEL_RE.sub("", text.strip().lower())
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    t = t.replace("ة", "ه").replace("ى", "ي")
    t = re.sub(r"[^\w\s\u0600-\u06FF]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _passes_quality_filter(sample: CuratedSample) -> bool:
    combined = f"{sample.evidence} {sample.prompt} {sample.response}"
    if _HTML_TAG_RE.search(combined):
        return False
    tokens = _normalize(combined).split()
    if len(tokens) < 10:
        return False
    # Reject degenerate repetition loops on the response text (unique-token ratio < 0.45)
    resp_tokens = _normalize(sample.response).split()
    if len(resp_tokens) < 4:
        return False
    unique_ratio = len(set(resp_tokens)) / len(resp_tokens)
    return unique_ratio >= 0.45


def _word_shingles(text: str, k: int = 3) -> set[str]:
    toks = _normalize(text).split()
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def _minhash_signature(shingles: set[str], num_perm: int = 32) -> tuple[int, ...]:
    if not shingles:
        return (0,) * num_perm
    sig: list[int] = []
    for seed in range(num_perm):
        min_h = (1 << 64) - 1
        for sh in shingles:
            digest = hashlib.blake2b(f"{seed}:{sh}".encode(), digest_size=8).digest()
            val = int.from_bytes(digest, "big")
            if val < min_h:
                min_h = val
        sig.append(min_h)
    return tuple(sig)


def _jaccard_from_sigs(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
    return sum(1 for a, b in zip(sig_a, sig_b, strict=True) if a == b) / len(sig_a)


def _char_13grams(text: str) -> set[str]:
    norm = _normalize(text)
    if len(norm) < 13:
        return {norm} if norm else set()
    return {norm[i : i + 13] for i in range(len(norm) - 12)}


def load_jsonl(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8 JSONL fixture file into a list of dicts."""
    rows: list[dict[str, str]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def curate_bilingual_corpus(
    train_raw_path: Path,
    eval_heldout_path: Path,
    *,
    dedup_jaccard_threshold: float = 0.80,
    decontam_fuzz_threshold: float = 85.0,
) -> tuple[list[CuratedSample], CurationReport]:
    """Run quality filter, MinHash LSH near-dedup, and 13-gram/RapidFuzz decontamination.

    Benchmark canary items (`EV*_BENCH_CANARY*`) represent held-out benchmark questions
    that must never leak into training. Any training item sharing a 13-gram + high
    RapidFuzz similarity with a canary benchmark item is purged.
    """
    raw_rows = load_jsonl(train_raw_path)
    eval_rows = load_jsonl(eval_heldout_path)

    # Identify held-out benchmark canary texts that must be strictly decontaminated
    canary_texts = [
        _normalize(f"{r['prompt']} {r['reference']}")
        for r in eval_rows
        if "CANARY" in str(r.get("id", "")).upper()
    ]
    canary_13grams = [_char_13grams(t) for t in canary_texts]

    dropped_ids: dict[str, list[str]] = {
        "quality": [],
        "near_duplicate": [],
        "contaminated": [],
    }
    quality_kept: list[CuratedSample] = []
    for row in raw_rows:
        sample = CuratedSample.model_validate(row)
        if not _passes_quality_filter(sample):
            dropped_ids["quality"].append(sample.id)
            continue
        quality_kept.append(sample)

    # MinHash LSH (b=8 bands x r=4 rows = 32 hashes) for near-duplicate removal
    bands, rows_per_band = 8, 4
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    kept_sigs: list[tuple[int, ...]] = []
    dedup_kept: list[CuratedSample] = []

    for sample in quality_kept:
        shingles = _word_shingles(f"{sample.prompt} {sample.response}", k=3)
        sig = _minhash_signature(shingles, num_perm=bands * rows_per_band)
        candidates: set[int] = set()
        for b in range(bands):
            key = (b, sig[b * rows_per_band : (b + 1) * rows_per_band])
            candidates.update(buckets.get(key, ()))
        is_dup = any(_jaccard_from_sigs(sig, kept_sigs[c]) >= dedup_jaccard_threshold for c in candidates)
        if is_dup:
            dropped_ids["near_duplicate"].append(sample.id)
            continue
        idx = len(dedup_kept)
        dedup_kept.append(sample)
        kept_sigs.append(sig)
        for b in range(bands):
            key = (b, sig[b * rows_per_band : (b + 1) * rows_per_band])
            buckets.setdefault(key, []).append(idx)

    # Benchmark decontamination (13-gram overlap + RapidFuzz ratio)
    final_kept: list[CuratedSample] = []
    for sample in dedup_kept:
        norm_txt = _normalize(f"{sample.prompt} {sample.response}")
        s_13g = _char_13grams(norm_txt)
        contaminated = False
        for c_txt, c_13g in zip(canary_texts, canary_13grams, strict=True):
            overlap_13g = len(s_13g & c_13g)
            ratio = float(fuzz.ratio(norm_txt, c_txt))
            if overlap_13g >= 5 and ratio >= decontam_fuzz_threshold:
                contaminated = True
                break
        if contaminated:
            dropped_ids["contaminated"].append(sample.id)
            continue
        final_kept.append(sample)

    report = CurationReport(
        raw_count=len(raw_rows),
        dropped_quality=len(dropped_ids["quality"]),
        dropped_near_duplicate=len(dropped_ids["near_duplicate"]),
        dropped_contaminated=len(dropped_ids["contaminated"]),
        kept_count=len(final_kept),
        dropped_ids=dropped_ids,
    )
    return final_kept, report
