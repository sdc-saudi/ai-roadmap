#!/usr/bin/env python3
"""Station 11b: Context Engineering & Long-Context Patterns Lab.

Implements the four late-2026 production context engineering pillars:
1. Quantitative Break-Even Calculator (`tiktoken` + `Pydantic v2` + `numpy`) comparing
   Long-Context + Provider Prompt Caching (`128K-1M`) vs Chunked RAG across corpus sizes,
   update cadence, cache TTL (`5m` / `1h`), and hourly query traffic.
2. "Lost-in-the-Middle" Positional Degradation Evaluator (`numpy`) measuring recall across
   `start` / `middle` / `end` placements and applying edges-first salience ordering with
   explicit `<evidence>` XML framing.
3. Anthropic Contextual Retrieval Chunk-Header Synthesis (`httpx` + `respx` VCR cassette +
   strict OpenAI/Anthropic schemas) disambiguating bare bilingual chunks and proving recall lift.
4. Multi-Turn Context Compaction (`tiktoken` + `hashlib` + `Pydantic v2`) compressing older
   conversation turns into `CompactedHistory` while guaranteeing byte-identical frozen static
   prefix invariance (`prefix_sha256_before == prefix_sha256_after`).

Dual-Mode Contract:
- `MODE=LIVE_API`: Resolves `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` via Google Colab Secrets
  (`google.colab.userdata`) first then environment variables, executing real `httpx.Client`
  requests against `/v1/messages` or `/v1/responses`.
- `MODE=OFFLINE_VCR_CASSETTE`: Mounts an isolated `respx.MockRouter` recorded HTTP cassette
  (`examples/fixtures/bilingual_corpus_and_cassette.json`) for deterministic CI and zero-cost labs.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import respx
import tiktoken
from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
ANTHROPIC_API_VERSION = "2023-06-01"
DEFAULT_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "bilingual_corpus_and_cassette.json"

ProviderName = Literal["anthropic", "openai"]
CacheTTLChoice = Literal["5m", "1h"]
NeedlePosition = Literal["start", "middle", "end"]
RuntimeMode = Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]
ArchitectureChoice = Literal["long_context_cached", "chunked_rag"]


# ---------------------------------------------------------------------------
# Dual-Mode Credentials, Offline-Safe tiktoken & OpenAI Strict JSON Schema
# ---------------------------------------------------------------------------


def resolve_api_key(secret_name: str = "ANTHROPIC_API_KEY") -> str | None:
    """Resolve provider API credentials via Google Colab Secrets first, then environment variables."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        val = userdata.get(secret_name)
        if val:
            return str(val).strip()
    except Exception:
        pass
    env_val = os.getenv(secret_name)
    return env_val.strip() if env_val else None


def build_runtime_mode_banner(*, force_offline: bool = False) -> str:
    """Return an explicit runtime banner separating Live API mode from Offline VCR Cassette mode."""
    ant_key = None if force_offline else resolve_api_key("ANTHROPIC_API_KEY")
    oai_key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
    if ant_key or oai_key:
        active = [name for name, k in (("anthropic", ant_key), ("openai", oai_key)) if k]
        return (
            f"MODE=LIVE_API (providers={','.join(active)} resolved via Colab Secrets / env; "
            "live httpx requests enabled)"
        )
    return (
        "MODE=OFFLINE_VCR_CASSETTE (recorded Anthropic Messages + OpenAI Responses JSON cassette "
        "mounted via respx — NOT a live remote LLM; set ANTHROPIC_API_KEY or OPENAI_API_KEY for Live API)"
    )


def _build_airgapped_byte_bpe_fallback(encoding_name: str) -> tiktoken.Encoding:
    """Deterministic byte-level tiktoken.Encoding fallback ONLY when BPE vocab cache is offline."""
    return tiktoken.Encoding(
        name=f"{encoding_name}_offline_byte_bpe",
        pat_str=r".",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={"<|endoftext|>": 256},
    )


@lru_cache(maxsize=4)
def load_tiktoken_encoding(encoding_name: str = "o200k_base") -> tiktoken.Encoding:
    """Load real `o200k_base` tiktoken BPE vocabulary with safe offline fallback."""
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:
        return _build_airgapped_byte_bpe_fallback(encoding_name)


def count_tokens(text: str, encoding_name: str = "o200k_base") -> int:
    """Count exact BPE tokens using `tiktoken` (`o200k_base` with air-gapped fallback)."""
    if not text:
        return 0
    return len(load_tiktoken_encoding(encoding_name).encode(text))


def enforce_openai_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively enforce OpenAI `strict: true` JSON Schema rules.

    Guarantees `additionalProperties: false` on every object node, every key in `properties`
    listed in `required`, and ZERO `default` keys on strict property nodes.
    """
    strict_copy: dict[str, Any] = json.loads(json.dumps(schema))

    def _visit(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if node.get("type") == "object" or "properties" in node:
            node["additionalProperties"] = False
            props = node.get("properties")
            if isinstance(props, dict):
                node["required"] = list(props.keys())
                for prop_schema in props.values():
                    if isinstance(prop_schema, dict):
                        prop_schema.pop("default", None)
                        _visit(prop_schema)
        for defs_key in ("$defs", "definitions"):
            defs = node.get(defs_key)
            if isinstance(defs, dict):
                for sub in defs.values():
                    _visit(sub)
        if isinstance(node.get("items"), dict):
            _visit(node["items"])
        for comb_key in ("anyOf", "oneOf", "allOf"):
            comb = node.get(comb_key)
            if isinstance(comb, list):
                for sub in comb:
                    _visit(sub)

    _visit(strict_copy)
    return strict_copy


def load_station_fixture(fixture_path: Path | None = None) -> dict[str, Any]:
    """Load the station JSON fixture containing bilingual corpus, eval cases, and VCR cassette."""
    target = fixture_path or DEFAULT_FIXTURE_PATH
    return json.loads(target.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Bilingual Normalization Helper (Arabic + English)
# ---------------------------------------------------------------------------

_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u0640]")
_TOKEN_RE = re.compile(r"[a-z0-9_-]+|[\u0621-\u064A0-9]+")


def normalize_bilingual(text: str) -> str:
    """Normalize Arabic/English text (hamza unification, ta-marbuta, diacritics removal, lowercase)."""
    cleaned = _ARABIC_DIACRITICS_RE.sub("", text.lower())
    cleaned = cleaned.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    cleaned = cleaned.replace("ة", "ه").replace("ى", "ي")
    return cleaned


def tokenize_bilingual(text: str) -> list[str]:
    """Tokenize normalized bilingual Arabic/English text into searchable terms."""
    return _TOKEN_RE.findall(normalize_bilingual(text))


# ---------------------------------------------------------------------------
# Pillar 1: Quantitative Long-Context + Caching vs Chunked RAG Break-Even
# ---------------------------------------------------------------------------


class ProviderCacheProfile(BaseModel):
    """Provider prompt-cache pricing multipliers and TTL window."""

    model_config = ConfigDict(extra="forbid")

    provider: ProviderName
    model: str = Field(..., min_length=1)
    base_input_usd_per_1m: float = Field(..., gt=0.0)
    output_usd_per_1m: float = Field(..., gt=0.0)
    cache_write_multiplier: float = Field(..., ge=1.0, le=3.0)
    cache_read_multiplier: float = Field(..., gt=0.0, lt=1.0)
    cache_ttl: CacheTTLChoice = "5m"

    @computed_field
    @property
    def ttl_minutes(self) -> int:
        return 5 if self.cache_ttl == "5m" else 60


DEFAULT_PROVIDER_PROFILES: dict[tuple[ProviderName, CacheTTLChoice], ProviderCacheProfile] = {
    ("anthropic", "5m"): ProviderCacheProfile(
        provider="anthropic",
        model="claude-sonnet-4-20250514",
        base_input_usd_per_1m=3.00,
        output_usd_per_1m=15.00,
        cache_write_multiplier=1.25,
        cache_read_multiplier=0.10,
        cache_ttl="5m",
    ),
    ("anthropic", "1h"): ProviderCacheProfile(
        provider="anthropic",
        model="claude-sonnet-4-20250514",
        base_input_usd_per_1m=3.00,
        output_usd_per_1m=15.00,
        cache_write_multiplier=2.00,
        cache_read_multiplier=0.10,
        cache_ttl="1h",
    ),
    ("openai", "5m"): ProviderCacheProfile(
        provider="openai",
        model="gpt-4.1",
        base_input_usd_per_1m=2.00,
        output_usd_per_1m=8.00,
        cache_write_multiplier=1.00,
        cache_read_multiplier=0.25,
        cache_ttl="5m",
    ),
}


class BreakEvenScenario(BaseModel):
    """Validated workload specification comparing Long-Context + Cache vs Chunked RAG."""

    model_config = ConfigDict(extra="forbid")

    corpus_tokens: int = Field(..., ge=1_000, le=1_000_000)
    queries_per_hour: float = Field(..., gt=0.0, le=100_000.0)
    doc_updates_per_hour: float = Field(default=0.25, ge=0.0, le=1_000.0)
    avg_query_tokens: int = Field(default=250, ge=16, le=16_000)
    avg_output_tokens: int = Field(default=450, ge=32, le=16_000)
    rag_retrieved_tokens: int = Field(default=3_200, ge=256, le=64_000)
    embedding_usd_per_1m: float = Field(default=0.06, ge=0.0, le=5.0)
    rag_infra_usd_per_month: float = Field(default=65.0, ge=0.0, le=10_000.0)
    rag_rerank_usd_per_1k_queries: float = Field(default=1.0, ge=0.0, le=50.0)
    active_hours_per_month: float = Field(default=240.0, gt=0.0, le=744.0)
    provider_profile: ProviderCacheProfile = Field(
        default_factory=lambda: DEFAULT_PROVIDER_PROFILES[("anthropic", "5m")]
    )

    @model_validator(mode="after")
    def _validate_rag_smaller_than_corpus(self) -> BreakEvenScenario:
        if self.rag_retrieved_tokens > self.corpus_tokens:
            raise ValueError("rag_retrieved_tokens cannot exceed corpus_tokens.")
        return self


class CostCurvePoint(BaseModel):
    """Single point on the hourly/monthly cost comparison curve."""

    model_config = ConfigDict(extra="forbid")

    queries_per_hour: float = Field(..., gt=0.0)
    long_context_hourly_usd: float = Field(..., ge=0.0)
    rag_hourly_usd: float = Field(..., ge=0.0)
    long_context_monthly_usd: float = Field(..., ge=0.0)
    rag_monthly_usd: float = Field(..., ge=0.0)
    cheaper_architecture: ArchitectureChoice


class BreakEvenAnalysis(BaseModel):
    """Complete quantitative economics comparison between Long-Context + Cache and Chunked RAG."""

    model_config = ConfigDict(extra="forbid")

    corpus_tokens: int
    queries_per_hour: float
    cache_refreshes_per_hour: float = Field(..., ge=0.0)
    long_context_hourly_usd: float = Field(..., ge=0.0)
    rag_hourly_usd: float = Field(..., ge=0.0)
    long_context_monthly_usd: float = Field(..., ge=0.0)
    rag_monthly_usd: float = Field(..., ge=0.0)
    monthly_delta_usd: float
    recommended_architecture: ArchitectureChoice
    crossover_queries_per_hour: float | None = None
    crossover_corpus_tokens: int | None = None
    curve: list[CostCurvePoint] = Field(default_factory=list)


def measure_corpus_tokens(documents: list[dict[str, Any]], encoding_name: str = "o200k_base") -> int:
    """Measure total BPE tokens across a corpus structure using real `tiktoken`."""
    total = 0
    for doc in documents:
        title = str(doc.get("doc_title", ""))
        total += count_tokens(title, encoding_name=encoding_name)
        for chunk in doc.get("chunks", []):
            total += count_tokens(str(chunk.get("bare_text", "")), encoding_name=encoding_name)
    return total


def _expected_cache_refreshes_per_hour(
    *,
    queries_per_hour: float,
    doc_updates_per_hour: float,
    ttl_minutes: int,
) -> float:
    """Compute expected cache write events per hour from TTL expiry + document mutations.

    Under Poisson arrivals with rate `queries_per_hour`, a cache entry expires idle if the gap
    between consecutive queries exceeds `ttl_hours`, giving expiry probability `exp(-q * ttl)`.
    Document mutations also invalidate the active prefix (bounded by available queries).
    """
    ttl_hours = ttl_minutes / 60.0
    idle_expiries = queries_per_hour * float(np.exp(-queries_per_hour * ttl_hours))
    mutation_refreshes = min(queries_per_hour, doc_updates_per_hour)
    # At most every query is a cold write; at least 1 write if there are queries and mutations/idle gaps
    return float(min(queries_per_hour, max(idle_expiries, mutation_refreshes) + 0.5 * min(idle_expiries, mutation_refreshes)))


def _hourly_costs_for_qph(scenario: BreakEvenScenario, qph: float) -> tuple[float, float, float]:
    """Return (long_context_hourly_usd, rag_hourly_usd, refreshes_per_hour) at a given QPH."""
    prof = scenario.provider_profile
    per_m = 1_000_000.0
    refreshes = _expected_cache_refreshes_per_hour(
        queries_per_hour=qph,
        doc_updates_per_hour=scenario.doc_updates_per_hour,
        ttl_minutes=prof.ttl_minutes,
    )
    cache_reads = max(0.0, qph - refreshes)

    lc_write_usd = refreshes * (scenario.corpus_tokens / per_m) * prof.base_input_usd_per_1m * prof.cache_write_multiplier
    lc_read_usd = cache_reads * (scenario.corpus_tokens / per_m) * prof.base_input_usd_per_1m * prof.cache_read_multiplier
    lc_turn_usd = qph * (
        (scenario.avg_query_tokens / per_m) * prof.base_input_usd_per_1m
        + (scenario.avg_output_tokens / per_m) * prof.output_usd_per_1m
    )
    lc_hourly = lc_write_usd + lc_read_usd + lc_turn_usd

    # Chunked RAG: fixed infra amortized hourly + re-embedding mutated docs + per-query embedding/retrieval/rerank/generation
    rag_infra_hourly = scenario.rag_infra_usd_per_month / scenario.active_hours_per_month
    rag_reembed_hourly = (
        scenario.doc_updates_per_hour * (scenario.corpus_tokens / per_m) * scenario.embedding_usd_per_1m
    )
    rag_query_embed = qph * (scenario.avg_query_tokens / per_m) * scenario.embedding_usd_per_1m
    rag_rerank = (qph / 1_000.0) * scenario.rag_rerank_usd_per_1k_queries
    rag_gen = qph * (
        ((scenario.rag_retrieved_tokens + scenario.avg_query_tokens) / per_m) * prof.base_input_usd_per_1m
        + (scenario.avg_output_tokens / per_m) * prof.output_usd_per_1m
    )
    rag_hourly = rag_infra_hourly + rag_reembed_hourly + rag_query_embed + rag_rerank + rag_gen
    return lc_hourly, rag_hourly, refreshes


def analyze_long_context_vs_rag(
    scenario: BreakEvenScenario,
    *,
    sweep_qph: list[float] | None = None,
) -> BreakEvenAnalysis:
    """Compute hourly/monthly cost curves and analytical crossover points for Long-Context vs RAG."""
    lc_hr, rag_hr, refreshes = _hourly_costs_for_qph(scenario, scenario.queries_per_hour)
    lc_mo = lc_hr * scenario.active_hours_per_month
    rag_mo = rag_hr * scenario.active_hours_per_month
    recommended: ArchitectureChoice = "long_context_cached" if lc_mo <= rag_mo else "chunked_rag"

    # Sweep QPH grid using numpy to locate the traffic crossover point
    qph_points = sweep_qph or [float(x) for x in np.geomspace(5.0, 2000.0, num=10)]
    curve: list[CostCurvePoint] = []
    for q in qph_points:
        c_lc, c_rag, _ = _hourly_costs_for_qph(scenario, q)
        curve.append(
            CostCurvePoint(
                queries_per_hour=round(q, 2),
                long_context_hourly_usd=round(c_lc, 4),
                rag_hourly_usd=round(c_rag, 4),
                long_context_monthly_usd=round(c_lc * scenario.active_hours_per_month, 2),
                rag_monthly_usd=round(c_rag * scenario.active_hours_per_month, 2),
                cheaper_architecture="long_context_cached" if c_lc <= c_rag else "chunked_rag",
            )
        )

    # Fine-grained numpy sweep for QPH crossover (where LC hourly - RAG hourly changes sign)
    fine_q = np.geomspace(1.0, 10_000.0, num=400)
    diffs = np.array(
        [_hourly_costs_for_qph(scenario, float(q))[0] - _hourly_costs_for_qph(scenario, float(q))[1] for q in fine_q]
    )
    sign_changes = np.where(np.diff(np.sign(diffs)) != 0)[0]
    crossover_qph: float | None = None
    if len(sign_changes) > 0:
        idx = int(sign_changes[0])
        q0, q1 = float(fine_q[idx]), float(fine_q[idx + 1])
        d0, d1 = float(diffs[idx]), float(diffs[idx + 1])
        frac = abs(d0) / (abs(d0) + abs(d1)) if (abs(d0) + abs(d1)) > 0 else 0.5
        crossover_qph = round(q0 + frac * (q1 - q0), 2)

    # Fine-grained numpy sweep for Corpus Size crossover at the current QPH
    fine_c = np.linspace(max(scenario.rag_retrieved_tokens + 500, 4_000), 1_000_000, num=200)
    c_diffs: list[float] = []
    for c_tok in fine_c:
        probe = scenario.model_copy(update={"corpus_tokens": int(c_tok)})
        p_lc, p_rag, _ = _hourly_costs_for_qph(probe, probe.queries_per_hour)
        c_diffs.append(p_lc - p_rag)
    c_arr = np.array(c_diffs)
    c_cross_idx = np.where(np.diff(np.sign(c_arr)) != 0)[0]
    crossover_corpus: int | None = None
    if len(c_cross_idx) > 0:
        idx = int(c_cross_idx[0])
        c0, c1 = float(fine_c[idx]), float(fine_c[idx + 1])
        d0, d1 = float(c_arr[idx]), float(c_arr[idx + 1])
        frac = abs(d0) / (abs(d0) + abs(d1)) if (abs(d0) + abs(d1)) > 0 else 0.5
        crossover_corpus = int(round(c0 + frac * (c1 - c0)))

    return BreakEvenAnalysis(
        corpus_tokens=scenario.corpus_tokens,
        queries_per_hour=scenario.queries_per_hour,
        cache_refreshes_per_hour=round(refreshes, 3),
        long_context_hourly_usd=round(lc_hr, 4),
        rag_hourly_usd=round(rag_hr, 4),
        long_context_monthly_usd=round(lc_mo, 2),
        rag_monthly_usd=round(rag_mo, 2),
        monthly_delta_usd=round(rag_mo - lc_mo, 2),
        recommended_architecture=recommended,
        crossover_queries_per_hour=crossover_qph,
        crossover_corpus_tokens=crossover_corpus,
        curve=curve,
    )


# ---------------------------------------------------------------------------
# Pillar 2: "Lost-in-the-Middle" Positional Degradation & Edges-First XML
# ---------------------------------------------------------------------------


class NeedleEvalCase(BaseModel):
    """Single needle-in-a-haystack evaluation observation across context depth."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(..., min_length=1)
    position: NeedlePosition
    depth_ratio: float = Field(..., ge=0.0, le=1.0)
    context_tokens: int = Field(..., ge=1_024)
    needle_fact: str = Field(..., min_length=1)
    unmitigated_recalled: bool
    edges_first_xml_recalled: bool


class PositionalEvalSummary(BaseModel):
    """Aggregated U-shaped positional recall statistics computed with `numpy`."""

    model_config = ConfigDict(extra="forbid")

    start_recall_unmitigated: float = Field(..., ge=0.0, le=1.0)
    middle_recall_unmitigated: float = Field(..., ge=0.0, le=1.0)
    end_recall_unmitigated: float = Field(..., ge=0.0, le=1.0)
    edges_vs_middle_drop: float
    overall_unmitigated_recall: float = Field(..., ge=0.0, le=1.0)
    overall_mitigated_recall: float = Field(..., ge=0.0, le=1.0)
    middle_recall_mitigated: float = Field(..., ge=0.0, le=1.0)
    mitigation_gain_middle: float


class EvidenceItem(BaseModel):
    """Retrieved or selected evidence block with salience score for positional ordering."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(..., min_length=1)
    source_title: str = Field(..., min_length=1)
    salience_score: float = Field(..., ge=0.0, le=1.0)
    content: str = Field(..., min_length=1)


def evaluate_lost_in_the_middle(cases: list[NeedleEvalCase]) -> PositionalEvalSummary:
    """Measure U-shaped positional recall across `start`/`middle`/`end` using `numpy`."""
    by_pos: dict[NeedlePosition, list[NeedleEvalCase]] = {"start": [], "middle": [], "end": []}
    for item in cases:
        by_pos[item.position].append(item)

    def _mean_bool(items: list[NeedleEvalCase], attr: str) -> float:
        if not items:
            return 0.0
        arr = np.array([1.0 if getattr(x, attr) else 0.0 for x in items], dtype=np.float64)
        return float(np.round(np.mean(arr), 4))

    start_u = _mean_bool(by_pos["start"], "unmitigated_recalled")
    mid_u = _mean_bool(by_pos["middle"], "unmitigated_recalled")
    end_u = _mean_bool(by_pos["end"], "unmitigated_recalled")
    edges_u = float(np.mean([start_u, end_u]))

    all_u = _mean_bool(cases, "unmitigated_recalled")
    all_m = _mean_bool(cases, "edges_first_xml_recalled")
    mid_m = _mean_bool(by_pos["middle"], "edges_first_xml_recalled")

    return PositionalEvalSummary(
        start_recall_unmitigated=start_u,
        middle_recall_unmitigated=mid_u,
        end_recall_unmitigated=end_u,
        edges_vs_middle_drop=round(edges_u - mid_u, 4),
        overall_unmitigated_recall=all_u,
        overall_mitigated_recall=all_m,
        middle_recall_mitigated=mid_m,
        mitigation_gain_middle=round(mid_m - mid_u, 4),
    )


def reorder_evidence_edges_first(items: list[EvidenceItem]) -> list[EvidenceItem]:
    """Place highest-salience evidence at the primacy (start) and recency (end) edges.

    Given items sorted descending by `salience_score` [e1, e2, e3, e4, e5, ...]:
    - Rank #1 -> index 0 (start edge)
    - Rank #2 -> index -1 (end edge)
    - Rank #3 -> index 1
    - Rank #4 -> index -2
    - Lowest-salience items settle into the center where attention is weakest.
    """
    if len(items) <= 2:
        return sorted(items, key=lambda x: x.salience_score, reverse=True)

    ranked = sorted(items, key=lambda x: x.salience_score, reverse=True)
    left: list[EvidenceItem] = []
    right: list[EvidenceItem] = []
    for idx, item in enumerate(ranked):
        if idx % 2 == 0:
            left.append(item)
        else:
            right.append(item)
    return left + list(reversed(right))


def render_evidence_xml_block(items: list[EvidenceItem], *, edges_first: bool = True) -> str:
    """Wrap ordered evidence blocks in explicit `<evidence>` XML tags to mitigate drift and injection."""
    ordered = reorder_evidence_edges_first(items) if edges_first else list(items)
    n = len(ordered)
    lines = ["<evidence_bundle strategy=\"edges_first_xml\">" if edges_first else "<evidence_bundle strategy=\"raw\">"]
    for idx, item in enumerate(ordered):
        if idx == 0:
            slot = "start_edge"
        elif idx == n - 1:
            slot = "end_edge"
        else:
            slot = "middle_zone"
        lines.append(
            f'  <evidence id="{item.evidence_id}" salience="{item.salience_score:.2f}" '
            f'slot="{slot}" source="{item.source_title}">\n'
            f"    {item.content}\n"
            "  </evidence>"
        )
    lines.append("</evidence_bundle>")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pillar 3: Anthropic Contextual Retrieval Chunk-Header Synthesis (Dual-Mode)
# ---------------------------------------------------------------------------


class ContextualChunkHeader(BaseModel):
    """Strict schema for synthesized document-level contextual headers prepended before indexing."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(..., min_length=1)
    doc_title: str = Field(..., min_length=1)
    section_label: str = Field(..., min_length=1)
    contextual_prefix: str = Field(..., min_length=10)


class ContextualizedChunk(BaseModel):
    """A corpus chunk before and after Anthropic Contextual Retrieval header synthesis."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    doc_title: str
    bare_text: str
    contextual_prefix: str
    provider_used: ProviderName
    mode: RuntimeMode
    cached_input_tokens: int = Field(default=0, ge=0)

    @computed_field
    @property
    def contextualized_text(self) -> str:
        return f"{self.contextual_prefix}\n{self.bare_text}"


class ContextualRetrievalBenchmark(BaseModel):
    """Side-by-side Top-1 recall proof comparing bare chunks vs contextualized chunks."""

    model_config = ConfigDict(extra="forbid")

    total_queries: int = Field(..., ge=1)
    bare_top1_hits: int = Field(..., ge=0)
    contextual_top1_hits: int = Field(..., ge=0)
    bare_top1_recall: float = Field(..., ge=0.0, le=1.0)
    contextual_top1_recall: float = Field(..., ge=0.0, le=1.0)
    recall_lift: float
    per_query_results: list[dict[str, Any]]


def _mount_vcr_router(fixture: dict[str, Any]) -> respx.MockRouter:
    """Create an isolated `respx.MockRouter` serving recorded Anthropic & OpenAI VCR payloads."""
    router = respx.MockRouter(assert_all_called=False)
    cassette = fixture["vcr_cassette"]
    ant_headers: dict[str, Any] = cassette["anthropic_contextual_headers"]
    oai_headers: dict[str, Any] = cassette["openai_contextual_headers"]
    compaction_payload: dict[str, Any] = cassette["compaction_summary"]

    def _anthropic_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        cid = str(body.get("metadata", {}).get("chunk_id", ""))
        if cid in ant_headers:
            return httpx.Response(200, json=ant_headers[cid])
        # Fallback synthesis from corpus fixture for remaining chunks
        for doc in fixture["corpus_documents"]:
            for ch in doc["chunks"]:
                if ch["chunk_id"] == cid:
                    payload_json = json.dumps(
                        {
                            "chunk_id": cid,
                            "doc_title": doc["doc_title"],
                            "section_label": doc["domain"],
                            "contextual_prefix": ch["contextual_header"],
                        },
                        ensure_ascii=False,
                    )
                    return httpx.Response(
                        200,
                        json={
                            "id": f"msg_sdc_11b_{cid.lower()}",
                            "type": "message",
                            "role": "assistant",
                            "model": "claude-3-5-haiku-20241022",
                            "content": [{"type": "text", "text": payload_json}],
                            "usage": {
                                "input_tokens": 115,
                                "cache_creation_input_tokens": 0,
                                "cache_read_input_tokens": 2400,
                                "output_tokens": 60,
                            },
                        },
                    )
        return httpx.Response(404, json={"error": f"Unknown cassette chunk_id={cid}"})

    def _openai_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        meta = body.get("metadata", {})
        if meta.get("task") == "compaction":
            return httpx.Response(200, json=compaction_payload)
        cid = str(meta.get("chunk_id", "SEC-01-C1"))
        if cid in oai_headers:
            return httpx.Response(200, json=oai_headers[cid])
        for doc in fixture["corpus_documents"]:
            for ch in doc["chunks"]:
                if ch["chunk_id"] == cid:
                    payload_json = json.dumps(
                        {
                            "chunk_id": cid,
                            "doc_title": doc["doc_title"],
                            "section_label": doc["domain"],
                            "contextual_prefix": ch["contextual_header"],
                        },
                        ensure_ascii=False,
                    )
                    return httpx.Response(
                        200,
                        json={
                            "id": f"resp_sdc_11b_{cid.lower()}",
                            "model": "gpt-4.1-mini",
                            "output_text": payload_json,
                            "usage": {
                                "input_tokens": 2500,
                                "input_tokens_details": {"cached_tokens": 2400},
                                "output_tokens": 60,
                            },
                        },
                    )
        return httpx.Response(404, json={"error": f"Unknown cassette request meta={meta}"})

    router.post(ANTHROPIC_MESSAGES_URL).mock(side_effect=_anthropic_handler)
    router.post(OPENAI_RESPONSES_URL).mock(side_effect=_openai_handler)
    return router


class ContextualHeaderSynthesizer:
    """Synthesizes concise contextual headers for bare chunks via Live API or `respx` VCR cassette."""

    def __init__(
        self,
        *,
        provider: ProviderName = "anthropic",
        force_offline: bool = False,
        fixture_path: Path | None = None,
    ) -> None:
        self.provider = provider
        self._fixture = load_station_fixture(fixture_path)
        env_var = "ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY"
        self._api_key = None if force_offline else resolve_api_key(env_var)
        self.mode: RuntimeMode = "LIVE_API" if self._api_key else "OFFLINE_VCR_CASSETTE"

    def synthesize_header(
        self,
        *,
        doc_id: str,
        doc_title: str,
        full_document_text: str,
        chunk_id: str,
        bare_text: str,
    ) -> ContextualizedChunk:
        """Call Anthropic `/v1/messages` or OpenAI `/v1/responses` (with prompt caching) for one chunk."""
        strict_schema = enforce_openai_strict_schema(ContextualChunkHeader.model_json_schema())
        if self.provider == "anthropic":
            url = ANTHROPIC_MESSAGES_URL
            headers = {
                "x-api-key": self._api_key or "offline-vcr-key",
                "anthropic-version": ANTHROPIC_API_VERSION,
                "content-type": "application/json",
            }
            payload: dict[str, Any] = {
                "model": "claude-3-5-haiku-20241022",
                "max_tokens": 256,
                "system": [
                    {
                        "type": "text",
                        "text": (
                            "Generate a concise bilingual contextual prefix situating the chunk inside its "
                            "parent document. Return strictly valid JSON matching ContextualChunkHeader."
                        ),
                    },
                    {
                        "type": "text",
                        "text": f"<document title=\"{doc_title}\">\n{full_document_text}\n</document>",
                        "cache_control": {"type": "ephemeral"},
                    },
                ],
                "messages": [
                    {
                        "role": "user",
                        "content": f"<chunk id=\"{chunk_id}\">{bare_text}</chunk>",
                    }
                ],
                "metadata": {"chunk_id": chunk_id},
            }
        else:
            url = OPENAI_RESPONSES_URL
            headers = {
                "Authorization": f"Bearer {self._api_key or 'offline-vcr-key'}",
                "content-type": "application/json",
            }
            payload = {
                "model": "gpt-4.1-mini",
                "input": [
                    {
                        "role": "system",
                        "content": (
                            f"Parent Document ({doc_title}):\n{full_document_text}\n\n"
                            "Return a concise contextual prefix situating the chunk."
                        ),
                    },
                    {"role": "user", "content": f"Chunk {chunk_id}: {bare_text}"},
                ],
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "ContextualChunkHeader",
                        "strict": True,
                        "schema": strict_schema,
                    }
                },
                "metadata": {"task": "contextual_header", "chunk_id": chunk_id},
            }

        if self.mode == "OFFLINE_VCR_CASSETTE":
            vcr_router = _mount_vcr_router(self._fixture)
            with vcr_router, httpx.Client(timeout=10.0) as client:
                resp = client.post(url, headers=headers, json=payload)
        else:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(url, headers=headers, json=payload)

        resp.raise_for_status()
        data = resp.json()

        if self.provider == "anthropic":
            raw_text = data["content"][0]["text"]
            cached_toks = int(data.get("usage", {}).get("cache_read_input_tokens", 0))
        else:
            raw_text = data["output_text"]
            cached_toks = int(data.get("usage", {}).get("input_tokens_details", {}).get("cached_tokens", 0))

        parsed = ContextualChunkHeader.model_validate_json(raw_text)
        return ContextualizedChunk(
            chunk_id=parsed.chunk_id,
            doc_id=doc_id,
            doc_title=doc_title,
            bare_text=bare_text,
            contextual_prefix=parsed.contextual_prefix,
            provider_used=self.provider,
            mode=self.mode,
            cached_input_tokens=cached_toks,
        )


def _tfidf_cosine_top1(query: str, corpus_texts: list[tuple[str, str]]) -> tuple[str, float]:
    """Deterministic `numpy` TF-IDF cosine scorer over bilingual normalized tokens."""
    docs_tokens = [tokenize_bilingual(txt) for _, txt in corpus_texts]
    q_tokens = tokenize_bilingual(query)
    vocab = sorted({tok for toks in docs_tokens for tok in toks} | set(q_tokens))
    tok_to_idx = {tok: i for i, tok in enumerate(vocab)}
    n_docs = len(docs_tokens)
    df = np.zeros(len(vocab), dtype=np.float64)
    for toks in docs_tokens:
        for tok in set(toks):
            df[tok_to_idx[tok]] += 1.0
    idf = np.log((n_docs + 1.0) / (df + 1.0)) + 1.0

    def _to_vec(toks: list[str]) -> np.ndarray:
        vec = np.zeros(len(vocab), dtype=np.float64)
        for tok in toks:
            vec[tok_to_idx[tok]] += 1.0
        vec *= idf
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0.0 else vec

    q_vec = _to_vec(q_tokens)
    doc_matrix = np.vstack([_to_vec(toks) for toks in docs_tokens])
    scores = doc_matrix @ q_vec
    best_idx = int(np.argmax(scores))
    return corpus_texts[best_idx][0], round(float(scores[best_idx]), 4)


def benchmark_contextual_retrieval(
    chunks: list[ContextualizedChunk],
    eval_queries: list[dict[str, str]],
) -> ContextualRetrievalBenchmark:
    """Prove Top-1 retrieval recall uplift of Contextualized chunks over Bare chunks."""
    bare_index = [(c.chunk_id, c.bare_text) for c in chunks]
    ctx_index = [(c.chunk_id, c.contextualized_text) for c in chunks]

    bare_hits = 0
    ctx_hits = 0
    details: list[dict[str, Any]] = []
    for item in eval_queries:
        q = item["query"]
        expected = item["expected_chunk_id"]
        bare_top1, bare_score = _tfidf_cosine_top1(q, bare_index)
        ctx_top1, ctx_score = _tfidf_cosine_top1(q, ctx_index)
        b_ok = bare_top1 == expected
        c_ok = ctx_top1 == expected
        bare_hits += int(b_ok)
        ctx_hits += int(c_ok)
        details.append(
            {
                "query": q,
                "expected": expected,
                "bare_top1": bare_top1,
                "bare_score": bare_score,
                "bare_hit": b_ok,
                "contextual_top1": ctx_top1,
                "contextual_score": ctx_score,
                "contextual_hit": c_ok,
            }
        )

    total = len(eval_queries)
    bare_rec = round(bare_hits / total, 4)
    ctx_rec = round(ctx_hits / total, 4)
    return ContextualRetrievalBenchmark(
        total_queries=total,
        bare_top1_hits=bare_hits,
        contextual_top1_hits=ctx_hits,
        bare_top1_recall=bare_rec,
        contextual_top1_recall=ctx_rec,
        recall_lift=round(ctx_rec - bare_rec, 4),
        per_query_results=details,
    )


# ---------------------------------------------------------------------------
# Pillar 4: Multi-Turn Context Compaction Preserving Frozen Cache Prefixes
# ---------------------------------------------------------------------------


class ConversationTurn(BaseModel):
    """Single user or assistant conversation message."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class FrozenSystemPrefix(BaseModel):
    """Immutable cacheable prompt prefix (system prompt + sorted tools + static docs)."""

    model_config = ConfigDict(extra="forbid")

    system_prompt: str = Field(..., min_length=1)
    static_context: str = Field(default="")
    canonical_prefix_text: str = Field(..., min_length=1)
    prefix_sha256: str = Field(..., min_length=64, max_length=64)
    prefix_tokens: int = Field(..., ge=1)


class CompactedHistory(BaseModel):
    """Structured summary of compacted earlier turns — strictly schema-validated."""

    model_config = ConfigDict(extra="forbid")

    compacted_turn_count: int = Field(..., ge=1)
    key_decisions: list[str] = Field(..., min_length=1)
    open_questions: list[str] = Field(default_factory=list)
    pinned_entities: list[str] = Field(default_factory=list)


class CompactionResult(BaseModel):
    """Result of compacting conversation history without mutating the frozen cache prefix."""

    model_config = ConfigDict(extra="forbid")

    prefix_sha256_before: str = Field(..., min_length=64, max_length=64)
    prefix_sha256_after: str = Field(..., min_length=64, max_length=64)
    prefix_preserved: bool
    compacted_history: CompactedHistory
    retained_recent_turns: list[ConversationTurn]
    tokens_before: int = Field(..., ge=1)
    tokens_after: int = Field(..., ge=1)
    tokens_saved: int
    savings_pct: float
    mode: RuntimeMode

    @model_validator(mode="after")
    def _enforce_prefix_invariance(self) -> CompactionResult:
        if self.prefix_sha256_before != self.prefix_sha256_after or not self.prefix_preserved:
            raise ValueError("Frozen cache prefix hash MUST remain identical across compaction!")
        return self


def build_frozen_prefix(system_prompt: str, static_context: str = "") -> FrozenSystemPrefix:
    """Build a canonical frozen prefix block and compute its SHA-256 fingerprint and token count."""
    sections = [f"[SYSTEM]\n{system_prompt.strip()}"]
    if static_context.strip():
        sections.append(f"[STATIC_CONTEXT]\n{static_context.strip()}")
    canonical = "\n\n".join(sections)
    sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return FrozenSystemPrefix(
        system_prompt=system_prompt.strip(),
        static_context=static_context.strip(),
        canonical_prefix_text=canonical,
        prefix_sha256=sha,
        prefix_tokens=max(1, count_tokens(canonical)),
    )


def compact_conversation_preserving_prefix(
    *,
    frozen_prefix: FrozenSystemPrefix,
    turns: list[ConversationTurn],
    keep_recent_turns: int = 2,
    force_offline: bool = False,
    fixture_path: Path | None = None,
) -> CompactionResult:
    """Compact older conversation turns into `CompactedHistory` while leaving `frozen_prefix` untouched."""
    if len(turns) <= keep_recent_turns:
        raise ValueError(
            f"Need more than keep_recent_turns ({keep_recent_turns}) turns to compact; got {len(turns)}."
        )

    older_turns = turns[:-keep_recent_turns]
    recent_turns = turns[-keep_recent_turns:]

    history_before_text = "\n".join(f"{t.role}: {t.content}" for t in turns)
    tokens_before = frozen_prefix.prefix_tokens + count_tokens(history_before_text)

    api_key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
    mode: RuntimeMode = "LIVE_API" if api_key else "OFFLINE_VCR_CASSETTE"
    strict_schema = enforce_openai_strict_schema(CompactedHistory.model_json_schema())

    request_payload = {
        "model": "gpt-4.1-mini",
        "input": [
            {
                "role": "system",
                "content": (
                    "Summarize the older conversation turns into structured CompactedHistory JSON "
                    "preserving all decisions, open questions, and technical entities."
                ),
            },
            {
                "role": "user",
                "content": "\n".join(f"{t.role}: {t.content}" for t in older_turns),
            },
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "CompactedHistory",
                "strict": True,
                "schema": strict_schema,
            }
        },
        "metadata": {"task": "compaction"},
    }
    headers = {
        "Authorization": f"Bearer {api_key or 'offline-vcr-key'}",
        "content-type": "application/json",
    }

    if mode == "OFFLINE_VCR_CASSETTE":
        fixture = load_station_fixture(fixture_path)
        vcr_router = _mount_vcr_router(fixture)
        with vcr_router, httpx.Client(timeout=10.0) as client:
            resp = client.post(OPENAI_RESPONSES_URL, headers=headers, json=request_payload)
    else:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(OPENAI_RESPONSES_URL, headers=headers, json=request_payload)

    resp.raise_for_status()
    compacted = CompactedHistory.model_validate_json(resp.json()["output_text"])

    # Rebuild post-compaction prefix hash strictly from the untouched frozen_prefix
    recomputed_sha = hashlib.sha256(frozen_prefix.canonical_prefix_text.encode("utf-8")).hexdigest()

    compacted_block = f"<compacted_history>{compacted.model_dump_json()}</compacted_history>"
    recent_block = "\n".join(f"{t.role}: {t.content}" for t in recent_turns)
    tokens_after = frozen_prefix.prefix_tokens + count_tokens(f"{compacted_block}\n{recent_block}")
    tokens_saved = tokens_before - tokens_after
    savings_pct = round((tokens_saved / tokens_before) * 100.0, 2) if tokens_before > 0 else 0.0

    return CompactionResult(
        prefix_sha256_before=frozen_prefix.prefix_sha256,
        prefix_sha256_after=recomputed_sha,
        prefix_preserved=(frozen_prefix.prefix_sha256 == recomputed_sha),
        compacted_history=compacted,
        retained_recent_turns=recent_turns,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        tokens_saved=tokens_saved,
        savings_pct=savings_pct,
        mode=mode,
    )


# ---------------------------------------------------------------------------
# CLI End-to-End Demo Runner
# ---------------------------------------------------------------------------


def main() -> int:
    """Run all 4 Context Engineering pillars end-to-end in offline VCR or Live API mode."""
    print(build_runtime_mode_banner(force_offline=True))
    fixture = load_station_fixture()

    # Pillar 1: Break-Even Calculator
    corpus_toks = measure_corpus_tokens(fixture["corpus_documents"])
    scenario = BreakEvenScenario(
        corpus_tokens=60_000,
        queries_per_hour=120.0,
        doc_updates_per_hour=0.25,
        provider_profile=DEFAULT_PROVIDER_PROFILES[("anthropic", "5m")],
    )
    analysis = analyze_long_context_vs_rag(scenario)
    print(
        f"\n[Pillar 1] Fixture sample tokens={corpus_toks} | Scenario 60K @ 120 QPH -> "
        f"LC=${analysis.long_context_monthly_usd:.2f}/mo vs RAG=${analysis.rag_monthly_usd:.2f}/mo "
        f"(Recommended: {analysis.recommended_architecture}, Crossover Corpus~{analysis.crossover_corpus_tokens} tok)"
    )

    # Pillar 2: Lost-in-the-Middle Evaluator + Edges-First XML
    pos_cases = [NeedleEvalCase.model_validate(c) for c in fixture["positional_eval_cases"]]
    pos_summary = evaluate_lost_in_the_middle(pos_cases)
    print(
        f"[Pillar 2] Unmitigated Recall -> start={pos_summary.start_recall_unmitigated:.2f}, "
        f"middle={pos_summary.middle_recall_unmitigated:.2f}, end={pos_summary.end_recall_unmitigated:.2f} | "
        f"Mitigated middle={pos_summary.middle_recall_mitigated:.2f} (+{pos_summary.mitigation_gain_middle:.2f})"
    )

    # Pillar 3: Contextual Retrieval Synthesis + Benchmark
    synth = ContextualHeaderSynthesizer(provider="anthropic", force_offline=True)
    ctx_chunks: list[ContextualizedChunk] = []
    for doc in fixture["corpus_documents"]:
        full_doc = "\n".join(c["bare_text"] for c in doc["chunks"])
        for ch in doc["chunks"]:
            ctx_chunks.append(
                synth.synthesize_header(
                    doc_id=doc["doc_id"],
                    doc_title=doc["doc_title"],
                    full_document_text=full_doc,
                    chunk_id=ch["chunk_id"],
                    bare_text=ch["bare_text"],
                )
            )
    bench = benchmark_contextual_retrieval(ctx_chunks, fixture["retrieval_eval_queries"])
    print(
        f"[Pillar 3] Contextual Retrieval Top-1 Recall: bare={bench.bare_top1_recall:.2f} -> "
        f"contextual={bench.contextual_top1_recall:.2f} (lift=+{bench.recall_lift:.2f})"
    )

    # Pillar 4: Multi-Turn Compaction Preserving Frozen Prefix
    frozen = build_frozen_prefix(
        system_prompt="You are an SDC enterprise architecture assistant. Follow PDPL strictly.",
        static_context="Policy reference: sa-central-1, AES-256, 30d key rotation, 14d idle revoke.",
    )
    sample_turns = [
        ConversationTurn(role="user", content="نريد مراجعة متطلبات إقامة البيانات وفق نظام PDPL لمشروعنا الجديد في الرياض مع توثيق كافة الضوابط."),
        ConversationTurn(role="assistant", content="يجب حفظ كافة البيانات الشخصية داخل منطقة sa-central-1 مع تفعيل تشفير AES-256 أثناء السكون ومنع النسخ العابر للحدود."),
        ConversationTurn(role="user", content="وما هي سياسة تدوير مفاتيح API وإلغاء المفاتيح غير المستخدمة في بيئة الإنتاج؟"),
        ConversationTurn(role="assistant", content="يلزم تدوير مفاتيح API كل 30 يوماً وتُلغى المفاتيح الخاملة تلقائياً بعد 14 يوماً من عدم الاستخدام."),
        ConversationTurn(role="user", content="هل نستخدم Long-Context مع Prompt Caching أم Chunked RAG لدليل سياسات حجمه 60 ألف رمز؟"),
        ConversationTurn(role="assistant", content="لدليل ثابت بحجم 60 ألف رمز وحركة استعلامات منتظمة، يحقق Long-Context + Prompt Caching كلفة أقل ويلغي أخطاء التقطيع."),
        ConversationTurn(role="user", content="ما هي نافذة TTL الأنسب لحركة المرور المسائية المنخفضة؟"),
        ConversationTurn(role="assistant", content="نختبر مقارنة 5m مقابل 1h بناءً على معدل الاستعلامات في الساعة وتكرار التحديثات."),
    ]
    comp = compact_conversation_preserving_prefix(
        frozen_prefix=frozen,
        turns=sample_turns,
        keep_recent_turns=2,
        force_offline=True,
    )
    print(
        f"[Pillar 4] Compaction: prefix_preserved={comp.prefix_preserved} "
        f"(sha={comp.prefix_sha256_after[:12]}...) | tokens {comp.tokens_before} -> {comp.tokens_after} "
        f"(saved={comp.tokens_saved}, {comp.savings_pct:.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
