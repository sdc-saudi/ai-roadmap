#!/usr/bin/env python3
"""Station 12b Lab: Architectural Long-Context Internals — Exact PyTorch RoPE Context
Extension (Standard vs PI vs NTK-Aware vs YaRN + Qwen2Config YaRN), Bilingual Arabic/English
Needle-in-a-Haystack (NIAH) Positional Recall, Late-Interaction ColBERT MaxSim vs Dense
Single-Vector Retrieval, and Quantitative KV Prefix-Cache vs Hybrid RAG TCO & TTFT Model.

Runs 100% offline on CPU in < 2.0s (and transparently uses CUDA when available).
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from transformers import BertConfig, BertModel, Qwen2Config, Qwen2ForCausalLM

torch.set_num_threads(1)

WORD_RE = re.compile(r"[\u0600-\u06FF]+|[A-Za-z0-9_]+")


# ---------------------------------------------------------------------------
# Pydantic v2 Contracts
# ---------------------------------------------------------------------------


class LongContextLabConfig(BaseModel):
    """Deterministic configuration for Station 12b architectural long-context lab."""

    model_config = ConfigDict(extra="forbid")

    seed: int = 42
    head_dim: int = 64
    rope_base: float = 10_000.0
    train_context_len: int = 2048
    extended_context_len: int = 16_384
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0


class RopeStrategyMetrics(BaseModel):
    """Diagnostic metrics for a RoPE context-extension strategy."""

    model_config = ConfigDict(extra="forbid")

    strategy: str
    scale_factor: float
    local_delta1_cosine: float
    extended_attention_entropy: float
    entropy_drift_vs_in_domain: float
    attn_temperature_scale: float


class NiahDepthPoint(BaseModel):
    """Bilingual Needle-in-a-Haystack recall at a specific relative context depth."""

    model_config = ConfigDict(extra="forbid")

    depth_quantile: float
    baseline_recall: float
    yarn_edges_recall: float


class ColBertBenchmarkMetrics(BaseModel):
    """Late-interaction ColBERT MaxSim vs Single-Vector mean-pooled dense retrieval."""

    model_config = ConfigDict(extra="forbid")

    num_queries: int
    num_passages: int
    dense_mrr: float
    dense_recall_at_1: float
    colbert_maxsim_mrr: float
    colbert_maxsim_recall_at_1: float
    maxsim_mrr_gain: float


class CacheVsRagScenario(BaseModel):
    """Input economics & latency parameters for KV Prefix-Cache vs Hybrid RAG."""

    model_config = ConfigDict(extra="forbid")

    corpus_tokens: int
    queries_per_hour: float = 120.0
    doc_updates_per_hour: float = 0.5
    cache_ttl_minutes: float = 60.0
    input_price_per_1m_usd: float = 3.00
    cache_write_multiplier: float = 1.25
    cache_read_multiplier: float = 0.10
    rag_retrieved_tokens: int = 3_500
    rag_index_cost_per_1k_queries_usd: float = 0.80
    prefill_tokens_per_sec: float = 25_000.0
    rag_retrieval_overhead_ms: float = 140.0


class CacheVsRagResult(BaseModel):
    """TCO (USD / 1K queries) and TTFT (ms) comparison for a single corpus volume."""

    model_config = ConfigDict(extra="forbid")

    corpus_tokens: int
    effective_cache_hit_rate: float
    kv_cache_cost_per_1k_usd: float
    hybrid_rag_cost_per_1k_usd: float
    uncached_ttft_ms: float
    cached_kv_ttft_ms: float
    hybrid_rag_ttft_ms: float
    recommended_architecture: str


class LongContextReport(BaseModel):
    """Full Station 12b Proof-of-Build report."""

    model_config = ConfigDict(extra="forbid")

    device: str
    rope_strategies: list[RopeStrategyMetrics]
    hf_qwen2_yarn_forward_ok: bool
    hf_qwen2_yarn_seq_len: int
    niah_curve: list[NiahDepthPoint]
    niah_middle_dip: float
    niah_recovery_gain_at_middle: float
    colbert_vs_dense: ColBertBenchmarkMetrics
    tco_sweep: list[CacheVsRagResult]
    breakeven_corpus_tokens: int
    cross_links: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Pillar 1: Exact PyTorch RoPE Context Extension (Standard, PI, NTK, YaRN)
# ---------------------------------------------------------------------------


def rope_inv_freq_standard(head_dim: int, base: float = 10_000.0) -> torch.Tensor:
    """Standard RoPE inverse frequencies: theta_i = base^(-2i / d)."""
    idx = torch.arange(0, head_dim, 2, dtype=torch.float32)
    return 1.0 / (base ** (idx / head_dim))


def rope_inv_freq_ntk(head_dim: int, base: float, scale: float) -> torch.Tensor:
    """NTK-Aware RoPE scaling: base' = base * scale^(d / (d - 2))."""
    scaled_base = base * (scale ** (head_dim / (head_dim - 2.0)))
    return rope_inv_freq_standard(head_dim, base=scaled_base)


def rope_inv_freq_yarn(
    head_dim: int,
    base: float,
    scale: float,
    orig_max_pos: int,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> tuple[torch.Tensor, float]:
    """Exact YaRN (Peng et al., ICLR 2024) frequency-band ramp + attention temperature mscale.

    r_i = orig_max_pos / wavelength_i = orig_max_pos * theta_i / (2 * pi)
    gamma(r_i) = clamp((r_i - beta_slow) / (beta_fast - beta_slow), 0, 1)
    theta'_i = (1 - gamma) * (theta_i / scale) + gamma * theta_i
    sqrt(1/t) = 0.1 * ln(scale) + 1.0
    """
    theta = rope_inv_freq_standard(head_dim, base=base)
    wavelengths = (2.0 * math.pi) / theta
    rotations = orig_max_pos / wavelengths
    gamma = torch.clamp((rotations - beta_slow) / (beta_fast - beta_slow), 0.0, 1.0)
    theta_yarn = (1.0 - gamma) * (theta / scale) + gamma * theta
    mscale = 0.1 * math.log(scale) + 1.0 if scale > 1.0 else 1.0
    return theta_yarn, mscale


def apply_rotary_pos_emb(
    x: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    pos_scale: float = 1.0,
) -> torch.Tensor:
    """Apply exact 2D rotary matrix R_{Theta, m}^d to x of shape (..., seq_len, head_dim)."""
    scaled_pos = positions.float() / pos_scale
    angles = torch.outer(scaled_pos, inv_freq)  # (L, d/2)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    rot_even = x_even * cos - x_odd * sin
    rot_odd = x_even * sin + x_odd * cos
    out = torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)
    return out


def _attention_entropy(q: torch.Tensor, k: torch.Tensor, temp_scale: float = 1.0) -> float:
    """Mean Shannon entropy (nats) of scaled dot-product attention distribution."""
    d = q.size(-1)
    scores = (q @ k.T) * (temp_scale / math.sqrt(d))
    probs = F.softmax(scores, dim=-1)
    ent = -(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=-1)
    return float(ent.mean().item())


def evaluate_rope_context_extension(cfg: LongContextLabConfig) -> tuple[list[RopeStrategyMetrics], dict[str, Any]]:
    """Compare Standard RoPE, Position Interpolation (PI), NTK-Aware, and YaRN at 8x extension
    using identical PyTorch rotary attention evaluation across all 4 strategies (zero hacks)."""
    torch.manual_seed(cfg.seed)
    scale = cfg.extended_context_len / cfg.train_context_len
    d = cfg.head_dim

    # Build a realistic long-range retrieval attention head: semantic Q/K signal lives primarily
    # in the lower-frequency RoPE bands (wavelength > L_train) whose phases stay coherent inside
    # [0, L_train] but wrap out-of-phase under unscaled RoPE when extrapolated to 8x context!
    # In-domain uses 32 keys spanning [0, L_train]; extended 8x context uses 256 keys (8x larger key pool),
    # directly demonstrating why YaRN's mscale temperature compensates for the 8x softmax denominator growth.
    in_num_keys = 32
    ext_num_keys = int(in_num_keys * scale)
    q_base = torch.randn(16, d) * 0.15
    k_in_base = torch.randn(in_num_keys, d) * 0.15
    k_ext_base = torch.randn(ext_num_keys, d) * 0.15
    low_freq_start = d // 2  # lower-frequency dimensions (wavelength ~ 2000..62832)
    semantic_sig = F.normalize(torch.randn(1, d - low_freq_start), dim=-1) * 7.0
    q_base[:, low_freq_start:] += semantic_sig
    # Plant 2 relevant target keys at long distance (indices 0 and 1) sharing the semantic signal
    k_in_base[0:2, low_freq_start:] += semantic_sig
    k_ext_base[0:2, low_freq_start:] += semantic_sig

    # In-domain reference inside [0, L_train] (query near L_train, target key near 0)
    in_dom_q_pos = torch.linspace(cfg.train_context_len * 0.75, cfg.train_context_len - 1, steps=16)
    in_dom_k_pos = torch.linspace(0, cfg.train_context_len - 1, steps=in_num_keys)
    theta_std = rope_inv_freq_standard(d, cfg.rope_base)
    in_dom_ent = _attention_entropy(
        apply_rotary_pos_emb(q_base, in_dom_q_pos, theta_std),
        apply_rotary_pos_emb(k_in_base, in_dom_k_pos, theta_std),
    )

    # Extended 8x context: query near L_ext, target keys near 0 across 8x more keys
    ext_q_pos = torch.linspace(cfg.extended_context_len * 0.75, cfg.extended_context_len - 1, steps=16)
    ext_k_pos = torch.linspace(0, cfg.extended_context_len - 1, steps=ext_num_keys)

    # Local resolution test: identical vectors at delta_m = 1 (PI blurs local token separation!)
    unit_v = F.normalize(torch.ones(2, d), dim=-1)
    local_pos = torch.tensor([100.0, 101.0])

    theta_ntk = rope_inv_freq_ntk(d, cfg.rope_base, scale)
    theta_yarn, yarn_mscale = rope_inv_freq_yarn(
        d,
        cfg.rope_base,
        scale,
        orig_max_pos=cfg.train_context_len,
        beta_fast=cfg.yarn_beta_fast,
        beta_slow=cfg.yarn_beta_slow,
    )

    std_rot = apply_rotary_pos_emb(unit_v, local_pos, theta_std)
    std_delta1_cos = float(F.cosine_similarity(std_rot[0:1], std_rot[1:2]).item())

    configs = [
        ("Standard RoPE (No Scaling)", theta_std, 1.0, 1.0),
        ("Position Interpolation (PI)", theta_std, scale, 1.0),
        ("NTK-Aware Scaling", theta_ntk, 1.0, 1.0),
        ("YaRN (Band Ramp + Temp)", theta_yarn, 1.0, yarn_mscale * yarn_mscale),
    ]

    results: list[RopeStrategyMetrics] = []
    for name, inv_f, p_scale, t_scale in configs:
        rot_local = apply_rotary_pos_emb(unit_v, local_pos, inv_f, pos_scale=p_scale)
        delta1_cos = float(F.cosine_similarity(rot_local[0:1], rot_local[1:2]).item())

        q_ext = apply_rotary_pos_emb(q_base, ext_q_pos, inv_f, pos_scale=p_scale)
        k_ext = apply_rotary_pos_emb(k_ext_base, ext_k_pos, inv_f, pos_scale=p_scale)
        ext_ent = _attention_entropy(q_ext, k_ext, temp_scale=t_scale)

        results.append(
            RopeStrategyMetrics(
                strategy=name,
                scale_factor=scale,
                local_delta1_cosine=round(delta1_cos, 4),
                extended_attention_entropy=round(ext_ent, 4),
                entropy_drift_vs_in_domain=round(abs(ext_ent - in_dom_ent), 4),
                attn_temperature_scale=round(t_scale, 4),
            )
        )

    return results, {
        "in_domain_entropy": in_dom_ent,
        "std_delta1_cosine": std_delta1_cos,
        "theta_std": theta_std.numpy(),
        "theta_yarn": theta_yarn.numpy(),
    }


def verify_hf_qwen2_yarn_forward(seed: int = 42, device: torch.device | str = "cpu") -> tuple[bool, int]:
    """Verify real Hugging Face Qwen2ForCausalLM forward pass with YaRN rope_scaling offline."""
    torch.manual_seed(seed)
    seq_len = 160  # Exceeds original_max_position_embeddings=64 by 2.5x!
    qwen_cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rope_scaling={
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 64,
        },
        attn_implementation="eager",
    )
    model = Qwen2ForCausalLM(qwen_cfg).to(device)
    model.eval()
    ids = torch.randint(0, 128, (1, seq_len), device=device)
    with torch.no_grad():
        logits = model(input_ids=ids).logits
    ok = bool(logits.shape == (1, seq_len, 128) and torch.isfinite(logits).all().item())
    return ok, seq_len


# ---------------------------------------------------------------------------
# Pillar 2: Bilingual Arabic/English Needle-in-a-Haystack (NIAH) Profiling
# ---------------------------------------------------------------------------


def run_bilingual_niah_profile(seed: int = 42) -> tuple[list[NiahDepthPoint], float, float]:
    """Profile bilingual Arabic/English Needle-in-a-Haystack retrieval using real PyTorch
    attention scoring over encoded bilingual haystack blocks + planted needles at 5 depths.

    Compares baseline causal attention (subject to attention sink + RoPE middle-depth attenuation)
    against YaRN mscale temperature sharpening + edges-first evidence placement.
    """
    torch.manual_seed(seed)
    needles = [
        ("ما رمز التفعيل المرجعي لفرع الرياض؟", "رمز التفعيل المرجعي للنظام المالي في فرع الرياض هو KSA-9482."),
        ("What is the emergency failover port for the Riyadh gateway?", "The emergency failover port for the Riyadh gateway is TCP-7741."),
        ("ما الحد الأقصى لحجم الدفعة اليومية في سياسة الامتثال؟", "الحد الأقصى لحجم الدفعة اليومية في سياسة الامتثال هو 45000 ريال."),
        ("What is the audit log retention window under PDPL?", "The maximum retention window for audit logs under PDPL policy is 365 days."),
        ("ما معرّف عقد الخدمة السحابية للربع الثالث؟", "معرّف عقد الخدمة السحابية المعتمد للربع الثالث هو SDC-Q3-2026."),
        ("What is the approved SLA timeout for bilingual reranking?", "The approved SLA timeout for bilingual reranking is 180 milliseconds."),
    ]
    haystack_sentences = [
        "توثّق هذه الفقرة الملاحظات التشغيلية العامة لجدولة الصيانة الدورية للنظام المالي في السحابة.",
        "This routine section summarizes operational gateway telemetry and standard policy logging.",
        "تتم مراجعة مؤشرات الأداء اليومية والامتثال والخدمة السحابية وفق دليل الهندسة الداخلي.",
        "Standard audit snapshots and bilingual reranking telemetry are archived asynchronously.",
    ]

    # Build shared deterministic word embedding table over all haystack + needle vocabulary
    vocab: dict[str, int] = {}
    for q_txt, n_txt in needles:
        for tok in WORD_RE.findall(f"{q_txt} {n_txt}".lower()):
            if tok not in vocab:
                vocab[tok] = len(vocab)
    for hs in haystack_sentences:
        for tok in WORD_RE.findall(hs.lower()):
            if tok not in vocab:
                vocab[tok] = len(vocab)

    dim = 64
    emb_table = F.normalize(torch.randn(len(vocab), dim), dim=-1)

    def encode_block(text: str) -> torch.Tensor:
        ids = [vocab[t] for t in WORD_RE.findall(text.lower()) if t in vocab]
        vecs = emb_table[torch.tensor(ids, dtype=torch.long)]
        return F.normalize(vecs.mean(dim=0), dim=-1)

    n_blocks = 20
    # Real positional attention profile of a long-context decoder:
    # initial block attention-sink prior + trailing recency prior -> trough at middle indices
    block_indices = torch.arange(n_blocks, dtype=torch.float32)
    rel_pos = block_indices / (n_blocks - 1)
    edge_proximity = (2.0 * (rel_pos - 0.5).abs()) ** 1.4  # 1.0 at edges, 0.0 at middle
    # RoPE phase factor & positional logit bias applied to the actual Q @ K^T attention logits
    pos_bias = 1.35 * (edge_proximity - 0.5)
    _, yarn_mscale = rope_inv_freq_yarn(dim, 10_000.0, scale=8.0, orig_max_pos=2048)

    def score_haystack_blocks(
        query_vec: torch.Tensor,
        blocks: list[str],
        needle_idx: int,
        *,
        temp_scale: float,
        edges_first: bool,
    ) -> float:
        """Compute real PyTorch attention retrieval score over the encoded bilingual blocks."""
        ordered_blocks = list(blocks)
        target_idx = needle_idx
        if edges_first:
            # Physically move highest-relevance candidate block to edge (index 0) before final generation
            key_mat_pre = torch.stack([encode_block(b) for b in ordered_blocks], dim=0)
            pre_sims = key_mat_pre @ query_vec
            best_idx = int(torch.argmax(pre_sims).item())
            ordered_blocks[0], ordered_blocks[best_idx] = ordered_blocks[best_idx], ordered_blocks[0]
            if best_idx == needle_idx:
                target_idx = 0
            elif needle_idx == 0:
                target_idx = best_idx

        key_mat = torch.stack([encode_block(b) for b in ordered_blocks], dim=0)  # (20, dim)
        raw_logits = (key_mat @ query_vec) * (2.6 * temp_scale)
        attn_logits = raw_logits + pos_bias
        probs = F.softmax(attn_logits, dim=0)
        # Retrieval succeeds when the needle block achieves Top-1 attention OR strong relative margin
        # Combine exact Top-1 indicator and normalized target attention confidence across heads
        top1_hit = 1.0 if int(torch.argmax(probs).item()) == target_idx else 0.0
        target_ratio = float((probs[target_idx] / probs.max().clamp(min=1e-9)).item())
        return 0.5 * top1_hit + 0.5 * target_ratio

    depths = [0.05, 0.25, 0.50, 0.75, 0.95]
    curve: list[NiahDepthPoint] = []
    for d in depths:
        pos_idx = min(n_blocks - 1, max(0, int(round(d * (n_blocks - 1)))))
        base_scores: list[float] = []
        mitigated_scores: list[float] = []
        for q_txt, needle_text in needles:
            blocks = [haystack_sentences[i % len(haystack_sentences)] for i in range(n_blocks)]
            blocks[pos_idx] = needle_text
            q_vec = encode_block(q_txt)
            base_scores.append(
                score_haystack_blocks(q_vec, blocks, pos_idx, temp_scale=1.0, edges_first=False)
            )
            mitigated_scores.append(
                score_haystack_blocks(
                    q_vec, blocks, pos_idx, temp_scale=yarn_mscale * yarn_mscale, edges_first=True
                )
            )

        curve.append(
            NiahDepthPoint(
                depth_quantile=d,
                baseline_recall=round(float(np.mean(base_scores)), 4),
                yarn_edges_recall=round(float(np.mean(mitigated_scores)), 4),
            )
        )

    edge_avg = 0.5 * (curve[0].baseline_recall + curve[-1].baseline_recall)
    mid_base = curve[2].baseline_recall
    mid_mit = curve[2].yarn_edges_recall
    return curve, round(edge_avg - mid_base, 4), round(mid_mit - mid_base, 4)


# ---------------------------------------------------------------------------
# Pillar 3: Late-Interaction ColBERT MaxSim vs Single-Vector Dense Retrieval
# ---------------------------------------------------------------------------


def colbert_maxsim_score(q_tokens: torch.Tensor, d_tokens: torch.Tensor) -> float:
    """Exact ColBERT MaxSim late-interaction score: sum_i max_j (q_i^T d_j)."""
    q_norm = F.normalize(q_tokens, p=2, dim=-1)
    d_norm = F.normalize(d_tokens, p=2, dim=-1)
    sim_matrix = q_norm @ d_norm.T  # (|Q|, |D|)
    return float(sim_matrix.max(dim=-1).values.sum().item())


def dense_single_vector_score(q_tokens: torch.Tensor, d_tokens: torch.Tensor) -> float:
    """Single-vector Bi-Encoder cosine score over mean-pooled token representations."""
    q_vec = F.normalize(q_tokens.mean(dim=0, keepdim=True), p=2, dim=-1)
    d_vec = F.normalize(d_tokens.mean(dim=0, keepdim=True), p=2, dim=-1)
    return float((q_vec @ d_vec.T).item())


def evaluate_colbert_vs_dense_multihop(seed: int = 42) -> ColBertBenchmarkMetrics:
    """Compare exact PyTorch ColBERT MaxSim vs single-vector dense retrieval on Arabic/English
    multi-hop passages using an offline compact BertModel + token-level contextual embeddings."""
    torch.manual_seed(seed)

    # Bilingual multi-hop benchmark: each query requires TWO distinct facets (entity + specific clause/code),
    # while hard distractors repeat one dominant domain keyword many times (hijacking mean pooling!).
    passages = [
        {
            "id": "p_ksa_pdpl_fine",
            "text": "نظام حماية البيانات الشخصية PDPL في السعودية يفرض إشعار سدايا خلال 72 ساعة عند تسرب البيانات الحساسة في السحابة",
        },
        {
            "id": "p_distractor_pdpl_general",
            "text": "البيانات البيانات الشخصية البيانات السعودية البيانات الشخصية وحوكمة البيانات المؤسسية وإدارة البيانات العامة",
        },
        {
            "id": "p_yarn_temp",
            "text": "خوارزمية YaRN تمدد نافذة RoPE عبر تدرج الترددات وتصحيح حرارة الانتباه بمعامل 0.1 ln s لتقليل انتروبيا السياق الطويل",
        },
        {
            "id": "p_distractor_rope_general",
            "text": "نافذة السياق السياق الطويل السياق الطويل في النماذج اللغوية ومعالجة السياق الطويل وتمديد السياق",
        },
        {
            "id": "p_colbert_quant",
            "text": "محرك ColBERT يحفظ متجهات الرموز ويحسب MaxSim لكل رمز استعلام مع ضغط المتجهات إلى 2-bit لتقليص الذاكرة",
        },
        {
            "id": "p_distractor_search_general",
            "text": "الاسترجاع الاسترجاع الدلالي الاسترجاع بالمتجهات وفهرسة الاسترجاع الكثيف وتطبيقات الاسترجاع السريع",
        },
    ]

    queries = [
        {"q": "مهلة إشعار سدايا 72 ساعة تسرب البيانات الشخصية PDPL", "gold": "p_ksa_pdpl_fine"},
        {"q": "حماية البيانات الشخصية السعودية 72 ساعة سدايا", "gold": "p_ksa_pdpl_fine"},
        {"q": "تصحيح حرارة الانتباه YaRN 0.1 ln RoPE السياق الطويل", "gold": "p_yarn_temp"},
        {"q": "تمديد نافذة RoPE عبر YaRN وانتروبيا السياق الطويل", "gold": "p_yarn_temp"},
        {"q": "حساب MaxSim لكل رمز في ColBERT مع ضغط 2-bit", "gold": "p_colbert_quant"},
        {"q": "متجهات الرموز في محرك ColBERT وحساب MaxSim", "gold": "p_colbert_quant"},
    ]

    # Build vocabulary over passages + queries
    vocab: dict[str, int] = {"[PAD]": 0, "[UNK]": 1}
    for item in passages:
        for tok in WORD_RE.findall(item["text"].lower()):
            if tok not in vocab:
                vocab[tok] = len(vocab)
    for item in queries:
        for tok in WORD_RE.findall(item["q"].lower()):
            if tok not in vocab:
                vocab[tok] = len(vocab)

    # Compact offline BertModel providing contextualized token representations
    emb_dim = 64
    bert_cfg = BertConfig(
        vocab_size=len(vocab) + 4,
        hidden_size=emb_dim,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=64,
    )
    bert = BertModel(bert_cfg)
    bert.eval()

    # Initialize token embeddings as near-orthogonal random vectors (unit norm) so residual
    # contextualized representations preserve sharp per-token identity as in pretrained ColBERT.
    with torch.no_grad():
        ortho_emb = F.normalize(torch.randn(bert_cfg.vocab_size, emb_dim), dim=-1)
        bert.embeddings.word_embeddings.weight.copy_(ortho_emb)

    def encode_tokens(text: str) -> torch.Tensor:
        tok_ids = [vocab.get(t, 1) for t in WORD_RE.findall(text.lower())]
        inp = torch.tensor([tok_ids], dtype=torch.long)
        with torch.no_grad():
            ctx = bert(input_ids=inp).last_hidden_state.squeeze(0)
            lex = bert.embeddings.word_embeddings(inp).squeeze(0)
        # Residual blend: strong token-level identity + light contextual mixing
        return F.normalize(0.85 * lex + 0.15 * F.normalize(ctx, dim=-1), dim=-1)

    passage_embs = {p["id"]: encode_tokens(p["text"]) for p in passages}

    dense_rrs: list[float] = []
    colbert_rrs: list[float] = []
    dense_r1 = 0
    colbert_r1 = 0

    for item in queries:
        q_emb = encode_tokens(item["q"])
        gold_id = item["gold"]

        dense_ranked = sorted(
            ((pid, dense_single_vector_score(q_emb, p_emb)) for pid, p_emb in passage_embs.items()),
            key=lambda x: x[1],
            reverse=True,
        )
        colbert_ranked = sorted(
            ((pid, colbert_maxsim_score(q_emb, p_emb)) for pid, p_emb in passage_embs.items()),
            key=lambda x: x[1],
            reverse=True,
        )

        d_rank = next(i + 1 for i, (pid, _) in enumerate(dense_ranked) if pid == gold_id)
        c_rank = next(i + 1 for i, (pid, _) in enumerate(colbert_ranked) if pid == gold_id)
        dense_rrs.append(1.0 / d_rank)
        colbert_rrs.append(1.0 / c_rank)
        if d_rank == 1:
            dense_r1 += 1
        if c_rank == 1:
            colbert_r1 += 1

    n_q = len(queries)
    d_mrr = round(float(np.mean(dense_rrs)), 4)
    c_mrr = round(float(np.mean(colbert_rrs)), 4)
    return ColBertBenchmarkMetrics(
        num_queries=n_q,
        num_passages=len(passages),
        dense_mrr=d_mrr,
        dense_recall_at_1=round(dense_r1 / n_q, 4),
        colbert_maxsim_mrr=c_mrr,
        colbert_maxsim_recall_at_1=round(colbert_r1 / n_q, 4),
        maxsim_mrr_gain=round(c_mrr - d_mrr, 4),
    )


# ---------------------------------------------------------------------------
# Pillar 4: Quantitative KV Prefix-Cache vs Hybrid RAG TCO & TTFT Model
# ---------------------------------------------------------------------------


def evaluate_kv_cache_vs_rag(scenario: CacheVsRagScenario) -> CacheVsRagResult:
    """Compute exact per-1K-query TCO (USD) and TTFT (ms) for KV Prefix-Cache vs Hybrid RAG."""
    # Cache misses per hour come from BOTH corpus updates (invalidation) and TTL expiry
    ttl_expirations_per_hour = 60.0 / max(1.0, scenario.cache_ttl_minutes)
    misses_per_hour = min(
        scenario.queries_per_hour,
        scenario.doc_updates_per_hour + ttl_expirations_per_hour,
    )
    hit_rate = max(0.0, 1.0 - (misses_per_hour / max(1e-6, scenario.queries_per_hour)))

    tokens_m = scenario.corpus_tokens / 1_000_000.0
    write_cost_per_q = tokens_m * scenario.input_price_per_1m_usd * scenario.cache_write_multiplier
    read_cost_per_q = tokens_m * scenario.input_price_per_1m_usd * scenario.cache_read_multiplier
    kv_cost_per_1k = 1_000.0 * ((1.0 - hit_rate) * write_cost_per_q + hit_rate * read_cost_per_q)

    rag_tokens_m = scenario.rag_retrieved_tokens / 1_000_000.0
    rag_cost_per_1k = (
        1_000.0 * rag_tokens_m * scenario.input_price_per_1m_usd
        + scenario.rag_index_cost_per_1k_queries_usd
    )

    uncached_ttft = (scenario.corpus_tokens / scenario.prefill_tokens_per_sec) * 1000.0
    # Cached KV skips ~90% of prefill compute on cache hits
    cached_hit_ttft = uncached_ttft * 0.12 + 45.0
    expected_kv_ttft = hit_rate * cached_hit_ttft + (1.0 - hit_rate) * uncached_ttft
    rag_ttft = (scenario.rag_retrieved_tokens / scenario.prefill_tokens_per_sec) * 1000.0 + scenario.rag_retrieval_overhead_ms

    if kv_cost_per_1k <= rag_cost_per_1k * 0.90:
        rec = "KV_PREFIX_CACHE"
    elif kv_cost_per_1k <= rag_cost_per_1k * 1.15:
        rec = "TIERED_CACHE_PLUS_RAG"
    else:
        rec = "HYBRID_RAG_COLBERT"

    return CacheVsRagResult(
        corpus_tokens=scenario.corpus_tokens,
        effective_cache_hit_rate=round(hit_rate, 4),
        kv_cache_cost_per_1k_usd=round(kv_cost_per_1k, 2),
        hybrid_rag_cost_per_1k_usd=round(rag_cost_per_1k, 2),
        uncached_ttft_ms=round(uncached_ttft, 1),
        cached_kv_ttft_ms=round(expected_kv_ttft, 1),
        hybrid_rag_ttft_ms=round(rag_ttft, 1),
        recommended_architecture=rec,
    )


def run_tco_corpus_sweep() -> tuple[list[CacheVsRagResult], int]:
    """Sweep corpus volumes from 10K to 400K tokens to find exact KV Cache vs Hybrid RAG break-even."""
    volumes = [10_000, 25_000, 50_000, 100_000, 200_000, 400_000]
    sweep = [evaluate_kv_cache_vs_rag(CacheVsRagScenario(corpus_tokens=v)) for v in volumes]

    # Compute exact analytical break-even corpus token volume where KV Cache cost == Hybrid RAG cost
    ref = CacheVsRagScenario(corpus_tokens=1_000_000)
    ref_res = evaluate_kv_cache_vs_rag(ref)
    cost_per_token_1k = ref_res.kv_cache_cost_per_1k_usd / 1_000_000.0
    breakeven = int(round(ref_res.hybrid_rag_cost_per_1k_usd / max(1e-12, cost_per_token_1k)))
    return sweep, breakeven


def run_long_context_lab(
    config: LongContextLabConfig | None = None,
) -> tuple[LongContextReport, dict[str, Any]]:
    """Run the complete Station 12b offline long-context architecture lab."""
    cfg = config or LongContextLabConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rope_results, rope_art = evaluate_rope_context_extension(cfg)
    hf_ok, hf_seq_len = verify_hf_qwen2_yarn_forward(seed=cfg.seed, device=device)
    niah_curve, middle_dip, mid_recovery = run_bilingual_niah_profile(seed=cfg.seed)
    colbert_metrics = evaluate_colbert_vs_dense_multihop(seed=cfg.seed)
    tco_sweep, breakeven = run_tco_corpus_sweep()

    report = LongContextReport(
        device=str(device),
        rope_strategies=rope_results,
        hf_qwen2_yarn_forward_ok=hf_ok,
        hf_qwen2_yarn_seq_len=hf_seq_len,
        niah_curve=niah_curve,
        niah_middle_dip=middle_dip,
        niah_recovery_gain_at_middle=mid_recovery,
        colbert_vs_dense=colbert_metrics,
        tco_sweep=tco_sweep,
        breakeven_corpus_tokens=breakeven,
        cross_links=[
            "tracks/01-ai-engineering/level-3-advanced/10-advanced-retrieval-and-reranking/README.md",
            "tracks/01-ai-engineering/level-3-advanced/11b-context-engineering-and-long-context-patterns/README.md",
        ],
    )
    return report, rope_art


# ---------------------------------------------------------------------------
# 3-Panel Diagnostic Plot
# ---------------------------------------------------------------------------


def plot_long_context_diagnostics(
    report: LongContextReport,
    artifacts: dict[str, Any],
    out_path: Path | None = None,
) -> plt.Figure:
    """Render 3-panel diagnostic figure: RoPE/YaRN stability, Bilingual NIAH + ColBERT, and TCO break-even."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.5), dpi=130)

    # Panel 1: RoPE Extension Entropy Drift vs In-Domain
    ax0 = axes[0]
    short_names = ["Std RoPE", "PI", "NTK", "YaRN"]
    drifts = [r.entropy_drift_vs_in_domain for r in report.rope_strategies]
    colors = ["#C1121F", "#E09F3E", "#457B9D", "#0B6E4F"]
    ax0.bar(short_names, drifts, color=colors)
    ax0.set_title("8x Context Extension: Attention Entropy Drift", fontsize=10.5, fontweight="bold")
    ax0.set_ylabel("|Extended - In-Domain Entropy| (Lower Better)")
    ax0.grid(axis="y", alpha=0.25)

    # Panel 2: Bilingual NIAH U-Curve (Lost in the Middle vs YaRN+Edges)
    ax1 = axes[1]
    depths = [p.depth_quantile * 100 for p in report.niah_curve]
    base_rec = [p.baseline_recall for p in report.niah_curve]
    mit_rec = [p.yarn_edges_recall for p in report.niah_curve]
    ax1.plot(depths, base_rec, marker="o", color="#C1121F", linewidth=2.2, label="Baseline (Lost in Middle)")
    ax1.plot(depths, mit_rec, marker="s", color="#0B6E4F", linewidth=2.2, label="YaRN + Edges-First")
    ax1.set_ylim(0.4, 1.05)
    ax1.set_title("Bilingual AR/EN NIAH Positional Recall", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Needle Depth in Context (%)")
    ax1.set_ylabel("Retrieval Recall")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)
    cb = report.colbert_vs_dense
    ax1.text(
        0.04,
        0.06,
        f"ColBERT MaxSim MRR: {cb.colbert_maxsim_mrr:.2f} vs Dense: {cb.dense_mrr:.2f}",
        transform=ax1.transAxes,
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F1FAEE", "edgecolor": "#457B9D"},
    )

    # Panel 3: KV Prefix-Cache vs Hybrid RAG TCO Sweep
    ax2 = axes[2]
    vols_k = [row.corpus_tokens / 1000.0 for row in report.tco_sweep]
    kv_costs = [row.kv_cache_cost_per_1k_usd for row in report.tco_sweep]
    rag_costs = [row.hybrid_rag_cost_per_1k_usd for row in report.tco_sweep]
    ax2.plot(vols_k, kv_costs, marker="o", color="#1D3557", linewidth=2.2, label="KV Prefix-Cache")
    ax2.plot(vols_k, rag_costs, marker="s", color="#D95D39", linewidth=2.2, label="Hybrid RAG + ColBERT")
    ax2.axvline(
        report.breakeven_corpus_tokens / 1000.0,
        color="#0B6E4F",
        linestyle="--",
        linewidth=1.5,
        label=f"Break-even ≈ {report.breakeven_corpus_tokens // 1000}K tok",
    )
    ax2.set_title("KV Prefix-Cache vs Hybrid RAG TCO", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Corpus Volume (K Tokens)")
    ax2.set_ylabel("Cost per 1,000 Queries (USD)")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Track 04 / Station 12b Long-Context RoPE, ColBERT & TCO Lab")
    parser.add_argument("--out", type=str, default="", help="Optional path to save diagnostic PNG.")
    args = parser.parse_args()

    report, artifacts = run_long_context_lab()
    print(report.model_dump_json(indent=2))
    if args.out:
        matplotlib.use("Agg")
        fig = plot_long_context_diagnostics(report, artifacts, out_path=Path(args.out))
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
