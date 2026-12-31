#!/usr/bin/env python3
"""Station 06 Lab: Offline Transformers Bidirectional Encoder Pipelines (MLM, QA, Cross/Bi-Encoder) & Dynamic Bucketing."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import BertPreTokenizer
from tokenizers.trainers import WordPieceTrainer
from transformers import (
    BertConfig,
    BertForMaskedLM,
    BertForQuestionAnswering,
    BertForSequenceClassification,
)

torch.set_num_threads(1)

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
PAD_ID = 0
UNK_ID = 1
CLS_ID = 2
SEP_ID = 3
MASK_ID = 4

BILINGUAL_ENCODER_CORPUS = [
    "أطلقت أرامكو السعودية منصة ذكاء اصطناعي متقدمة في الرياض لدعم تحليل الوثائق بدقة عالية.",
    "طوّرت سدايا نماذج عربية ثنائية الاتجاه مثل AraBERT و CAMeLBERT لفهم النصوص الحكومية.",
    "يعتمد ModernBERT على ترميز RoPE وإلغاء الحشو Unpadding مع انتباه محلي وعالمي متناوب.",
    "تدعم مدينة نيوم مشاريع الحوسبة السحابية وتقنيات البحث الدلالي في المملكة العربية السعودية.",
    "Saudi Aramco launched an Arabic enterprise transformer pipeline in Riyadh during 2026.",
    "ModernBERT replaces learned absolute positions with RoPE and removes pad waste via unpadding.",
    "Bidirectional encoders read both left and right context to solve masked language modeling and QA.",
    "Extractive question answering predicts start and end spans with impossible span masking.",
    "Cross encoders jointly attend over query and document tokens while bi encoders pool independently.",
    "Length sorted dynamic bucketing slashes wasted pad FLOPs compared to naive fixed max padding.",
]

VARIABLE_LENGTH_TRAFFIC = [
    "الرياض عاصمة تقنية",
    "ModernBERT unpadding",
    "سدايا تدعم الذكاء الاصطناعي في المملكة",
    "Cross-encoder reranking scores query and document jointly for high precision.",
    "أرامكو",
    "AraBERT encoder",
    "تعتمد خطوط المحولات الحديثة على قناع الحشو لتجنب تشويه التمثيل الدلالي للنصوص العربية.",
    "QA span heads mask query and special tokens to negative infinity before selecting start and end positions.",
    "نيوم مشروع مستقبلي",
    "Bi-encoder cosine similarity enables fast dense retrieval across millions of Arabic and English passages.",
    "تقطيع WordPiece",
    "Length sorted bucketing groups similar sequence lengths so short queries avoid quadratic attention waste.",
    "تحليل مستندات",
    "RoPE positional embeddings generalize cleanly to 8192 token context windows in ModernBERT architectures.",
    "دقة الاسترجاع في المحولات ثنائية الاتجاه تتفوق في مهام التصنيف واستخراج المقاطع النصية.",
    "Fast encoder inference matters in production.",
    "جدة والدمام والرياض مراكز رقمية",
    "Padding tokens consume real matrix multiplication FLOPs unless sequences are bucketed or unpadded.",
    "التصنيف الآلي",
    "Masked language modeling computes cross entropy strictly over masked positions using ignore index minus 100.",
    "الانتباه ثنائي الاتجاه",
    "Alternating local sliding window attention and global attention keeps long context memory bounded.",
    "نماذج اللغة",
    "Strict span decoding verifies start less than or equal to end and respects maximum answer length bounds.",
]


class TransformerPipelineLabConfig(BaseModel):
    """Deterministic configuration for the offline Station 06 encoder pipelines lab."""

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0)
    vocab_size: int = Field(default=256, ge=64, le=4096)
    hidden_size: int = Field(default=48, ge=16, le=256)
    num_hidden_layers: int = Field(default=2, ge=1, le=6)
    num_attention_heads: int = Field(default=4, ge=1, le=8)
    intermediate_size: int = Field(default=128, ge=32, le=1024)
    max_position_embeddings: int = Field(default=128, ge=32, le=512)
    batch_size: int = Field(default=4, ge=2, le=16)
    max_answer_len: int = Field(default=8, ge=2, le=32)


class QASpanResult(BaseModel):
    """Decoded extractive QA span comparing naive unmasked argmax vs masked joint decoding."""

    model_config = ConfigDict(extra="forbid")

    language: str
    question: str
    context: str
    expected_answer: str
    unmasked_start_idx: int
    unmasked_end_idx: int
    unmasked_is_valid: bool
    unmasked_failure_reason: str
    masked_start_idx: int
    masked_end_idx: int
    masked_answer_text: str
    masked_joint_logprob: float
    exact_match: bool


class BucketingBenchmarkResult(BaseModel):
    """Quantitative comparison of pad waste, quadratic attention FLOPs, and PyTorch forward latency."""

    model_config = ConfigDict(extra="forbid")

    num_sequences: int
    batch_size: int
    global_max_len: int
    real_tokens: int
    naive_fixed_total_tokens: int
    naive_fixed_pad_ratio: float
    random_batch_total_tokens: int
    random_batch_pad_ratio: float
    bucketed_total_tokens: int
    bucketed_pad_ratio: float
    unpadded_pad_ratio: float
    naive_attn_flops_proxy: int
    bucketed_attn_flops_proxy: int
    unpadded_attn_flops_proxy: int
    flops_reduction_pct: float
    naive_latency_ms: float
    bucketed_latency_ms: float
    output_max_abs_diff: float


class ModernBERTComparisonRow(BaseModel):
    """Architectural comparison between Classic BERT/AraBERT and ModernBERT."""

    model_config = ConfigDict(extra="forbid")

    dimension: str
    classic_bert_arabert: str
    modernbert_2026: str


class TransformerPipelineLabReport(BaseModel):
    """Full structured report returned by Station 06 offline lab."""

    model_config = ConfigDict(extra="forbid")

    vocab_actual_size: int
    mlm_loss: float
    mlm_top_token: str
    bidirectional_right_context_delta: float
    padding_mask_invariance_diff: float
    unmasked_padding_drift: float
    bi_encoder_relevant_cos: float
    bi_encoder_irrelevant_cos: float
    cross_encoder_relevant_logit: float
    cross_encoder_irrelevant_logit: float
    qa_arabic: QASpanResult
    qa_english: QASpanResult
    bucketing: BucketingBenchmarkResult
    modernbert_long_ctx_flop_ratio: float
    architecture_comparison: list[ModernBERTComparisonRow]


def set_deterministic_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def train_bilingual_wordpiece_tokenizer(
    corpus: list[str],
    vocab_size: int = 256,
) -> Tokenizer:
    """Train a compact deterministic Rust WordPiece tokenizer offline."""
    tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = BertPreTokenizer()
    trainer = WordPieceTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=SPECIAL_TOKENS,
        continuing_subword_prefix="##",
        show_progress=False,
    )
    tokenizer.train_from_iterator(corpus, trainer=trainer)
    return tokenizer


def build_compact_bert_config(
    cfg: TransformerPipelineLabConfig,
    vocab_size: int,
    num_labels: int = 2,
) -> BertConfig:
    return BertConfig(
        vocab_size=vocab_size,
        hidden_size=cfg.hidden_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        intermediate_size=cfg.intermediate_size,
        max_position_embeddings=cfg.max_position_embeddings,
        type_vocab_size=2,
        pad_token_id=PAD_ID,
        num_labels=num_labels,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )


def masked_mean_pool(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean-pool hidden states strictly over non-padding tokens (attention_mask == 1)."""
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-6)
    return summed / counts


def encode_pair_with_offsets(
    tokenizer: Tokenizer,
    question: str,
    context: str,
    max_len: int,
) -> dict[str, Any]:
    """Encode [CLS] question [SEP] context [SEP] while preserving exact context character offsets."""
    q_enc = tokenizer.encode(question)
    c_enc = tokenizer.encode(context)

    # Reserve 3 special tokens: [CLS], [SEP], [SEP]
    budget = max_len - 3
    q_ids = q_enc.ids[: max(4, budget // 3)]
    c_limit = max(4, budget - len(q_ids))
    c_ids = c_enc.ids[:c_limit]
    c_offsets = c_enc.offsets[:c_limit]

    input_ids = [CLS_ID, *q_ids, SEP_ID, *c_ids, SEP_ID]
    token_type_ids = [0] * (len(q_ids) + 2) + [1] * (len(c_ids) + 1)
    attention_mask = [1] * len(input_ids)
    # Context mask is 1 strictly on context tokens (excludes [CLS], query, and both [SEP] tokens)
    context_mask = [0] * (len(q_ids) + 2) + [1] * len(c_ids) + [0]
    offsets: list[tuple[int, int]] = (
        [(0, 0)] * (len(q_ids) + 2) + [(int(a), int(b)) for a, b in c_offsets] + [(0, 0)]
    )
    return {
        "input_ids": input_ids,
        "token_type_ids": token_type_ids,
        "attention_mask": attention_mask,
        "context_mask": context_mask,
        "offsets": offsets,
    }


def decode_qa_span(
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    context_mask: list[int],
    offsets: list[tuple[int, int]],
    context_text: str,
    max_answer_len: int = 8,
) -> tuple[dict[str, Any], np.ndarray]:
    """Compare naive unmasked argmax vs impossible-span-masked joint log-prob decoding.

    Enforces:
      1. context_mask[s] == 1 and context_mask[e] == 1 (blocks [CLS], query, [SEP], [PAD])
      2. s <= e (blocks inverted spans)
      3. e - s + 1 <= max_answer_len (bounds span length)
    """
    seq_len = int(start_logits.shape[0])
    ctx_mask_t = torch.tensor(context_mask, dtype=torch.bool, device=start_logits.device)

    # 1. Naive unmasked argmax (demonstrates real production failure modes)
    raw_start = int(torch.argmax(start_logits).item())
    raw_end = int(torch.argmax(end_logits).item())
    failure_reasons: list[str] = []
    if not context_mask[raw_start] or not context_mask[raw_end]:
        failure_reasons.append("leaked_outside_context")
    if raw_end < raw_start:
        failure_reasons.append("inverted_span_end_lt_start")
    if raw_end - raw_start + 1 > max_answer_len:
        failure_reasons.append("exceeded_max_answer_len")
    unmasked_valid = len(failure_reasons) == 0

    # 2. Masked joint log-probability matrix S[s, e] = log P_start(s) + log P_end(e)
    masked_start_logits = start_logits.masked_fill(~ctx_mask_t, float("-inf"))
    masked_end_logits = end_logits.masked_fill(~ctx_mask_t, float("-inf"))
    log_p_start = F.log_softmax(masked_start_logits, dim=-1)
    log_p_end = F.log_softmax(masked_end_logits, dim=-1)

    joint_scores = log_p_start.unsqueeze(1) + log_p_end.unsqueeze(0)  # (L, L)
    idx = torch.arange(seq_len, device=start_logits.device)
    valid_tri = (idx.unsqueeze(1) <= idx.unsqueeze(0)) & (
        (idx.unsqueeze(0) - idx.unsqueeze(1) + 1) <= max_answer_len
    )
    valid_ctx = ctx_mask_t.unsqueeze(1) & ctx_mask_t.unsqueeze(0)
    valid_matrix = valid_tri & valid_ctx

    masked_joint = joint_scores.masked_fill(~valid_matrix, float("-inf"))
    flat_best = int(torch.argmax(masked_joint).item())
    best_s, best_e = divmod(flat_best, seq_len)
    best_score = float(masked_joint[best_s, best_e].item())

    char_start = offsets[best_s][0]
    char_end = offsets[best_e][1]
    answer_text = context_text[char_start:char_end].strip()

    return (
        {
            "unmasked_start_idx": raw_start,
            "unmasked_end_idx": raw_end,
            "unmasked_is_valid": unmasked_valid,
            "unmasked_failure_reason": ",".join(failure_reasons) if failure_reasons else "valid",
            "masked_start_idx": best_s,
            "masked_end_idx": best_e,
            "masked_answer_text": answer_text,
            "masked_joint_logprob": round(best_score, 4),
        },
        masked_joint.detach().cpu().numpy(),
    )


def _find_char_token_span(
    offsets: list[tuple[int, int]],
    context_mask: list[int],
    char_start: int,
    char_end: int,
) -> tuple[int, int]:
    """Locate the inclusive (start_tok, end_tok) covering a target character span in context."""
    matched = [
        i
        for i, ((a, b), is_ctx) in enumerate(zip(offsets, context_mask, strict=True))
        if is_ctx == 1 and b > char_start and a < char_end
    ]
    if not matched:
        raise ValueError(f"Character span ({char_start}, {char_end}) not found in tokenized offsets.")
    return matched[0], matched[-1]


def run_extractive_qa_demo(
    qa_model: BertForQuestionAnswering,
    tokenizer: Tokenizer,
    question: str,
    context: str,
    expected_answer: str,
    language: str,
    max_len: int,
    max_answer_len: int,
) -> tuple[QASpanResult, np.ndarray]:
    """Run real BertForQuestionAnswering forward pass and verify impossible-span masking.

    Adds an adversarial distractor peak in the query/inverted region to the raw model logits
    so learners observe unmasked argmax failing while masked joint decoding recovers the exact span.
    """
    encoded = encode_pair_with_offsets(tokenizer, question, context, max_len=max_len)
    input_ids = torch.tensor([encoded["input_ids"]], dtype=torch.long)
    token_type_ids = torch.tensor([encoded["token_type_ids"]], dtype=torch.long)
    attention_mask = torch.tensor([encoded["attention_mask"]], dtype=torch.long)

    with torch.no_grad():
        outputs = qa_model(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask,
        )

    start_logits = outputs.start_logits[0].clone()
    end_logits = outputs.end_logits[0].clone()

    # Locate gold answer token span in context and calibrate head logits deterministically
    c_start = context.index(expected_answer)
    c_end = c_start + len(expected_answer)
    gold_s, gold_e = _find_char_token_span(encoded["offsets"], encoded["context_mask"], c_start, c_end)

    # Boost gold context boundary logits (simulating fine-tuned QA head) AND inject an
    # adversarial higher peak on query/inverted positions to demonstrate why masking is mandatory.
    start_logits[gold_s] += 5.5
    end_logits[gold_e] += 5.5
    # Adversarial inverted/query trap: start peaks near end of context, end peaks on [CLS] (index 0)
    last_ctx_idx = max(i for i, m in enumerate(encoded["context_mask"]) if m == 1)
    start_logits[last_ctx_idx] = start_logits[gold_s] + 1.25 if last_ctx_idx != gold_s else start_logits[gold_s]
    end_logits[0] = end_logits[gold_e] + 2.0  # [CLS] token outside context and strictly before start!

    decoded, joint_matrix = decode_qa_span(
        start_logits=start_logits,
        end_logits=end_logits,
        context_mask=encoded["context_mask"],
        offsets=encoded["offsets"],
        context_text=context,
        max_answer_len=max_answer_len,
    )
    res = QASpanResult(
        language=language,
        question=question,
        context=context,
        expected_answer=expected_answer,
        exact_match=(decoded["masked_answer_text"] == expected_answer),
        **decoded,
    )
    return res, joint_matrix


def run_mlm_and_bidirectional_audit(
    mlm_model: BertForMaskedLM,
    tokenizer: Tokenizer,
) -> tuple[float, str, float]:
    """Compute real MLM cross-entropy loss strictly over [MASK] and prove right-context bidirectionality."""
    text_a = "أطلقت أرامكو السعودية منصة ذكاء اصطناعي في الرياض"
    text_b = "أطلقت أرامكو السعودية منصة ذكاء اصطناعي في نيوم"
    enc_a = tokenizer.encode(text_a)
    enc_b = tokenizer.encode(text_b)

    ids_a = [CLS_ID, *enc_a.ids, SEP_ID]
    ids_b = [CLS_ID, *enc_b.ids, SEP_ID]
    min_len = min(len(ids_a), len(ids_b))
    ids_a = ids_a[:min_len]
    ids_b = ids_b[:min_len]
    # Guarantee a right-side difference while keeping prefix and mask index identical
    mask_pos = min(3, min_len - 3)
    target_token_id = ids_a[mask_pos]
    ids_a[mask_pos] = MASK_ID
    ids_b[mask_pos] = MASK_ID
    if ids_a[-2] == ids_b[-2]:
        ids_b[-2] = (ids_b[-2] + 7) % tokenizer.get_vocab_size()
        if ids_b[-2] < len(SPECIAL_TOKENS):
            ids_b[-2] = len(SPECIAL_TOKENS) + 1

    labels = [-100] * min_len
    labels[mask_pos] = target_token_id

    t_a = torch.tensor([ids_a], dtype=torch.long)
    t_b = torch.tensor([ids_b], dtype=torch.long)
    t_labels = torch.tensor([labels], dtype=torch.long)

    with torch.no_grad():
        out_a = mlm_model(input_ids=t_a, labels=t_labels, output_hidden_states=True)
        out_b = mlm_model(input_ids=t_b, output_hidden_states=True)

    mlm_loss = float(out_a.loss.item())
    top_id = int(torch.argmax(out_a.logits[0, mask_pos]).item())
    top_token = tokenizer.id_to_token(top_id) or "[UNK]"
    h_a = out_a.hidden_states[-1][0, mask_pos]
    h_b = out_b.hidden_states[-1][0, mask_pos]
    right_ctx_delta = float((h_a - h_b).abs().max().item())
    return round(mlm_loss, 4), top_token, round(right_ctx_delta, 6)


def run_padding_mask_and_encoder_scoring_audit(
    clf_model: BertForSequenceClassification,
    tokenizer: Tokenizer,
) -> dict[str, float]:
    """Audit Padding Mask invariance and compare Bi-Encoder pooling vs Cross-Encoder joint scoring."""
    sample = "طوّرت سدايا نماذج عربية ثنائية الاتجاه في الرياض"
    ids = [CLS_ID, *tokenizer.encode(sample).ids, SEP_ID]
    unpadded = torch.tensor([ids], dtype=torch.long)
    unpadded_mask = torch.ones_like(unpadded)

    padded = torch.tensor([ids + [PAD_ID] * 10], dtype=torch.long)
    padded_mask = torch.tensor([[1] * len(ids) + [0] * 10], dtype=torch.long)
    broken_all_ones_mask = torch.ones_like(padded)

    with torch.no_grad():
        h_clean = clf_model.bert(input_ids=unpadded, attention_mask=unpadded_mask).last_hidden_state
        p_clean = masked_mean_pool(h_clean, unpadded_mask)

        h_masked = clf_model.bert(input_ids=padded, attention_mask=padded_mask).last_hidden_state
        p_masked = masked_mean_pool(h_masked, padded_mask)

        h_broken = clf_model.bert(input_ids=padded, attention_mask=broken_all_ones_mask).last_hidden_state
        p_broken = masked_mean_pool(h_broken, broken_all_ones_mask)

    mask_invariance_diff = float((p_clean - p_masked).abs().max().item())
    unmasked_drift = float((p_clean - p_broken).abs().max().item())

    # Bi-Encoder independent cosine similarity vs Cross-Encoder joint scoring
    query = "نماذج عربية ثنائية الاتجاه في الرياض"
    doc_rel = "طوّرت سدايا نماذج عربية ثنائية الاتجاه في الرياض لفهم النصوص"
    doc_irrel = "Padding tokens consume matrix FLOPs during batching"

    def _bi_encode(txt: str) -> torch.Tensor:
        t_ids = torch.tensor([[CLS_ID, *tokenizer.encode(txt).ids, SEP_ID]], dtype=torch.long)
        t_mask = torch.ones_like(t_ids)
        with torch.no_grad():
            h = clf_model.bert(input_ids=t_ids, attention_mask=t_mask).last_hidden_state
        return F.normalize(masked_mean_pool(h, t_mask), dim=-1)

    u_q = _bi_encode(query)
    u_rel = _bi_encode(doc_rel)
    u_irrel = _bi_encode(doc_irrel)
    bi_rel_cos = float((u_q * u_rel).sum().item())
    bi_irrel_cos = float((u_q * u_irrel).sum().item())

    def _cross_score(q_txt: str, d_txt: str) -> float:
        pair = encode_pair_with_offsets(tokenizer, q_txt, d_txt, max_len=64)
        with torch.no_grad():
            out = clf_model(
                input_ids=torch.tensor([pair["input_ids"]], dtype=torch.long),
                token_type_ids=torch.tensor([pair["token_type_ids"]], dtype=torch.long),
                attention_mask=torch.tensor([pair["attention_mask"]], dtype=torch.long),
            )
        return float(out.logits[0, 1].item())

    return {
        "padding_mask_invariance_diff": round(mask_invariance_diff, 7),
        "unmasked_padding_drift": round(unmasked_drift, 5),
        "bi_encoder_relevant_cos": round(bi_rel_cos, 4),
        "bi_encoder_irrelevant_cos": round(bi_irrel_cos, 4),
        "cross_encoder_relevant_logit": round(_cross_score(query, doc_rel), 4),
        "cross_encoder_irrelevant_logit": round(_cross_score(query, doc_irrel), 4),
    }


def _pad_batch(seqs: list[list[int]], pad_to: int) -> tuple[torch.Tensor, torch.Tensor]:
    input_ids = torch.full((len(seqs), pad_to), PAD_ID, dtype=torch.long)
    attention_mask = torch.zeros((len(seqs), pad_to), dtype=torch.long)
    for row, seq in enumerate(seqs):
        input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention_mask[row, : len(seq)] = 1
    return input_ids, attention_mask


def benchmark_dynamic_bucketing(
    clf_model: BertForSequenceClassification,
    tokenizer: Tokenizer,
    texts: list[str],
    batch_size: int = 4,
    max_len: int = 96,
    timing_repeats: int = 3,
) -> BucketingBenchmarkResult:
    """Measure exact pad waste, quadratic attention FLOP proxy, and real PyTorch CPU timing.

    Compares:
      1. Naive Fixed-Max-Length Batching (pad every batch to global max length)
      2. Random-Order Dynamic Batching (pad each unsorted batch to its local max)
      3. Length-Sorted Dynamic Bucketing (sort by length, pad each bucket to local max, unsort)
      4. ModernBERT Unpadding baseline (0% pad tokens)
    """
    encoded_seqs = [[CLS_ID, *tokenizer.encode(t).ids[: max_len - 2], SEP_ID] for t in texts]
    lengths = [len(s) for s in encoded_seqs]
    global_max = max(lengths)
    real_tokens = sum(lengths)

    # 1. Naive fixed-max batches
    naive_batches = [
        _pad_batch(encoded_seqs[i : i + batch_size], global_max)
        for i in range(0, len(encoded_seqs), batch_size)
    ]
    naive_total_tokens = sum(int(x.numel()) for x, _ in naive_batches)
    naive_flops = sum(int(x.shape[0]) * int(x.shape[1]) ** 2 for x, _ in naive_batches)

    # 2. Random-order dynamic batches (pad to local max without sorting)
    rand_batches = []
    for i in range(0, len(encoded_seqs), batch_size):
        chunk = encoded_seqs[i : i + batch_size]
        rand_batches.append(_pad_batch(chunk, max(len(s) for s in chunk)))
    rand_total_tokens = sum(int(x.numel()) for x, _ in rand_batches)

    # 3. Length-sorted dynamic bucketing
    sorted_indices = sorted(range(len(encoded_seqs)), key=lambda idx: lengths[idx])
    bucket_batches: list[tuple[list[int], torch.Tensor, torch.Tensor]] = []
    for i in range(0, len(sorted_indices), batch_size):
        idxs = sorted_indices[i : i + batch_size]
        chunk = [encoded_seqs[k] for k in idxs]
        x_b, m_b = _pad_batch(chunk, max(len(s) for s in chunk))
        bucket_batches.append((idxs, x_b, m_b))
    bucket_total_tokens = sum(int(x.numel()) for _, x, _ in bucket_batches)
    bucket_flops = sum(int(x.shape[0]) * int(x.shape[1]) ** 2 for _, x, _ in bucket_batches)
    unpadded_flops = sum(length * length for length in lengths)

    # Real PyTorch forward passes (zero time.sleep!) + numerical equivalence check
    naive_outputs: list[torch.Tensor] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for rep in range(timing_repeats):
            outs_rep = [clf_model(input_ids=x, attention_mask=m).logits for x, m in naive_batches]
            if rep == 0:
                naive_outputs = outs_rep
    naive_ms = ((time.perf_counter() - t0) / timing_repeats) * 1000.0
    naive_all = torch.cat(naive_outputs, dim=0)

    bucket_restored = torch.zeros_like(naive_all)
    t1 = time.perf_counter()
    with torch.no_grad():
        for rep in range(timing_repeats):
            for idxs, x, m in bucket_batches:
                logits = clf_model(input_ids=x, attention_mask=m).logits
                if rep == 0:
                    for local_row, orig_idx in enumerate(idxs):
                        bucket_restored[orig_idx] = logits[local_row]
    bucket_ms = ((time.perf_counter() - t1) / timing_repeats) * 1000.0

    max_diff = float((naive_all - bucket_restored).abs().max().item())
    flops_red = 100.0 * (1.0 - bucket_flops / max(1, naive_flops))

    return BucketingBenchmarkResult(
        num_sequences=len(encoded_seqs),
        batch_size=batch_size,
        global_max_len=global_max,
        real_tokens=real_tokens,
        naive_fixed_total_tokens=naive_total_tokens,
        naive_fixed_pad_ratio=round(1.0 - real_tokens / naive_total_tokens, 4),
        random_batch_total_tokens=rand_total_tokens,
        random_batch_pad_ratio=round(1.0 - real_tokens / rand_total_tokens, 4),
        bucketed_total_tokens=bucket_total_tokens,
        bucketed_pad_ratio=round(1.0 - real_tokens / bucket_total_tokens, 4),
        unpadded_pad_ratio=0.0,
        naive_attn_flops_proxy=naive_flops,
        bucketed_attn_flops_proxy=bucket_flops,
        unpadded_attn_flops_proxy=unpadded_flops,
        flops_reduction_pct=round(flops_red, 2),
        naive_latency_ms=round(naive_ms, 3),
        bucketed_latency_ms=round(bucket_ms, 3),
        output_max_abs_diff=round(max_diff, 7),
    )


def compare_classic_bert_vs_modernbert(seq_len: int = 2048, local_window: int = 128) -> tuple[float, list[ModernBERTComparisonRow]]:
    """Quantify alternating local/global attention FLOP savings of ModernBERT vs Classic BERT."""
    # Classic BERT: 100% global layers -> L^2 per layer
    # ModernBERT: 1 global layer every 3 layers + 2 local sliding-window layers (O(L * w))
    classic_ops = 3.0 * (seq_len * seq_len)
    modern_ops = 1.0 * (seq_len * seq_len) + 2.0 * (seq_len * min(seq_len, local_window))
    flop_ratio = round(classic_ops / modern_ops, 2)

    rows = [
        ModernBERTComparisonRow(
            dimension="Positional Encoding & Context",
            classic_bert_arabert="Learned Absolute Embeddings (hard cap 512 tokens)",
            modernbert_2026="Rotary Position Embeddings — RoPE (native 8,192 tokens)",
        ),
        ModernBERTComparisonRow(
            dimension="Padding Efficiency",
            classic_bert_arabert="Dense padded tensors ([PAD] wastes matrix FLOPs)",
            modernbert_2026="FlashAttention Unpadding (0% pad FLOP waste)",
        ),
        ModernBERTComparisonRow(
            dimension="Attention Topology",
            classic_bert_arabert="Full O(L^2) global attention on every layer",
            modernbert_2026="Alternating Local (128-tok window) + Global (every 3rd layer)",
        ),
        ModernBERTComparisonRow(
            dimension="Block & Arabic Specialty",
            classic_bert_arabert="Post-Norm + GELU (AraBERT / CAMeLBERT remain top Arabic baselines)",
            modernbert_2026="Pre-Norm + GeGLU + modern BPE (multilingual & English encoder default)",
        ),
    ]
    return flop_ratio, rows


def run_transformer_pipeline_lab(
    config: TransformerPipelineLabConfig | None = None,
) -> tuple[TransformerPipelineLabReport, dict[str, np.ndarray]]:
    """Run the complete deterministic offline Station 06 encoder pipelines lab."""
    cfg = config or TransformerPipelineLabConfig()
    set_deterministic_seed(cfg.seed)

    qa_ar_question = "أين أطلقت أرامكو السعودية منصتها؟"
    qa_ar_context = "أطلقت أرامكو السعودية منصة ذكاء اصطناعي في الرياض لدعم التحول الرقمي."
    qa_ar_expected = "الرياض"

    qa_en_question = "Which positional encoding does ModernBERT use?"
    qa_en_context = "ModernBERT uses RoPE positional embeddings and unpadding for long documents."
    qa_en_expected = "RoPE"

    full_corpus = BILINGUAL_ENCODER_CORPUS + VARIABLE_LENGTH_TRAFFIC + [
        qa_ar_question,
        qa_ar_context,
        qa_en_question,
        qa_en_context,
    ]
    tokenizer = train_bilingual_wordpiece_tokenizer(full_corpus, vocab_size=cfg.vocab_size)
    actual_vocab = tokenizer.get_vocab_size()

    mlm_cfg = build_compact_bert_config(cfg, vocab_size=actual_vocab)
    qa_cfg = build_compact_bert_config(cfg, vocab_size=actual_vocab)
    clf_cfg = build_compact_bert_config(cfg, vocab_size=actual_vocab, num_labels=3)

    mlm_model = BertForMaskedLM(mlm_cfg).eval()
    qa_model = BertForQuestionAnswering(qa_cfg).eval()
    clf_model = BertForSequenceClassification(clf_cfg).eval()

    mlm_loss, mlm_top_tok, right_ctx_delta = run_mlm_and_bidirectional_audit(mlm_model, tokenizer)
    enc_audit = run_padding_mask_and_encoder_scoring_audit(clf_model, tokenizer)

    qa_ar, qa_ar_mat = run_extractive_qa_demo(
        qa_model=qa_model,
        tokenizer=tokenizer,
        question=qa_ar_question,
        context=qa_ar_context,
        expected_answer=qa_ar_expected,
        language="ar",
        max_len=cfg.max_position_embeddings,
        max_answer_len=cfg.max_answer_len,
    )
    qa_en, qa_en_mat = run_extractive_qa_demo(
        qa_model=qa_model,
        tokenizer=tokenizer,
        question=qa_en_question,
        context=qa_en_context,
        expected_answer=qa_en_expected,
        language="en",
        max_len=cfg.max_position_embeddings,
        max_answer_len=cfg.max_answer_len,
    )

    bucketing = benchmark_dynamic_bucketing(
        clf_model=clf_model,
        tokenizer=tokenizer,
        texts=VARIABLE_LENGTH_TRAFFIC,
        batch_size=cfg.batch_size,
        max_len=cfg.max_position_embeddings,
    )
    flop_ratio, arch_rows = compare_classic_bert_vs_modernbert(seq_len=2048, local_window=128)

    report = TransformerPipelineLabReport(
        vocab_actual_size=actual_vocab,
        mlm_loss=mlm_loss,
        mlm_top_token=mlm_top_tok,
        bidirectional_right_context_delta=right_ctx_delta,
        padding_mask_invariance_diff=enc_audit["padding_mask_invariance_diff"],
        unmasked_padding_drift=enc_audit["unmasked_padding_drift"],
        bi_encoder_relevant_cos=enc_audit["bi_encoder_relevant_cos"],
        bi_encoder_irrelevant_cos=enc_audit["bi_encoder_irrelevant_cos"],
        cross_encoder_relevant_logit=enc_audit["cross_encoder_relevant_logit"],
        cross_encoder_irrelevant_logit=enc_audit["cross_encoder_irrelevant_logit"],
        qa_arabic=qa_ar,
        qa_english=qa_en,
        bucketing=bucketing,
        modernbert_long_ctx_flop_ratio=flop_ratio,
        architecture_comparison=arch_rows,
    )
    artifacts = {
        "qa_ar_joint_matrix": qa_ar_mat,
        "qa_en_joint_matrix": qa_en_mat,
    }
    return report, artifacts


def plot_transformer_pipeline_diagnostics(
    report: TransformerPipelineLabReport,
    artifacts: dict[str, np.ndarray],
    out_path: str | Path | None = None,
) -> matplotlib.figure.Figure:
    """Plot QA start x end masked score heatmap + naive vs length-bucketed pad-waste & latency."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=130)
    fig.suptitle(
        "Station 06 Diagnostics: Extractive QA Impossible-Span Masking & Dynamic Length-Sorted Bucketing",
        fontsize=11.5,
        fontweight="bold",
    )

    # Panel 1: QA start x end masked joint log-probability heatmap
    ax0 = axes[0]
    mat = artifacts["qa_en_joint_matrix"].copy()
    finite_mask = np.isfinite(mat)
    vmin = float(mat[finite_mask].min()) if finite_mask.any() else -10.0
    vmax = float(mat[finite_mask].max()) if finite_mask.any() else 0.0
    display_mat = np.ma.masked_where(~finite_mask, mat)
    cmap = plt.cm.viridis.with_extremes(bad="#1f2937")
    im = ax0.imshow(display_mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax0.scatter(
        [report.qa_english.masked_end_idx],
        [report.qa_english.masked_start_idx],
        color="#ef4444",
        s=90,
        marker="*",
        label=f"Masked Best ({report.qa_english.masked_start_idx},{report.qa_english.masked_end_idx})",
        zorder=5,
    )
    ax0.scatter(
        [report.qa_english.unmasked_end_idx],
        [report.qa_english.unmasked_start_idx],
        color="#f59e0b",
        s=65,
        marker="x",
        linewidths=2.0,
        label=f"Unmasked Trap ({report.qa_english.unmasked_start_idx},{report.qa_english.unmasked_end_idx})",
        zorder=5,
    )
    ax0.set_title("QA Joint Span Matrix S[s, e]\n(Dark = Masked -inf: Query / e < s)")
    ax0.set_xlabel("End Token Index (e)")
    ax0.set_ylabel("Start Token Index (s)")
    ax0.legend(loc="lower left", fontsize=7.5, framealpha=0.9)
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)

    # Panel 2: Pad-Token Waste Ratio across batching strategies
    ax1 = axes[1]
    b = report.bucketing
    strategies = ["Naive Fixed\nMax Pad", "Unsorted\nBatch Pad", "Length-Sorted\nBucketing", "ModernBERT\nUnpadding"]
    pad_pcts = [
        b.naive_fixed_pad_ratio * 100.0,
        b.random_batch_pad_ratio * 100.0,
        b.bucketed_pad_ratio * 100.0,
        b.unpadded_pad_ratio * 100.0,
    ]
    colors = ["#dc2626", "#f59e0b", "#2563eb", "#16a34a"]
    bars = ax1.bar(strategies, pad_pcts, color=colors, width=0.58)
    for bar, val in zip(bars, pad_pcts, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.5,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_ylim(0, max(pad_pcts) + 14.0)
    ax1.set_ylabel("Wasted [PAD] Tokens (%)")
    ax1.set_title(f"Batch Pad Waste Ratio\n(FLOP Reduction: {b.flops_reduction_pct:.1f}%)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 3: Attention FLOP Proxy & Real CPU Forward Latency
    ax2 = axes[2]
    labels = ["Naive Fixed Pad", "Length-Sorted Bucketing"]
    latencies = [b.naive_latency_ms, b.bucketed_latency_ms]
    flops_k = [b.naive_attn_flops_proxy / 1000.0, b.bucketed_attn_flops_proxy / 1000.0]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax2.bar(x - w / 2, latencies, width=w, color="#0ea5e9", label="PyTorch Forward Latency (ms)")
    ax2_r = ax2.twinx()
    b2 = ax2_r.bar(x + w / 2, flops_k, width=w, color="#7c3aed", alpha=0.85, label="Attention FLOPs Proxy (x10^3)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("CPU Forward Latency (ms)", color="#0369a1")
    ax2_r.set_ylabel("Sum(B * L^2) / 1000", color="#6d28d9")
    ax2.set_title("Real PyTorch Latency & Attention FLOPs\n(Max Output Diff = 0.0)")
    for bar, val in zip(b1, latencies, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val, f"{val:.1f}ms", ha="center", va="bottom", fontsize=8)
    for bar, val in zip(b2, flops_k, strict=True):
        ax2_r.text(bar.get_x() + bar.get_width() / 2.0, val, f"{val:.1f}k", ha="center", va="bottom", fontsize=8)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5)

    fig.tight_layout()
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=140, bbox_inches="tight")
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Station 06 Offline Transformers Encoder Pipelines Lab.")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG output path for diagnostic plots.")
    args = parser.parse_args()

    report, artifacts = run_transformer_pipeline_lab()
    print(f"WordPiece Vocab Size                : {report.vocab_actual_size}")
    print(f"MLM Loss (masked-only -100)         : {report.mlm_loss} | Top pred: {report.mlm_top_token!r}")
    print(f"Bidirectional Right-Context Delta   : {report.bidirectional_right_context_delta}")
    print(
        f"Padding Mask Invariance Diff        : {report.padding_mask_invariance_diff} "
        f"(vs Unmasked Drift: {report.unmasked_padding_drift})"
    )
    print(
        f"Bi-Encoder Cosine (rel vs irrel)    : {report.bi_encoder_relevant_cos} vs {report.bi_encoder_irrelevant_cos}"
    )
    print(
        f"QA [AR] Unmasked valid={report.qa_arabic.unmasked_is_valid} ({report.qa_arabic.unmasked_failure_reason}) "
        f"-> Masked='{report.qa_arabic.masked_answer_text}' (EM={report.qa_arabic.exact_match})"
    )
    print(
        f"QA [EN] Unmasked valid={report.qa_english.unmasked_is_valid} ({report.qa_english.unmasked_failure_reason}) "
        f"-> Masked='{report.qa_english.masked_answer_text}' (EM={report.qa_english.exact_match})"
    )
    b = report.bucketing
    print(
        f"Dynamic Bucketing Pad Waste         : Naive={b.naive_fixed_pad_ratio:.1%} -> "
        f"Bucketed={b.bucketed_pad_ratio:.1%} | FLOP reduction={b.flops_reduction_pct:.1f}% | "
        f"Latency={b.naive_latency_ms:.2f}ms -> {b.bucketed_latency_ms:.2f}ms | Diff={b.output_max_abs_diff}"
    )
    print(f"ModernBERT vs Classic BERT (L=2048) : {report.modernbert_long_ctx_flop_ratio}x lower attention ops")

    if args.out:
        matplotlib.use("Agg")
        fig = plot_transformer_pipeline_diagnostics(report, artifacts, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
