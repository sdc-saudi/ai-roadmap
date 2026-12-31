#!/usr/bin/env python3
"""Station 07 Lab: Subword -100 BIO Alignment, PyTorch Linear-Chain CRF & Strict Entity Span F1."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.trainers import WordPieceTrainer
from transformers import BertConfig, BertForTokenClassification

torch.set_num_threads(1)

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
PAD_ID = 0
UNK_ID = 1
CLS_ID = 2
SEP_ID = 3

BIO_LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
LABEL2ID = {lbl: idx for idx, lbl in enumerate(BIO_LABELS)}
ID2LABEL = {idx: lbl for idx, lbl in enumerate(BIO_LABELS)}

# Bilingual Arabic + English word-level BIO NER dataset
BILINGUAL_NER_CORPUS: list[tuple[list[str], list[str]]] = [
    (
        ["أطلقت", "أرامكو", "السعودية", "مشروعاً", "في", "الرياض", "ونيوم"],
        ["O", "B-ORG", "I-ORG", "O", "O", "B-LOC", "B-LOC"],
    ),
    (
        ["أعلنت", "سدايا", "عن", "مبادرة", "ذكاء", "اصطناعي", "في", "جدة"],
        ["O", "B-ORG", "O", "O", "O", "O", "O", "B-LOC"],
    ),
    (
        ["قاد", "الدكتور", "خالد", "العتيبي", "فريق", "الأبحاث", "في", "جامعة", "الملك", "سعود"],
        ["O", "O", "B-PER", "I-PER", "O", "O", "O", "B-ORG", "I-ORG", "I-ORG"],
    ),
    (
        ["زارت", "سارة", "المنصور", "مقر", "شركة", "علم", "في", "الرياض"],
        ["O", "B-PER", "I-PER", "O", "B-ORG", "I-ORG", "O", "B-LOC"],
    ),
    (
        ["افتتحت", "هيئة", "البيانات", "مختبراً", "تقنياً", "في", "الدمام"],
        ["O", "B-ORG", "I-ORG", "O", "O", "O", "B-LOC"],
    ),
    (
        ["تعاون", "طارق", "الغامدي", "مع", "أرامكو", "السعودية", "في", "الظهران"],
        ["O", "B-PER", "I-PER", "O", "B-ORG", "I-ORG", "O", "B-LOC"],
    ),
    (
        ["Dr", "Sarah", "Almansoor", "joined", "Saudi", "Aramco", "in", "Riyadh"],
        ["O", "B-PER", "I-PER", "O", "B-ORG", "I-ORG", "O", "B-LOC"],
    ),
    (
        ["SDAIA", "published", "Arabic", "benchmarks", "from", "Riyadh", "and", "NEOM"],
        ["B-ORG", "O", "O", "O", "O", "B-LOC", "O", "B-LOC"],
    ),
    (
        ["Faisal", "Alharbi", "presented", "BERT", "CRF", "at", "KAUST", "in", "Thuwal"],
        ["B-PER", "I-PER", "O", "O", "O", "O", "B-ORG", "O", "B-LOC"],
    ),
    (
        ["Google", "DeepMind", "and", "Hugging", "Face", "researchers", "visited", "Jeddah"],
        ["B-ORG", "I-ORG", "O", "B-ORG", "I-ORG", "O", "O", "B-LOC"],
    ),
    (
        ["Noura", "Alqahtani", "leads", "NLP", "systems", "at", "Saudi", "Data", "Center"],
        ["B-PER", "I-PER", "O", "O", "O", "O", "B-ORG", "I-ORG", "I-ORG"],
    ),
    (
        ["أشرف", "فيصل", "الحربي", "على", "نشر", "النظام", "في", "مكة", "المكرمة"],
        ["O", "B-PER", "I-PER", "O", "O", "O", "O", "B-LOC", "I-LOC"],
    ),
]


class NerCrfLabConfig(BaseModel):
    """Deterministic configuration for the offline Station 07 NER + Linear-Chain CRF lab."""

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0)
    vocab_size: int = Field(default=160, ge=64, le=2048)
    hidden_size: int = Field(default=48, ge=16, le=256)
    num_hidden_layers: int = Field(default=2, ge=1, le=6)
    num_attention_heads: int = Field(default=4, ge=1, le=8)
    intermediate_size: int = Field(default=128, ge=32, le=1024)
    train_steps: int = Field(default=26, ge=5, le=120)
    learning_rate: float = Field(default=2.2e-2, gt=0.0, le=0.2)


class SubwordAlignmentDemo(BaseModel):
    """Example showing subword splitting and strict -100 alignment on Arabic text."""

    model_config = ConfigDict(extra="forbid")

    words: list[str]
    word_labels: list[str]
    subword_tokens: list[str]
    word_ids: list[int | None]
    aligned_label_ids: list[int]
    num_ignored_positions: int
    has_split_word: bool


class MetricTrapComparison(BaseModel):
    """Proof that partial/shifted spans inflate Token Accuracy (>80%) while scoring 0.0 strict Span F1."""

    model_config = ConfigDict(extra="forbid")

    token_accuracy: float
    strict_span_precision: float
    strict_span_recall: float
    strict_span_f1: float
    gold_span_count: int
    pred_span_count: int
    exact_matches: int


class NerCrfLabReport(BaseModel):
    """Full structured report returned by Station 07 offline NER + CRF lab."""

    model_config = ConfigDict(extra="forbid")

    vocab_actual_size: int
    subword_demo: SubwordAlignmentDemo
    crf_log_partition_bruteforce_diff: float
    crf_viterbi_bruteforce_score_diff: float
    initial_crf_loss: float
    final_crf_loss: float
    unconstrained_illegal_transitions: int
    crf_illegal_transitions: int
    illegal_transition_block_rate: float
    trained_crf_token_accuracy: float
    trained_crf_strict_span_f1: float
    metric_trap: MetricTrapComparison


def set_deterministic_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def train_ner_subword_tokenizer(
    sentences: list[list[str]],
    vocab_size: int = 160,
) -> Tokenizer:
    """Train a compact offline Rust WordPiece tokenizer preserving word_ids() boundaries."""
    tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    trainer = WordPieceTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=SPECIAL_TOKENS,
        continuing_subword_prefix="##",
        show_progress=False,
    )
    tokenizer.train_from_iterator((" ".join(words) for words in sentences), trainer=trainer)
    return tokenizer


def align_labels_with_subwords(
    tokenizer: Tokenizer,
    words: list[str],
    word_labels: list[str],
) -> dict[str, Any]:
    """Align word-level BIO labels to WordPiece subwords using ignore_index=-100.

    - [CLS] and [SEP] receive word_id=None -> label -100
    - First subword piece of word i receives LABEL2ID[word_labels[i]]
    - Continuation subwords of word i (word_id == prev_word_id) receive -100
    """
    enc = tokenizer.encode(words, is_pretokenized=True)
    input_ids = [CLS_ID, *enc.ids, SEP_ID]
    tokens = ["[CLS]", *enc.tokens, "[SEP]"]
    word_ids: list[int | None] = [None, *enc.word_ids, None]

    aligned_ids: list[int] = []
    first_subword_mask: list[bool] = []
    prev_word_id: int | None = None
    for wid in word_ids:
        if wid is None:
            aligned_ids.append(-100)
            first_subword_mask.append(False)
        elif wid != prev_word_id:
            aligned_ids.append(LABEL2ID[word_labels[wid]])
            first_subword_mask.append(True)
        else:
            aligned_ids.append(-100)
            first_subword_mask.append(False)
        prev_word_id = wid

    return {
        "input_ids": input_ids,
        "tokens": tokens,
        "word_ids": word_ids,
        "aligned_label_ids": aligned_ids,
        "first_subword_mask": first_subword_mask,
    }


def is_illegal_bio_transition(prev_tag: str | None, curr_tag: str) -> bool:
    """Return True if transitioning prev_tag -> curr_tag violates BIO sequence grammar."""
    if prev_tag is None:
        return curr_tag.startswith("I-")
    if curr_tag.startswith("I-"):
        curr_type = curr_tag[2:]
        if prev_tag == "O":
            return True
        prev_type = prev_tag[2:]
        return prev_type != curr_type
    return False


def count_illegal_bio_transitions(tag_sequences: list[list[str]]) -> int:
    """Count total BIO grammar violations across a list of decoded tag sequences."""
    violations = 0
    for seq in tag_sequences:
        prev: str | None = None
        for tag in seq:
            if is_illegal_bio_transition(prev, tag):
                violations += 1
            prev = tag
    return violations


def build_bio_constraint_masks(labels: list[str] = BIO_LABELS) -> tuple[torch.Tensor, torch.Tensor]:
    """Return boolean masks (allowed_start[K], allowed_trans[K, K]) for valid BIO grammar."""
    k = len(labels)
    allowed_start = torch.tensor([not is_illegal_bio_transition(None, lbl) for lbl in labels], dtype=torch.bool)
    allowed_trans = torch.zeros((k, k), dtype=torch.bool)
    for i, prev_lbl in enumerate(labels):
        for j, curr_lbl in enumerate(labels):
            allowed_trans[i, j] = not is_illegal_bio_transition(prev_lbl, curr_lbl)
    return allowed_start, allowed_trans


class LinearChainCRF(nn.Module):
    """Exact PyTorch Linear-Chain CRF with LogSumExp Forward Algorithm, Viterbi & Hard BIO Mask."""

    IMPOSSIBLE_SCORE: float = -1e4

    def __init__(self, num_tags: int, enforce_bio_constraints: bool = True) -> None:
        super().__init__()
        self.num_tags = num_tags
        self.enforce_bio_constraints = enforce_bio_constraints
        self.start_transitions = nn.Parameter(torch.zeros(num_tags))
        self.end_transitions = nn.Parameter(torch.zeros(num_tags))
        self.transitions = nn.Parameter(torch.zeros(num_tags, num_tags))

        allowed_start, allowed_trans = build_bio_constraint_masks(BIO_LABELS[:num_tags])
        self.register_buffer("allowed_start", allowed_start)
        self.register_buffer("allowed_trans", allowed_trans)

    def effective_parameters(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.enforce_bio_constraints:
            return self.start_transitions, self.transitions, self.end_transitions
        start_t = self.start_transitions.masked_fill(~self.allowed_start, self.IMPOSSIBLE_SCORE)
        trans_t = self.transitions.masked_fill(~self.allowed_trans, self.IMPOSSIBLE_SCORE)
        return start_t, trans_t, self.end_transitions

    def compute_log_partition(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Exact Forward Algorithm: log Z(x) = log sum_y exp(s(x, y)) via LogSumExp.

        Args:
            emissions: (B, T, K)
            mask: (B, T) boolean mask with mask[:, 0] == True
        Returns:
            (B,) log-partition values
        """
        start_t, trans_t, end_t = self.effective_parameters()
        seq_len = emissions.shape[1]
        # alpha: (B, K)
        alpha = start_t.unsqueeze(0) + emissions[:, 0, :]
        for t in range(1, seq_len):
            # broadcast: alpha (B, K, 1) + trans (1, K, K) + emit (B, 1, K) -> (B, K_prev, K_curr)
            step_scores = alpha.unsqueeze(2) + trans_t.unsqueeze(0) + emissions[:, t, :].unsqueeze(1)
            next_alpha = torch.logsumexp(step_scores, dim=1)
            m = mask[:, t].unsqueeze(1)
            alpha = torch.where(m, next_alpha, alpha)
        alpha = alpha + end_t.unsqueeze(0)
        return torch.logsumexp(alpha, dim=1)

    def compute_gold_score(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact unnormalized score s(x, y*) for gold tag sequence y*."""
        start_t, trans_t, end_t = self.effective_parameters()
        batch_size, seq_len, _ = emissions.shape
        batch_idx = torch.arange(batch_size, device=emissions.device)

        score = start_t[tags[:, 0]] + emissions[batch_idx, 0, tags[:, 0]]
        for t in range(1, seq_len):
            m = mask[:, t].to(emissions.dtype)
            step = trans_t[tags[:, t - 1], tags[:, t]] + emissions[batch_idx, t, tags[:, t]]
            score = score + step * m
        last_idx = mask.long().sum(dim=1) - 1
        last_tags = tags[batch_idx, last_idx]
        score = score + end_t[last_tags]
        return score

    def forward(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Mean Negative Log-Likelihood loss: E[log Z(x) - s(x, y*)]."""
        log_z = self.compute_log_partition(emissions, mask)
        gold = self.compute_gold_score(emissions, tags, mask)
        return (log_z - gold).mean()

    @torch.no_grad()
    def viterbi_decode(
        self,
        emissions: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[list[list[int]], torch.Tensor]:
        """Exact Viterbi dynamic programming returning globally optimal valid tag paths and scores."""
        start_t, trans_t, end_t = self.effective_parameters()
        batch_size, seq_len, _ = emissions.shape

        viterbi = start_t.unsqueeze(0) + emissions[:, 0, :]  # (B, K)
        backpointers: list[torch.Tensor] = []

        for t in range(1, seq_len):
            # (B, K_prev, K_curr)
            step_scores = viterbi.unsqueeze(2) + trans_t.unsqueeze(0)
            best_prev_scores, best_prev_tags = step_scores.max(dim=1)  # (B, K_curr)
            next_viterbi = best_prev_scores + emissions[:, t, :]
            m = mask[:, t].unsqueeze(1)
            viterbi = torch.where(m, next_viterbi, viterbi)
            backpointers.append(best_prev_tags)

        viterbi = viterbi + end_t.unsqueeze(0)
        best_scores, best_last_tags = viterbi.max(dim=1)

        lengths = mask.long().sum(dim=1).tolist()
        best_paths: list[list[int]] = []
        for b in range(batch_size):
            seq_l = int(lengths[b])
            path = [int(best_last_tags[b].item())]
            for t in range(seq_l - 2, -1, -1):
                path.append(int(backpointers[t][b, path[-1]].item()))
            path.reverse()
            best_paths.append(path)
        return best_paths, best_scores


def verify_crf_exactness_bruteforce(crf: LinearChainCRF) -> tuple[float, float]:
    """Verify Forward LogSumExp and Viterbi against exact exhaustive enumeration over K^T paths."""
    k = crf.num_tags
    seq_len = 4
    rng = torch.Generator().manual_seed(123)
    emissions = torch.randn((1, seq_len, k), generator=rng)
    mask = torch.ones((1, seq_len), dtype=torch.bool)

    start_t, trans_t, end_t = crf.effective_parameters()
    all_scores: list[float] = []
    for path in product(range(k), repeat=seq_len):
        s = float(start_t[path[0]].item() + emissions[0, 0, path[0]].item())
        for t in range(1, seq_len):
            s += float(trans_t[path[t - 1], path[t]].item() + emissions[0, t, path[t]].item())
        s += float(end_t[path[-1]].item())
        all_scores.append(s)

    scores_t = torch.tensor(all_scores, dtype=torch.float32)
    bf_log_z = float(torch.logsumexp(scores_t, dim=0).item())
    bf_max_score = float(scores_t.max().item())

    with torch.no_grad():
        fwd_log_z = float(crf.compute_log_partition(emissions, mask)[0].item())
        _, vit_scores = crf.viterbi_decode(emissions, mask)
        vit_max = float(vit_scores[0].item())

    return abs(fwd_log_z - bf_log_z), abs(vit_max - bf_max_score)


def extract_bio_spans(tags: list[str]) -> set[tuple[str, int, int]]:
    """Extract strict seqeval-style (entity_type, start_word, end_word_exclusive) spans from BIO tags."""
    spans: set[tuple[str, int, int]] = set()
    curr_type: str | None = None
    start_idx = -1

    for idx, tag in enumerate(tags):
        if tag.startswith("B-"):
            if curr_type is not None:
                spans.add((curr_type, start_idx, idx))
            curr_type = tag[2:]
            start_idx = idx
        elif tag.startswith("I-"):
            ent_type = tag[2:]
            if curr_type == ent_type:
                continue
            # Orphan I- starts a new span in seqeval convention (still penalizes strict match if gold was B-)
            if curr_type is not None:
                spans.add((curr_type, start_idx, idx))
            curr_type = ent_type
            start_idx = idx
        else:
            if curr_type is not None:
                spans.add((curr_type, start_idx, idx))
                curr_type = None
                start_idx = -1
    if curr_type is not None:
        spans.add((curr_type, start_idx, len(tags)))
    return spans


def evaluate_ner_strict_span_vs_token(
    gold_sequences: list[list[str]],
    pred_sequences: list[list[str]],
) -> MetricTrapComparison:
    """Compute naive Token Accuracy alongside exact seqeval-style Strict Entity Span F1."""
    total_toks = 0
    correct_toks = 0
    total_gold_spans = 0
    total_pred_spans = 0
    exact_matches = 0

    for gold, pred in zip(gold_sequences, pred_sequences, strict=True):
        assert len(gold) == len(pred), "Gold and predicted tag lengths must match."
        total_toks += len(gold)
        correct_toks += sum(g == p for g, p in zip(gold, pred, strict=True))

        g_spans = extract_bio_spans(gold)
        p_spans = extract_bio_spans(pred)
        total_gold_spans += len(g_spans)
        total_pred_spans += len(p_spans)
        exact_matches += len(g_spans & p_spans)

    tok_acc = correct_toks / max(1, total_toks)
    prec = exact_matches / max(1, total_pred_spans)
    rec = exact_matches / max(1, total_gold_spans)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return MetricTrapComparison(
        token_accuracy=round(tok_acc, 4),
        strict_span_precision=round(prec, 4),
        strict_span_recall=round(rec, 4),
        strict_span_f1=round(f1, 4),
        gold_span_count=total_gold_spans,
        pred_span_count=total_pred_spans,
        exact_matches=exact_matches,
    )


def demonstrate_token_acc_vs_span_f1_trap() -> MetricTrapComparison:
    """Prove how partial/truncated multi-word entity spans inflate Token Accuracy (>80%) while scoring 0.0 Span F1."""
    gold = [
        ["O", "O", "O", "O", "B-ORG", "I-ORG", "O", "O", "O", "O", "O", "B-PER", "I-PER", "O", "O"],
        ["O", "O", "O", "B-ORG", "I-ORG", "I-ORG", "O", "O", "O", "O", "O", "O", "B-LOC", "I-LOC", "O"],
        ["O", "O", "O", "O", "O", "B-PER", "I-PER", "O", "O", "O", "B-ORG", "I-ORG", "O", "O", "O"],
    ]
    # Model nails every single O token and the first word (B-*) of every entity,
    # but drops the continuation I-* token (cutting multi-word entities in half!).
    pred_partial = [
        ["O", "O", "O", "O", "B-ORG", "O", "O", "O", "O", "O", "O", "B-PER", "O", "O", "O"],
        ["O", "O", "O", "B-ORG", "I-ORG", "O", "O", "O", "O", "O", "O", "O", "B-LOC", "O", "O"],
        ["O", "O", "O", "O", "O", "B-PER", "O", "O", "O", "O", "B-ORG", "O", "O", "O", "O"],
    ]
    return evaluate_ner_strict_span_vs_token(gold, pred_partial)


def _gather_word_emissions(
    subword_logits: torch.Tensor,
    first_subword_masks: list[list[bool]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather first-subword emissions into a padded (B, max_words, K) tensor + boolean word mask."""
    batch_size = subword_logits.shape[0]
    num_tags = subword_logits.shape[2]
    word_counts = [sum(m) for m in first_subword_masks]
    max_words = max(word_counts)

    word_emits = torch.zeros((batch_size, max_words, num_tags), dtype=subword_logits.dtype, device=subword_logits.device)
    word_mask = torch.zeros((batch_size, max_words), dtype=torch.bool, device=subword_logits.device)
    for b, fmask in enumerate(first_subword_masks):
        idx = [i for i, keep in enumerate(fmask) if keep]
        word_emits[b, : len(idx)] = subword_logits[b, idx]
        word_mask[b, : len(idx)] = True
    return word_emits, word_mask


def run_ner_crf_lab(
    config: NerCrfLabConfig | None = None,
) -> tuple[NerCrfLabReport, dict[str, Any]]:
    """Run the complete deterministic offline Station 07 Subword -100 + BERT + Linear-Chain CRF lab."""
    cfg = config or NerCrfLabConfig()
    set_deterministic_seed(cfg.seed)

    sentences = [words for words, _ in BILINGUAL_NER_CORPUS]
    tokenizer = train_ner_subword_tokenizer(sentences, vocab_size=cfg.vocab_size)
    actual_vocab = tokenizer.get_vocab_size()

    # 1. Subword -100 alignment across corpus + highlighted Arabic showcase
    aligned_batch = [
        align_labels_with_subwords(tokenizer, words, tags) for words, tags in BILINGUAL_NER_CORPUS
    ]
    ar_words, ar_tags = BILINGUAL_NER_CORPUS[0]
    ar_aligned = aligned_batch[0]
    subword_demo = SubwordAlignmentDemo(
        words=ar_words,
        word_labels=ar_tags,
        subword_tokens=ar_aligned["tokens"],
        word_ids=ar_aligned["word_ids"],
        aligned_label_ids=ar_aligned["aligned_label_ids"],
        num_ignored_positions=sum(1 for x in ar_aligned["aligned_label_ids"] if x == -100),
        has_split_word=len(ar_aligned["tokens"]) - 2 > len(ar_words),
    )

    # Pad subword inputs and word-level gold tags
    max_sub_len = max(len(item["input_ids"]) for item in aligned_batch)
    batch_size = len(aligned_batch)
    input_ids = torch.full((batch_size, max_sub_len), PAD_ID, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_sub_len), dtype=torch.long)
    first_masks: list[list[bool]] = []
    for b, item in enumerate(aligned_batch):
        seq_len = len(item["input_ids"])
        input_ids[b, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask[b, :seq_len] = 1
        first_masks.append(item["first_subword_mask"])

    max_words = max(len(tags) for _, tags in BILINGUAL_NER_CORPUS)
    gold_word_tags = torch.zeros((batch_size, max_words), dtype=torch.long)
    for b, (_, tags) in enumerate(BILINGUAL_NER_CORPUS):
        gold_word_tags[b, : len(tags)] = torch.tensor([LABEL2ID[t] for t in tags], dtype=torch.long)

    # 2. Offline BertForTokenClassification + LinearChainCRF
    bert_cfg = BertConfig(
        vocab_size=actual_vocab,
        hidden_size=cfg.hidden_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        intermediate_size=cfg.intermediate_size,
        max_position_embeddings=max(64, max_sub_len + 8),
        pad_token_id=PAD_ID,
        num_labels=len(BIO_LABELS),
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    encoder = BertForTokenClassification(bert_cfg)
    crf = LinearChainCRF(num_tags=len(BIO_LABELS), enforce_bio_constraints=True)

    # Verify mathematical exactness of Forward LogSumExp & Viterbi vs exhaustive brute-force
    bf_logz_diff, bf_vit_diff = verify_crf_exactness_bruteforce(crf)

    # 3. Compare unconstrained argmax vs BIO-constrained CRF on untrained noisy emissions
    encoder.eval()
    with torch.no_grad():
        init_logits = encoder(input_ids=input_ids, attention_mask=attention_mask).logits
        init_word_emits, word_mask = _gather_word_emissions(init_logits, first_masks)
        # Add realistic noisy emission perturbation emphasizing I-* confusion
        noise_gen = torch.Generator().manual_seed(cfg.seed + 7)
        noisy_emits = init_word_emits + 1.8 * torch.randn(init_word_emits.shape, generator=noise_gen)
        raw_argmax_ids = noisy_emits.argmax(dim=-1)
        word_lengths = word_mask.long().sum(dim=1).tolist()
        unconstrained_seqs = [
            [ID2LABEL[int(raw_argmax_ids[b, t].item())] for t in range(int(word_lengths[b]))]
            for b in range(batch_size)
        ]
        crf_paths_noisy, _ = crf.viterbi_decode(noisy_emits, word_mask)
        crf_seqs_noisy = [[ID2LABEL[idx] for idx in path] for path in crf_paths_noisy]

    unconstrained_violations = count_illegal_bio_transitions(unconstrained_seqs)
    crf_violations = count_illegal_bio_transitions(crf_seqs_noisy)
    block_rate = 100.0 * (1.0 - crf_violations / max(1, unconstrained_violations))

    # 4. Jointly train BertForTokenClassification + LinearChainCRF (deterministic CPU steps)
    encoder.train()
    crf.train()
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(crf.parameters()),
        lr=cfg.learning_rate,
        weight_decay=1e-3,
    )
    loss_history: list[float] = []
    for _ in range(cfg.train_steps):
        optimizer.zero_grad()
        sub_logits = encoder(input_ids=input_ids, attention_mask=attention_mask).logits
        word_emits, w_mask = _gather_word_emissions(sub_logits, first_masks)
        loss = crf(word_emits, gold_word_tags, w_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(crf.parameters()), 2.0)
        optimizer.step()
        loss_history.append(round(float(loss.item()), 4))

    # Evaluate trained BERT+CRF with strict Entity Span F1
    encoder.eval()
    crf.eval()
    with torch.no_grad():
        final_logits = encoder(input_ids=input_ids, attention_mask=attention_mask).logits
        final_emits, w_mask = _gather_word_emissions(final_logits, first_masks)
        trained_paths, _ = crf.viterbi_decode(final_emits, w_mask)
        trained_seqs = [[ID2LABEL[idx] for idx in path] for path in trained_paths]

    gold_seqs = [tags for _, tags in BILINGUAL_NER_CORPUS]
    trained_eval = evaluate_ner_strict_span_vs_token(gold_seqs, trained_seqs)
    assert count_illegal_bio_transitions(trained_seqs) == 0

    metric_trap = demonstrate_token_acc_vs_span_f1_trap()

    _, eff_trans, _ = crf.effective_parameters()
    trans_np = eff_trans.detach().cpu().numpy()

    report = NerCrfLabReport(
        vocab_actual_size=actual_vocab,
        subword_demo=subword_demo,
        crf_log_partition_bruteforce_diff=round(bf_logz_diff, 7),
        crf_viterbi_bruteforce_score_diff=round(bf_vit_diff, 7),
        initial_crf_loss=loss_history[0],
        final_crf_loss=loss_history[-1],
        unconstrained_illegal_transitions=unconstrained_violations,
        crf_illegal_transitions=crf_violations,
        illegal_transition_block_rate=round(block_rate, 2),
        trained_crf_token_accuracy=trained_eval.token_accuracy,
        trained_crf_strict_span_f1=trained_eval.strict_span_f1,
        metric_trap=metric_trap,
    )
    artifacts = {
        "transition_matrix": trans_np,
        "allowed_trans_mask": crf.allowed_trans.detach().cpu().numpy(),
        "loss_history": loss_history,
    }
    return report, artifacts


def plot_ner_crf_diagnostics(
    report: NerCrfLabReport,
    artifacts: dict[str, Any],
    out_path: str | Path | None = None,
) -> matplotlib.figure.Figure:
    """Plot CRF transition matrix heatmap + Token Acc vs Strict Span F1 trap + Illegal BIO violations."""
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7), dpi=130)
    fig.suptitle(
        "Station 07 Diagnostics: BIO-Constrained Linear-Chain CRF & Strict Entity Span F1 vs Token Accuracy",
        fontsize=11.5,
        fontweight="bold",
    )

    # Panel 1: CRF Transition Matrix Heatmap
    ax0 = axes[0]
    trans = artifacts["transition_matrix"]
    allowed = artifacts["allowed_trans_mask"].astype(bool)
    masked_trans = np.ma.masked_where(~allowed, trans)
    cmap = plt.cm.coolwarm.with_extremes(bad="#111827")
    im = ax0.imshow(masked_trans, cmap=cmap, aspect="auto")
    ax0.set_xticks(range(len(BIO_LABELS)))
    ax0.set_yticks(range(len(BIO_LABELS)))
    ax0.set_xticklabels(BIO_LABELS, rotation=40, ha="right", fontsize=8)
    ax0.set_yticklabels(BIO_LABELS, fontsize=8)
    ax0.set_xlabel("Next Tag (y_t)")
    ax0.set_ylabel("Previous Tag (y_{t-1})")
    ax0.set_title("CRF Transition Matrix T[i, j]\n(Black = Blocked Illegal BIO -1e4)")
    for i in range(len(BIO_LABELS)):
        for j in range(len(BIO_LABELS)):
            txt = "X" if not allowed[i, j] else f"{trans[i, j]:.2f}"
            color = "#f87171" if not allowed[i, j] else "#111827"
            ax0.text(j, i, txt, ha="center", va="center", fontsize=7, color=color, fontweight="bold")
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)

    # Panel 2: Token Accuracy vs Strict Entity Span F1 Trap
    ax1 = axes[1]
    categories = ["Truncated Spans\n(Metric Trap)", "Trained\nBERT + CRF"]
    tok_vals = [report.metric_trap.token_accuracy * 100.0, report.trained_crf_token_accuracy * 100.0]
    f1_vals = [report.metric_trap.strict_span_f1 * 100.0, report.trained_crf_strict_span_f1 * 100.0]
    x = np.arange(len(categories))
    w = 0.34
    b1 = ax1.bar(x - w / 2, tok_vals, width=w, color="#f59e0b", label="Token Accuracy (%)")
    b2 = ax1.bar(x + w / 2, f1_vals, width=w, color="#2563eb", label="Strict Entity Span F1 (%)")
    for bar, val in zip(b1, tok_vals, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5)
    for bar, val in zip(b2, f1_vals, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("Metric Trap: Inflated Token Acc\nvs Exact Entity Span F1")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 3: Illegal BIO Violations & CRF Training NLL Curve
    ax2 = axes[2]
    loss_hist = artifacts["loss_history"]
    steps = list(range(1, len(loss_hist) + 1))
    ax2.plot(steps, loss_hist, color="#16a34a", linewidth=2.2, marker="o", markersize=3.5, label="CRF NLL Loss")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("CRF Negative Log-Likelihood", color="#15803d")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.set_title(
        f"BERT+CRF Convergence & BIO Guard\n"
        f"(Unconstrained Violations={report.unconstrained_illegal_transitions} -> CRF={report.crf_illegal_transitions})"
    )
    ax2.text(
        0.96,
        0.84,
        f"Unconstrained Argmax:\n  {report.unconstrained_illegal_transitions} illegal BIO edges\n"
        f"Constrained CRF Viterbi:\n  {report.crf_illegal_transitions} illegal BIO edges (100% blocked)",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fef2f2", "edgecolor": "#dc2626"},
    )
    ax2.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=140, bbox_inches="tight")
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Station 07 Offline Subword -100 + BERT+CRF NER Lab.")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG output path for diagnostic plots.")
    args = parser.parse_args()

    report, artifacts = run_ner_crf_lab()
    print(f"WordPiece Vocab Size               : {report.vocab_actual_size}")
    print(
        f"Arabic Subword Alignment           : {len(report.subword_demo.words)} words -> "
        f"{len(report.subword_demo.subword_tokens)} subwords | -100 ignored={report.subword_demo.num_ignored_positions}"
    )
    print(
        f"CRF Exactness vs Brute-Force (T=4) : logZ diff={report.crf_log_partition_bruteforce_diff} | "
        f"Viterbi diff={report.crf_viterbi_bruteforce_score_diff}"
    )
    print(
        f"BIO Illegal Transitions            : Unconstrained={report.unconstrained_illegal_transitions} -> "
        f"CRF={report.crf_illegal_transitions} ({report.illegal_transition_block_rate:.1f}% blocked)"
    )
    print(
        f"BERT+CRF Training Convergence      : Loss {report.initial_crf_loss} -> {report.final_crf_loss} | "
        f"Strict Span F1={report.trained_crf_strict_span_f1:.3f}"
    )
    print(
        f"Metric Trap (Truncated Spans)      : Token Acc={report.metric_trap.token_accuracy:.1%} vs "
        f"Strict Span F1={report.metric_trap.strict_span_f1:.1%}"
    )
    if args.out:
        matplotlib.use("Agg")
        fig = plot_ner_crf_diagnostics(report, artifacts, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
