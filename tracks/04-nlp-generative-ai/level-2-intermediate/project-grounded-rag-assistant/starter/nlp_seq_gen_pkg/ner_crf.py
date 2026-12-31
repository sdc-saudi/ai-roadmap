"""Stage 1: Bilingual Arabic/English BertForTokenClassification + PyTorch Linear-Chain CRF & Strict Span F1."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict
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

# Bilingual Arabic/English grounded document corpus with gold BIO entity annotations
BILINGUAL_DOC_NER_CORPUS: list[dict[str, Any]] = [
    {
        "doc_id": "DOC-01",
        "words": ["أطلقت", "أرامكو", "السعودية", "مشروعاً", "للذكاء", "في", "الرياض"],
        "labels": ["O", "B-ORG", "I-ORG", "O", "O", "O", "B-LOC"],
    },
    {
        "doc_id": "DOC-02",
        "words": ["أعلنت", "سدايا", "معايير", "البيانات", "في", "جدة", "والرياض"],
        "labels": ["O", "B-ORG", "O", "O", "O", "B-LOC", "B-LOC"],
    },
    {
        "doc_id": "DOC-03",
        "words": ["قاد", "خالد", "العتيبي", "فريق", "الأبحاث", "في", "جامعة", "الملك", "سعود"],
        "labels": ["O", "B-PER", "I-PER", "O", "O", "O", "B-ORG", "I-ORG", "I-ORG"],
    },
    {
        "doc_id": "DOC-04",
        "words": ["زارت", "سارة", "المنصور", "مقر", "شركة", "علم", "في", "الدمام"],
        "labels": ["O", "B-PER", "I-PER", "O", "B-ORG", "I-ORG", "O", "B-LOC"],
    },
    {
        "doc_id": "DOC-05",
        "words": ["تعاون", "طارق", "الغامدي", "مع", "أرامكو", "السعودية", "في", "الظهران"],
        "labels": ["O", "B-PER", "I-PER", "O", "B-ORG", "I-ORG", "O", "B-LOC"],
    },
    {
        "doc_id": "DOC-06",
        "words": ["SDAIA", "published", "Arabic", "benchmarks", "in", "Riyadh", "and", "NEOM"],
        "labels": ["B-ORG", "O", "O", "O", "O", "B-LOC", "O", "B-LOC"],
    },
    {
        "doc_id": "DOC-07",
        "words": ["Sarah", "Almansoor", "joined", "Saudi", "Aramco", "in", "Dhahran"],
        "labels": ["B-PER", "I-PER", "O", "B-ORG", "I-ORG", "O", "B-LOC"],
    },
    {
        "doc_id": "DOC-08",
        "words": ["Faisal", "Alharbi", "built", "CRF", "models", "at", "KAUST", "in", "Thuwal"],
        "labels": ["B-PER", "I-PER", "O", "O", "O", "O", "B-ORG", "O", "B-LOC"],
    },
    {
        "doc_id": "DOC-09",
        "words": ["Noura", "Alqahtani", "leads", "NLP", "teams", "at", "Saudi", "Data", "Center"],
        "labels": ["B-PER", "I-PER", "O", "O", "O", "O", "B-ORG", "I-ORG", "I-ORG"],
    },
    {
        "doc_id": "DOC-10",
        "words": ["أشرف", "فيصل", "الحربي", "على", "نظام", "التوثيق", "في", "مكة", "المكرمة"],
        "labels": ["O", "B-PER", "I-PER", "O", "O", "O", "O", "B-LOC", "I-LOC"],
    },
]


class SubwordAlignmentCheck(BaseModel):
    """Verification payload proving Rust tokenizers word_ids() aligns subwords with -100 ignore_index."""

    model_config = ConfigDict(extra="forbid")

    words: list[str]
    word_labels: list[str]
    subword_tokens: list[str]
    word_ids: list[int | None]
    aligned_label_ids: list[int]
    ignored_positions: int
    has_split_word: bool


class NerCrfStageResult(BaseModel):
    """Structured Stage 1 evaluation summary for bilingual BertForTokenClassification + Linear-Chain CRF."""

    model_config = ConfigDict(extra="forbid")

    vocab_size: int
    num_documents: int
    initial_crf_loss: float
    final_crf_loss: float
    unconstrained_illegal_transitions: int
    crf_illegal_transitions: int
    strict_span_precision: float
    strict_span_recall: float
    strict_span_f1: float
    extracted_entities_by_doc: dict[str, list[str]]
    alignment_check: SubwordAlignmentCheck


def train_wordpiece_tokenizer(corpus: list[dict[str, Any]], vocab_size: int = 144) -> Tokenizer:
    """Train a compact offline Rust WordPiece tokenizer that splits unseen/rare Arabic stems into subwords."""
    tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    trainer = WordPieceTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=SPECIAL_TOKENS,
        continuing_subword_prefix="##",
        show_progress=False,
    )
    tokenizer.train_from_iterator((" ".join(item["words"]) for item in corpus), trainer=trainer)
    return tokenizer


def align_word_labels_to_subwords(
    tokenizer: Tokenizer,
    words: list[str],
    word_labels: list[str],
) -> dict[str, Any]:
    """Align word-level BIO labels to WordPiece subwords with -100 on [CLS], [SEP], and continuation pieces."""
    enc = tokenizer.encode(words, is_pretokenized=True)
    input_ids = [CLS_ID, *enc.ids, SEP_ID]
    tokens = ["[CLS]", *enc.tokens, "[SEP]"]
    word_ids: list[int | None] = [None, *enc.word_ids, None]

    aligned_labels: list[int] = []
    seen_word_ids: set[int] = set()
    first_subword_positions: list[int] = []
    for pos, wid in enumerate(word_ids):
        if wid is None or wid in seen_word_ids:
            aligned_labels.append(-100)
        else:
            seen_word_ids.add(wid)
            aligned_labels.append(LABEL2ID[word_labels[wid]])
            first_subword_positions.append(pos)

    has_split = len(enc.tokens) > len(words)
    return {
        "input_ids": input_ids,
        "tokens": tokens,
        "word_ids": word_ids,
        "aligned_labels": aligned_labels,
        "first_subword_positions": first_subword_positions,
        "has_split_word": has_split,
    }


def is_legal_bio_transition(prev_label: str, next_label: str) -> bool:
    """Return True iff BIO transition prev_label -> next_label is valid."""
    if next_label.startswith("I-"):
        entity_type = next_label[2:]
        return prev_label in (f"B-{entity_type}", f"I-{entity_type}")
    return True


def count_illegal_bio_transitions(label_seq: list[str]) -> int:
    """Count illegal BIO transitions (including starting a sequence with I-X)."""
    if not label_seq:
        return 0
    illegal = 1 if label_seq[0].startswith("I-") else 0
    for prev_lbl, curr_lbl in zip(label_seq[:-1], label_seq[1:], strict=True):
        if not is_legal_bio_transition(prev_lbl, curr_lbl):
            illegal += 1
    return illegal


def extract_bio_spans(label_seq: list[str]) -> set[tuple[str, int, int]]:
    """Extract strict entity spans (entity_type, start_idx, end_idx_exclusive) from BIO labels."""
    spans: set[tuple[str, int, int]] = set()
    active_type: str | None = None
    active_start = -1
    for idx, tag in enumerate(label_seq):
        if tag.startswith("B-"):
            if active_type is not None:
                spans.add((active_type, active_start, idx))
            active_type = tag[2:]
            active_start = idx
        elif tag.startswith("I-"):
            etype = tag[2:]
            if active_type != etype:
                if active_type is not None:
                    spans.add((active_type, active_start, idx))
                active_type = etype
                active_start = idx
        else:
            if active_type is not None:
                spans.add((active_type, active_start, idx))
                active_type = None
    if active_type is not None:
        spans.add((active_type, active_start, len(label_seq)))
    return spans


def compute_strict_span_f1(
    gold_seqs: list[list[str]],
    pred_seqs: list[list[str]],
) -> tuple[float, float, float]:
    """Compute strict entity-level precision, recall, and F1 (seqeval semantics)."""
    tp = fp = fn = 0
    for gold, pred in zip(gold_seqs, pred_seqs, strict=True):
        g_spans = extract_bio_spans(gold)
        p_spans = extract_bio_spans(pred)
        tp += len(g_spans & p_spans)
        fp += len(p_spans - g_spans)
        fn += len(g_spans - p_spans)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2.0 * precision * recall) / max(precision + recall, 1e-12)
    return float(precision), float(recall), float(f1)


class LinearChainCRF(nn.Module):
    """PyTorch Linear-Chain CRF with exact LogSumExp forward algorithm, Viterbi decoding, and BIO legality mask."""

    def __init__(self, num_tags: int = len(BIO_LABELS), illegal_penalty: float = -1e4) -> None:
        super().__init__()
        self.num_tags = num_tags
        self.start_transitions = nn.Parameter(torch.zeros(num_tags))
        self.end_transitions = nn.Parameter(torch.zeros(num_tags))
        self.transitions = nn.Parameter(torch.zeros(num_tags, num_tags))

        start_mask = torch.zeros(num_tags)
        trans_mask = torch.zeros(num_tags, num_tags)
        for j, nxt in enumerate(BIO_LABELS):
            if nxt.startswith("I-"):
                start_mask[j] = illegal_penalty
            for i, prv in enumerate(BIO_LABELS):
                if not is_legal_bio_transition(prv, nxt):
                    trans_mask[i, j] = illegal_penalty
        self.register_buffer("start_bio_mask", start_mask)
        self.register_buffer("trans_bio_mask", trans_mask)

    def _effective_start(self) -> torch.Tensor:
        return self.start_transitions + self.start_bio_mask

    def _effective_trans(self) -> torch.Tensor:
        return self.transitions + self.trans_bio_mask

    def _compute_log_partition(self, emissions: torch.Tensor) -> torch.Tensor:
        """Exact forward LogSumExp over sequence length T: emissions shape [T, C]."""
        trans = self._effective_trans()
        alpha = self._effective_start() + emissions[0]
        for t in range(1, emissions.shape[0]):
            scores = alpha.unsqueeze(1) + trans + emissions[t].unsqueeze(0)
            alpha = torch.logsumexp(scores, dim=0)
        return torch.logsumexp(alpha + self.end_transitions, dim=0)

    def _compute_gold_score(self, emissions: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        trans = self._effective_trans()
        score = self._effective_start()[tags[0]] + emissions[0, tags[0]]
        for t in range(1, emissions.shape[0]):
            score = score + trans[tags[t - 1], tags[t]] + emissions[t, tags[t]]
        return score + self.end_transitions[tags[-1]]

    def neg_log_likelihood(self, emissions: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        return self._compute_log_partition(emissions) - self._compute_gold_score(emissions, tags)

    @torch.no_grad()
    def viterbi_decode(self, emissions: torch.Tensor) -> list[int]:
        """Exact Viterbi MAP decoding guaranteeing 0 illegal BIO transitions."""
        trans = self._effective_trans()
        seq_len = emissions.shape[0]
        viterbi = self._effective_start() + emissions[0]
        backpointers: list[torch.Tensor] = []
        for t in range(1, seq_len):
            scores = viterbi.unsqueeze(1) + trans
            best_prev_scores, best_prev_ids = torch.max(scores, dim=0)
            viterbi = best_prev_scores + emissions[t]
            backpointers.append(best_prev_ids)

        last_tag = int(torch.argmax(viterbi + self.end_transitions).item())
        path = [last_tag]
        for bp in reversed(backpointers):
            last_tag = int(bp[last_tag].item())
            path.append(last_tag)
        path.reverse()
        return path


class BertCrfTokenTagger(nn.Module):
    """Offline compact BertForTokenClassification paired with LinearChainCRF for bilingual NER."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 48,
        num_hidden_layers: int = 2,
        num_attention_heads: int = 4,
        intermediate_size: int = 128,
    ) -> None:
        super().__init__()
        bert_cfg = BertConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            num_labels=len(BIO_LABELS),
            pad_token_id=PAD_ID,
            max_position_embeddings=64,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
        self.encoder = BertForTokenClassification(bert_cfg)
        self.crf = LinearChainCRF(num_tags=len(BIO_LABELS))

    def word_emissions(self, input_ids: torch.Tensor, first_subword_positions: list[int]) -> torch.Tensor:
        """Compute [num_words, num_labels] emissions gathered strictly from first subword of each word."""
        attn_mask = (input_ids != PAD_ID).long()
        logits = self.encoder(input_ids=input_ids, attention_mask=attn_mask).logits[0]
        idx = torch.tensor(first_subword_positions, dtype=torch.long)
        return logits.index_select(0, idx)

    def batch_emissions(
        self,
        batch_input_ids: torch.Tensor,
        batch_attention_mask: torch.Tensor,
        first_positions_list: list[list[int]],
    ) -> list[torch.Tensor]:
        """Single batched BERT forward pass returning per-document [num_words, num_labels] emissions."""
        all_logits = self.encoder(input_ids=batch_input_ids, attention_mask=batch_attention_mask).logits
        return [
            all_logits[b_idx].index_select(0, torch.tensor(positions, dtype=torch.long))
            for b_idx, positions in enumerate(first_positions_list)
        ]


def run_ner_crf_stage(
    seed: int = 42,
    vocab_size: int = 176,
    train_steps: int = 45,
    lr: float = 1.5e-2,
) -> tuple[NerCrfStageResult, BertCrfTokenTagger, Tokenizer, list[dict[str, Any]]]:
    """Train & evaluate compact offline BertForTokenClassification + LinearChainCRF on bilingual corpus."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    tokenizer = train_wordpiece_tokenizer(BILINGUAL_DOC_NER_CORPUS, vocab_size=vocab_size)
    actual_vocab = tokenizer.get_vocab_size()

    encoded_docs = [
        {
            "doc_id": item["doc_id"],
            "words": item["words"],
            "labels": item["labels"],
            **align_word_labels_to_subwords(tokenizer, item["words"], item["labels"]),
        }
        for item in BILINGUAL_DOC_NER_CORPUS
    ]

    # Pre-pad single batch tensor [B, max_len] for fast vectorized CPU training
    max_len = max(len(d["input_ids"]) for d in encoded_docs)
    batch_ids = torch.full((len(encoded_docs), max_len), PAD_ID, dtype=torch.long)
    batch_mask = torch.zeros((len(encoded_docs), max_len), dtype=torch.long)
    first_positions_list: list[list[int]] = []
    gold_tag_tensors: list[torch.Tensor] = []
    for b_idx, doc in enumerate(encoded_docs):
        seq_len = len(doc["input_ids"])
        batch_ids[b_idx, :seq_len] = torch.tensor(doc["input_ids"], dtype=torch.long)
        batch_mask[b_idx, :seq_len] = 1
        first_positions_list.append(doc["first_subword_positions"])
        gold_tag_tensors.append(torch.tensor([LABEL2ID[lbl] for lbl in doc["labels"]], dtype=torch.long))

    # Pick a document where at least one word splits into subwords to prove -100 alignment
    split_demo_doc = next((d for d in encoded_docs if d["has_split_word"]), encoded_docs[0])
    alignment_check = SubwordAlignmentCheck(
        words=split_demo_doc["words"],
        word_labels=split_demo_doc["labels"],
        subword_tokens=split_demo_doc["tokens"],
        word_ids=split_demo_doc["word_ids"],
        aligned_label_ids=split_demo_doc["aligned_labels"],
        ignored_positions=sum(1 for x in split_demo_doc["aligned_labels"] if x == -100),
        has_split_word=bool(split_demo_doc["has_split_word"]),
    )

    model = BertCrfTokenTagger(vocab_size=actual_vocab)

    # Measure unconstrained argmax illegal BIO transitions on random initial emissions before CRF
    model.eval()
    unconstrained_illegal = 0
    with torch.no_grad():
        for em in model.batch_emissions(batch_ids, batch_mask, first_positions_list):
            raw_pred = [ID2LABEL[int(i)] for i in torch.argmax(em, dim=-1).tolist()]
            unconstrained_illegal += count_illegal_bio_transitions(raw_pred)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    initial_loss = 0.0
    final_loss = 0.0
    model.train()
    for step in range(train_steps):
        optimizer.zero_grad()
        emissions_list = model.batch_emissions(batch_ids, batch_mask, first_positions_list)
        total_loss = torch.stack(
            [model.crf.neg_log_likelihood(em, gold) for em, gold in zip(emissions_list, gold_tag_tensors, strict=True)]
        ).mean()
        if step == 0:
            initial_loss = float(total_loss.item())
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        final_loss = float(total_loss.item())

    model.eval()
    gold_seqs: list[list[str]] = []
    pred_seqs: list[list[str]] = []
    crf_illegal = 0
    extracted_by_doc: dict[str, list[str]] = {}
    with torch.no_grad():
        eval_emissions = model.batch_emissions(batch_ids, batch_mask, first_positions_list)
        for doc, em in zip(encoded_docs, eval_emissions, strict=True):
            pred_ids = model.crf.viterbi_decode(em)
            pred_lbls = [ID2LABEL[i] for i in pred_ids]
            gold_seqs.append(doc["labels"])
            pred_seqs.append(pred_lbls)
            crf_illegal += count_illegal_bio_transitions(pred_lbls)

            spans = sorted(extract_bio_spans(pred_lbls), key=lambda s: s[1])
            extracted_by_doc[doc["doc_id"]] = [
                f"{etype}:{' '.join(doc['words'][start:end])}" for etype, start, end in spans
            ]

    prec, rec, f1 = compute_strict_span_f1(gold_seqs, pred_seqs)
    result = NerCrfStageResult(
        vocab_size=actual_vocab,
        num_documents=len(encoded_docs),
        initial_crf_loss=round(initial_loss, 4),
        final_crf_loss=round(final_loss, 4),
        unconstrained_illegal_transitions=unconstrained_illegal,
        crf_illegal_transitions=crf_illegal,
        strict_span_precision=round(prec, 4),
        strict_span_recall=round(rec, 4),
        strict_span_f1=round(f1, 4),
        extracted_entities_by_doc=extracted_by_doc,
        alignment_check=alignment_check,
    )
    return result, model, tokenizer, encoded_docs
