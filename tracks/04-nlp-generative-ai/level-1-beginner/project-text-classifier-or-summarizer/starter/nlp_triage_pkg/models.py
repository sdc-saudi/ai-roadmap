"""Sparse Char(3-5)+Word TF-IDF + LogisticRegression vs Offline BertForSequenceClassification + SafeTensors."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file, save_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import BertConfig, BertForSequenceClassification

from .dataset_and_norm import INTENT_LABELS, LABEL_TO_ID, TriageSample, normalize_arabic_for_triage

torch.set_num_threads(1)

SPECIAL_TOKENS: list[str] = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]


class SparseTriageResult(BaseModel):
    """Metrics for the Char(3-5)+Word TF-IDF + LogisticRegression baseline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    val_macro_f1: float = Field(ge=0.0, le=1.0)
    locked_test_accuracy: float = Field(ge=0.0, le=1.0)
    locked_test_macro_f1: float = Field(ge=0.0, le=1.0)
    locked_test_micro_f1: float = Field(ge=0.0, le=1.0)
    per_class_f1: dict[str, float]


class BertCheckpointArtifact(BaseModel):
    """SafeTensors checkpoint manifest with SHA-256 hash and exact logit reload verification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    filename: str
    sha256: str
    num_params: int = Field(ge=1)
    reload_max_logit_diff: float = Field(ge=0.0)
    logit_reload_exact: bool


class BertTriageTrainerResult(BaseModel):
    """Metrics and SafeTensors artifact for compact offline BertForSequenceClassification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    vocab_size: int = Field(ge=64)
    best_epoch: int = Field(ge=1)
    best_val_macro_f1: float = Field(ge=0.0, le=1.0)
    locked_test_accuracy: float = Field(ge=0.0, le=1.0)
    locked_test_macro_f1: float = Field(ge=0.0, le=1.0)
    locked_test_micro_f1: float = Field(ge=0.0, le=1.0)
    per_class_f1: dict[str, float]
    checkpoint: BertCheckpointArtifact


@dataclass
class FittedSparseModel:
    """Trained sparse pipeline and summary result."""

    pipeline: Pipeline
    result: SparseTriageResult

    def predict_labels(self, texts: list[str]) -> list[str]:
        normed = [normalize_arabic_for_triage(t) for t in texts]
        return [str(x) for x in self.pipeline.predict(normed)]


@dataclass
class FittedBertModel:
    """Trained offline BertForSequenceClassification, local BPE tokenizer, and metrics."""

    model: BertForSequenceClassification
    tokenizer: Tokenizer
    max_len: int
    result: BertTriageTrainerResult

    def predict_labels(self, texts: list[str]) -> list[str]:
        ids, mask = encode_bert_batch(self.tokenizer, texts, max_len=self.max_len)
        self.model.eval()
        with torch.inference_mode():
            logits = self.model(input_ids=ids, attention_mask=mask).logits
            pred_ids = logits.argmax(dim=-1).tolist()
        return [INTENT_LABELS[i] for i in pred_ids]


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a saved checkpoint file."""
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def train_local_bpe_tokenizer(texts: list[str], vocab_size: int = 384) -> Tokenizer:
    """Train a local offline Rust Unicode Metaspace BPE tokenizer (avoids Arabic UTF-8 byte inflation)."""
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=SPECIAL_TOKENS,
        show_progress=False,
    )
    tok.train_from_iterator([normalize_arabic_for_triage(t) for t in texts], trainer=trainer)
    return tok


def encode_bert_batch(
    tokenizer: Tokenizer,
    texts: list[str],
    *,
    max_len: int = 44,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode normalized texts into padded (input_ids, attention_mask) tensors for BertForSequenceClassification."""
    pad_id, cls_id, sep_id = 0, 2, 3
    input_ids = torch.full((len(texts), max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((len(texts), max_len), dtype=torch.long)
    for row, txt in enumerate(texts):
        ids = tokenizer.encode(normalize_arabic_for_triage(txt)).ids[: max_len - 2]
        seq = [cls_id, *ids, sep_id]
        n = len(seq)
        input_ids[row, :n] = torch.tensor(seq, dtype=torch.long)
        attn_mask[row, :n] = 1
    return input_ids, attn_mask


def _per_class_f1_dict(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    vals = f1_score(y_true, y_pred, labels=list(INTENT_LABELS), average=None, zero_division=0)
    return {lbl: round(float(v), 4) for lbl, v in zip(INTENT_LABELS, vals, strict=True)}


def train_and_eval_sparse_baseline(
    train_samples: list[TriageSample],
    val_samples: list[TriageSample],
    test_samples: list[TriageSample],
    *,
    seed: int = 42,
) -> FittedSparseModel:
    """Fit Char(3-5)+Word TF-IDF + LogisticRegression baseline on normalized bilingual texts."""
    pipeline = Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                    ]
                ),
            ),
            ("clf", LogisticRegression(max_iter=500, random_state=seed)),
        ]
    )
    x_tr = [s.normalized_text for s in train_samples]
    y_tr = [s.label for s in train_samples]
    pipeline.fit(x_tr, y_tr)

    val_preds = [str(p) for p in pipeline.predict([s.normalized_text for s in val_samples])]
    val_macro = round(float(f1_score([s.label for s in val_samples], val_preds, average="macro")), 4)

    te_y = [s.label for s in test_samples]
    te_preds = [str(p) for p in pipeline.predict([s.normalized_text for s in test_samples])]
    res = SparseTriageResult(
        val_macro_f1=val_macro,
        locked_test_accuracy=round(float(accuracy_score(te_y, te_preds)), 4),
        locked_test_macro_f1=round(float(f1_score(te_y, te_preds, average="macro")), 4),
        locked_test_micro_f1=round(float(f1_score(te_y, te_preds, average="micro")), 4),
        per_class_f1=_per_class_f1_dict(te_y, te_preds),
    )
    return FittedSparseModel(pipeline=pipeline, result=res)


def build_compact_bert_classifier(vocab_size: int, seed: int = 42) -> BertForSequenceClassification:
    """Instantiate compact offline BertForSequenceClassification from explicit BertConfig (zero network)."""
    torch.manual_seed(seed)
    cfg = BertConfig(
        vocab_size=vocab_size,
        hidden_size=48,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=64,
        type_vocab_size=2,
        pad_token_id=0,
        hidden_dropout_prob=0.05,
        attention_probs_dropout_prob=0.05,
        num_labels=len(INTENT_LABELS),
    )
    return BertForSequenceClassification(cfg)


def train_and_eval_offline_bert(
    train_samples: list[TriageSample],
    val_samples: list[TriageSample],
    test_samples: list[TriageSample],
    *,
    checkpoint_dir: Path,
    vocab_size: int = 384,
    max_len: int = 44,
    epochs: int = 18,
    batch_size: int = 32,
    lr: float = 6e-3,
    seed: int = 42,
) -> FittedBertModel:
    """Train compact offline BertForSequenceClassification with AdamW + SafeTensors save/reload parity."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    tokenizer = train_local_bpe_tokenizer([s.text for s in train_samples], vocab_size=vocab_size)
    actual_vocab = tokenizer.get_vocab_size()
    model = build_compact_bert_classifier(actual_vocab, seed=seed)

    tr_ids, tr_mask = encode_bert_batch(tokenizer, [s.text for s in train_samples], max_len=max_len)
    tr_y = torch.tensor([LABEL_TO_ID[s.label] for s in train_samples], dtype=torch.long)

    val_ids, val_mask = encode_bert_batch(tokenizer, [s.text for s in val_samples], max_len=max_len)
    val_y = [s.label for s in val_samples]

    te_ids, te_mask = encode_bert_batch(tokenizer, [s.text for s in test_samples], max_len=max_len)
    te_y = [s.label for s in test_samples]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = "bert_bilingual_triage_best.safetensors"
    ckpt_path = checkpoint_dir / ckpt_name

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 1
    n_train = len(train_samples)
    val_y_tensor = torch.tensor([LABEL_TO_ID[s.label] for s in val_samples], dtype=torch.long)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=torch.Generator().manual_seed(seed + epoch))
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=tr_ids[idx], attention_mask=tr_mask[idx], labels=tr_y[idx])
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

        model.eval()
        with torch.inference_mode():
            val_out = model(input_ids=val_ids, attention_mask=val_mask, labels=val_y_tensor)
            val_loss = float(val_out.loss.item())
            val_preds_idx = val_out.logits.argmax(dim=-1).tolist()
        val_preds = [INTENT_LABELS[i] for i in val_preds_idx]
        val_f1 = float(f1_score(val_y, val_preds, average="macro"))
        if val_f1 > best_val_f1 or (abs(val_f1 - best_val_f1) < 1e-6 and val_loss < best_val_loss):
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            # Save contiguous CPU tensors via SafeTensors (safe zero-pickle serialization)
            state_cpu = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
            save_file(state_cpu, str(ckpt_path))

    # Reload best weights into a fresh model instance and verify exact logit parity
    model.load_state_dict(load_file(str(ckpt_path), device="cpu"))
    model.eval()
    reloaded = build_compact_bert_classifier(actual_vocab, seed=seed + 999)
    reloaded.load_state_dict(load_file(str(ckpt_path), device="cpu"))
    reloaded.eval()

    with torch.inference_mode():
        logits_a = model(input_ids=te_ids, attention_mask=te_mask).logits
        logits_b = reloaded(input_ids=te_ids, attention_mask=te_mask).logits
        max_diff = float((logits_a - logits_b).abs().max().item())
        exact = bool(torch.allclose(logits_a, logits_b, atol=1e-6, rtol=1e-5))
        te_preds = [INTENT_LABELS[i] for i in logits_a.argmax(dim=-1).tolist()]

    num_params = sum(p.numel() for p in model.parameters())
    artifact = BertCheckpointArtifact(
        filename=ckpt_name,
        sha256=compute_file_sha256(ckpt_path),
        num_params=num_params,
        reload_max_logit_diff=max_diff,
        logit_reload_exact=exact,
    )
    res = BertTriageTrainerResult(
        vocab_size=actual_vocab,
        best_epoch=best_epoch,
        best_val_macro_f1=round(best_val_f1, 4),
        locked_test_accuracy=round(float(accuracy_score(te_y, te_preds)), 4),
        locked_test_macro_f1=round(float(f1_score(te_y, te_preds, average="macro")), 4),
        locked_test_micro_f1=round(float(f1_score(te_y, te_preds, average="micro")), 4),
        per_class_f1=_per_class_f1_dict(te_y, te_preds),
        checkpoint=artifact,
    )
    return FittedBertModel(model=reloaded, tokenizer=tokenizer, max_len=max_len, result=res)
