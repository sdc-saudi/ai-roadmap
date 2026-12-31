#!/usr/bin/env python3
"""Track 04 / Station 02: Sparse TF-IDF (Char+Word) + Monroe Log-Odds vs Contextual BertModel Representations."""

from __future__ import annotations

import argparse
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import BertConfig, BertModel

torch.set_num_threads(1)

CLASS_NAMES: tuple[str, ...] = ("fintech_payments", "cloud_infra", "healthcare_clinic")
ALEF_YEH_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
TOKEN_RE = re.compile(r"[\u0600-\u06FF]+|[a-z0-9_]+")


class SparseComparisonResult(BaseModel):
    """Comparison of word-only vs char(3-5)+word TF-IDF with calibrated LogisticRegression."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    word_only_accuracy: float = Field(ge=0.0, le=1.0)
    word_only_macro_f1: float = Field(ge=0.0, le=1.0)
    char_word_accuracy: float = Field(ge=0.0, le=1.0)
    char_word_macro_f1: float = Field(ge=0.0, le=1.0)
    macro_f1_gain: float
    train_size: int = Field(ge=1)
    test_size: int = Field(ge=1)


class MonroeTermScore(BaseModel):
    """Top discriminative term from Monroe Log-Odds with informative Dirichlet prior."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    class_name: str
    term: str
    z_score: float
    count_in_class: int = Field(ge=0)
    count_in_other: int = Field(ge=0)


class HomographAuditCase(BaseModel):
    """Proof of static embedding polysemy collapse vs contextual BertModel disambiguation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    homograph: str
    sentence_a: str
    sentence_b: str
    static_cosine: float
    contextual_cosine: float
    contextual_separation: float


class PoolingPadAudit(BaseModel):
    """Proof that unmasked mean pooling drifts under <PAD> tokens while masked mean pooling is invariant."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pad_tokens_added: int = Field(ge=1)
    unmasked_max_abs_diff: float = Field(ge=0.0)
    masked_max_abs_diff: float = Field(ge=0.0)
    unmasked_cosine_to_unpadded: float
    masked_cosine_to_unpadded: float


class AnisotropyMatryoshkaReport(BaseModel):
    """Anisotropy before/after mean centering and Matryoshka prefix truncation fidelity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    raw_mean_pair_cosine: float
    centered_mean_pair_cosine: float
    anisotropy_reduction: float
    raw_pair_cosines: list[float]
    centered_pair_cosines: list[float]
    matryoshka_dims: list[int]
    matryoshka_pair_corr: list[float]
    matryoshka_top1_agreement: list[float]


class RepresentationsLabConfig(BaseModel):
    """Deterministic configuration for Station 02 offline representations lab."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 42
    hidden_size: int = Field(default=48, ge=32, le=64)
    num_hidden_layers: int = Field(default=2, ge=1, le=4)
    num_attention_heads: int = Field(default=4, ge=2, le=8)
    vocab_size: int = Field(default=320, ge=128, le=1024)
    pad_tokens_to_append: int = Field(default=12, ge=4, le=32)


class RepresentationsLabReport(BaseModel):
    """Complete Station 02 report across sparse, Monroe log-odds, contextual BERT, pooling, and anisotropy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sparse_comparison: SparseComparisonResult
    monroe_top_terms: list[MonroeTermScore]
    homograph_cases: list[HomographAuditCase]
    pooling_pad_audit: PoolingPadAudit
    anisotropy_matryoshka: AnisotropyMatryoshkaReport


# Training set uses canonical MSA + English stems
TRAIN_DATASET: list[tuple[str, str]] = [
    # fintech_payments
    ("تحويل مالي فوري إلى محفظة العميل البنكية في الرياض", "fintech_payments"),
    ("فشل سداد فاتورة البطاقة الائتمانية بسبب رصيد غير كاف", "fintech_payments"),
    ("رسوم التحويل الدولي وإيصالات الدفع الإلكتروني المصرفي", "fintech_payments"),
    ("تفعيل بطاقة مدى وربط الحساب البنكي بالتطبيق المالي", "fintech_payments"),
    ("مراجعة كشف الحساب الشهري والمدفوعات المتكررة بالريال", "fintech_payments"),
    ("استرداد مبلغ عملية شراء مرفوضة على بطاقة الدفع", "fintech_payments"),
    ("instant bank transfer settled into digital wallet balance", "fintech_payments"),
    ("credit card payment invoice declined due to limit threshold", "fintech_payments"),
    ("merchant settlement fee audit for domestic wire payments", "fintech_payments"),
    ("refund request opened for duplicate card charge receipt", "fintech_payments"),
    # cloud_infra
    ("توقف خادم قاعدة البيانات وارتفاع زمن استجابة الخدمة السحابية", "cloud_infra"),
    ("نشر حاوية جديدة على عنقود الحوسبة مع موازن أحمال تلقائي", "cloud_infra"),
    ("فحص سجلات الشبكة وإصلاح خطأ انتهاء مهلة البوابة البرمجية", "cloud_infra"),
    ("تحديث شهادة التشفير وتوسيع سعة الذاكرة للخوادم الخلفية", "cloud_infra"),
    ("تنبيه مراقبة يوضح ارتفاع استهلاك المعالج في منطقة السحابة", "cloud_infra"),
    ("نسخ احتياطي تلقائي لقواعد البيانات الموزعة دون توقف", "cloud_infra"),
    ("kubernetes container restart triggered by memory limit alert", "cloud_infra"),
    ("api gateway timeout error spike detected in server logs", "cloud_infra"),
    ("cloud load balancer failover restored cluster latency quickly", "cloud_infra"),
    ("automated database backup completed across availability zones", "cloud_infra"),
    # healthcare_clinic
    ("حجز موعد فحص طبي في عيادة الباطنية والمختبر السريري", "healthcare_clinic"),
    ("صرف وصفة دواء للمريض ومراجعة نتائج تحليل الدم بالمستشفى", "healthcare_clinic"),
    ("تقرير الأشعة التشخيصية ومتابعة ضغط الدم في المركز الصحي", "healthcare_clinic"),
    ("تحديث ملف المريض الإلكتروني ومواعيد العيادات الخارجية", "healthcare_clinic"),
    ("استشارة طبيب العيون لفحص النظر والالتهاب الموسمي", "healthcare_clinic"),
    ("تحويل الحالة إلى قسم الطوارئ لإجراء الفحص السريري العاجل", "healthcare_clinic"),
    ("patient clinic appointment scheduled for blood lab diagnostics", "healthcare_clinic"),
    ("doctor updated prescription dosage inside electronic health record", "healthcare_clinic"),
    ("hospital radiology report confirms normal clinical recovery progress", "healthcare_clinic"),
    ("outpatient pharmacy dispensed medication after physician review", "healthcare_clinic"),
]

# Test set deliberately introduces Arabic morphological inflections (clitics/plurals) & Saudi/Gulf variants
# that break exact word-level matching but share character 3-5 n-gram stems with TRAIN_DATASET!
TEST_DATASET: list[tuple[str, str]] = [
    ("حولت مبلغاً لمحفظتي البنكية وتعطلت بطاقتي الائتمانية بالتحويلات", "fintech_payments"),
    ("سددت فواتيرنا الإلكترونية وما وصلني إيصال الاسترداد البنكي", "fintech_payments"),
    ("المدفوعات والتحويلات الدولية بالريالات على حساباتي المصرفية", "fintech_payments"),
    ("حسابي البنكي فيه رسوم خصم مكررة ببطاقات الدفع الفورية", "fintech_payments"),
    ("تحويلاتنا المالية ومبالغ المحافظ الرقمية والبطاقات المرفوضة", "fintech_payments"),
    ("السيرفرات وخوادمنا السحابية توقفت وزادت مهلات البوابات البرمجية", "cloud_infra"),
    ("حاوينا وحدثنا شهاداتنا التشفيرية بعناقيد الحوسبة وموازنات الأحمال", "cloud_infra"),
    ("سجلاتنا الشبكية وتنبيهات المراقبة للمعالجات والذاكرات الخلفية", "cloud_infra"),
    ("نسخنا الاحتياطية بقواعدنا الموزعة دون أي توقفات للخدمات", "cloud_infra"),
    ("توسعات السعات السحابية وإصلاحات أخطاء المهلة بسجلات الخادم", "cloud_infra"),
    ("حجزت مواعيدي الطبية بعيادات الباطنية ومختبراتنا السريرية", "healthcare_clinic"),
    ("صرفوا وصفات الأدوية لمرضانا وطلعت تحاليلهم بالمستشفيات", "healthcare_clinic"),
    ("تقاريرهم التشخيصية وأشعتهم ومتابعاتهم بالمراكز الصحية", "healthcare_clinic"),
    ("ملفاتنا المرضية الإلكترونية واستشارات أطبائنا للفحوصات العاجلة", "healthcare_clinic"),
    ("فحوصات عيون المرضى وأقسام الطوارئ والمواعيد الخارجية", "healthcare_clinic"),
]

HOMOGRAPH_SPECS: list[tuple[str, str, str]] = [
    (
        "عين",
        "فحص الطبيب عين المريض في عيادة المستشفى اليوم",
        "شرب المسافر من عين الماء العذبة في الوادي البعيد",
    ),
    (
        "ذهب",
        "ارتفع سعر ذهب السوق المحلي في متاجر الرياض",
        "ذهب المهندس مبكرا لفحص خادم الشبكة السحابية",
    ),
]


def normalize_light(text: str) -> str:
    """Light normalization preserving lexical structure for sparse TF-IDF and tokenization."""
    text = unicodedata.normalize("NFKC", text)
    text = DIACRITICS_RE.sub("", text).replace("\u0640", "")
    text = text.translate(ALEF_YEH_MAP)
    return " ".join(TOKEN_RE.findall(text.lower()))


def benchmark_sparse_tfidf_vs_char_word(seed: int = 42) -> SparseComparisonResult:
    """Compare word-only TF-IDF against combined char(3-5) + word TF-IDF with calibrated LogisticRegression."""
    x_train = [normalize_light(t) for t, _ in TRAIN_DATASET]
    y_train = [y for _, y in TRAIN_DATASET]
    x_test = [normalize_light(t) for t, _ in TEST_DATASET]
    y_test = [y for _, y in TEST_DATASET]

    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)
    x_tr_w = word_vec.fit_transform(x_train)
    x_te_w = word_vec.transform(x_test)
    clf_w = CalibratedClassifierCV(
        LogisticRegression(max_iter=500, random_state=seed),
        cv=3,
    )
    clf_w.fit(x_tr_w, y_train)
    pred_w = clf_w.predict(x_te_w)

    char_word_vec = FeatureUnion(
        [
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ]
    )
    x_tr_cw = char_word_vec.fit_transform(x_train)
    x_te_cw = char_word_vec.transform(x_test)
    clf_cw = CalibratedClassifierCV(
        LogisticRegression(max_iter=500, random_state=seed),
        cv=3,
    )
    clf_cw.fit(x_tr_cw, y_train)
    pred_cw = clf_cw.predict(x_te_cw)

    w_acc = float(accuracy_score(y_test, pred_w))
    w_f1 = float(f1_score(y_test, pred_w, average="macro"))
    cw_acc = float(accuracy_score(y_test, pred_cw))
    cw_f1 = float(f1_score(y_test, pred_cw, average="macro"))

    return SparseComparisonResult(
        word_only_accuracy=round(w_acc, 4),
        word_only_macro_f1=round(w_f1, 4),
        char_word_accuracy=round(cw_acc, 4),
        char_word_macro_f1=round(cw_f1, 4),
        macro_f1_gain=round(cw_f1 - w_f1, 4),
        train_size=len(TRAIN_DATASET),
        test_size=len(TEST_DATASET),
    )


def compute_monroe_log_odds(
    docs_with_labels: list[tuple[str, str]],
    prior_strength: float = 1.0,
    top_k_per_class: int = 4,
) -> list[MonroeTermScore]:
    """Compute Monroe et al. (2008) regularized log-odds z-scores with informative Dirichlet prior."""
    by_class: dict[str, Counter[str]] = {c: Counter() for c in CLASS_NAMES}
    background: Counter[str] = Counter()

    for raw_text, label in docs_with_labels:
        tokens = [t for t in normalize_light(raw_text).split() if len(t) >= 3]
        by_class[label].update(tokens)
        background.update(tokens)

    vocab = sorted(background.keys())
    alpha_map = {w: prior_strength * max(background[w], 1) / max(len(CLASS_NAMES), 1) for w in vocab}
    alpha_0 = sum(alpha_map.values())

    top_scores: list[MonroeTermScore] = []
    for cls in CLASS_NAMES:
        counts_i = by_class[cls]
        counts_j: Counter[str] = Counter()
        for other_cls in CLASS_NAMES:
            if other_cls != cls:
                counts_j.update(by_class[other_cls])

        n_i = sum(counts_i.values())
        n_j = sum(counts_j.values())
        cls_ranked: list[MonroeTermScore] = []
        for w in vocab:
            a_w = alpha_map[w]
            y_i = counts_i[w]
            y_j = counts_j[w]
            num_i = y_i + a_w
            den_i = max(n_i + alpha_0 - num_i, 1e-9)
            num_j = y_j + a_w
            den_j = max(n_j + alpha_0 - num_j, 1e-9)
            delta = math.log(num_i / den_i) - math.log(num_j / den_j)
            var = (1.0 / num_i) + (1.0 / num_j)
            z = delta / math.sqrt(var)
            cls_ranked.append(
                MonroeTermScore(
                    class_name=cls,
                    term=w,
                    z_score=round(float(z), 4),
                    count_in_class=int(y_i),
                    count_in_other=int(y_j),
                )
            )
        cls_ranked.sort(key=lambda s: (-s.z_score, s.term))
        top_scores.extend(cls_ranked[:top_k_per_class])
    return top_scores


def build_offline_bert_and_tokenizer(
    config: RepresentationsLabConfig,
) -> tuple[BertModel, Tokenizer]:
    """Train a local Rust WordPiece tokenizer and instantiate a compact offline BertModel (zero network)."""
    corpus = [normalize_light(t) for t, _ in TRAIN_DATASET + TEST_DATASET]
    for _, sa, sb in HOMOGRAPH_SPECS:
        corpus.append(normalize_light(sa))
        corpus.append(normalize_light(sb))
    # Ensure homographs appear frequently enough to be single whole-word tokens
    repeated = corpus * 4 + ["عين ذهب عين ذهب الطبيب المريض الماء السوق المهندس الخادم"] * 12

    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.decoder = decoders.WordPiece(prefix="##")
    trainer = trainers.WordPieceTrainer(
        vocab_size=config.vocab_size,
        min_frequency=1,
        special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"],
        show_progress=False,
    )
    tok.train_from_iterator(repeated, trainer=trainer)

    pad_id = tok.token_to_id("[PAD]")
    assert pad_id is not None

    torch.manual_seed(config.seed)
    bert_cfg = BertConfig(
        vocab_size=tok.get_vocab_size(),
        hidden_size=config.hidden_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        intermediate_size=config.hidden_size * 2,
        max_position_embeddings=96,
        pad_token_id=pad_id,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    model = BertModel(bert_cfg)
    model.eval()
    return model, tok


def _encode_ids(tok: Tokenizer, text: str, pad_extra: int = 0) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    cls_id = tok.token_to_id("[CLS]")
    sep_id = tok.token_to_id("[SEP]")
    pad_id = tok.token_to_id("[PAD]")
    assert cls_id is not None and sep_id is not None and pad_id is not None

    enc = tok.encode(normalize_light(text))
    ids = [cls_id, *enc.ids, sep_id]
    tokens = ["[CLS]", *enc.tokens, "[SEP]"]
    mask = [1] * len(ids)
    if pad_extra > 0:
        ids.extend([pad_id] * pad_extra)
        tokens.extend(["[PAD]"] * pad_extra)
        mask.extend([0] * pad_extra)
    return (
        torch.tensor([ids], dtype=torch.long),
        torch.tensor([mask], dtype=torch.long),
        tokens,
    )


def attention_masked_mean_pool(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute exact attention-masked mean pooling: sum(m_t * h_t) / sum(m_t)."""
    mask_f = attention_mask.unsqueeze(-1).to(dtype=last_hidden_state.dtype)
    summed = (last_hidden_state * mask_f).sum(dim=1)
    denom = mask_f.sum(dim=1).clamp(min=1e-9)
    return summed / denom


def run_homograph_disambiguation_audit(model: BertModel, tok: Tokenizer) -> list[HomographAuditCase]:
    """Prove static word_embeddings collapse Arabic homographs (cos==1.0) while BertModel separates contexts."""
    results: list[HomographAuditCase] = []
    with torch.no_grad():
        for homograph, sent_a, sent_b in HOMOGRAPH_SPECS:
            ids_a, mask_a, toks_a = _encode_ids(tok, sent_a)
            ids_b, mask_b, toks_b = _encode_ids(tok, sent_b)

            idx_a = toks_a.index(homograph)
            idx_b = toks_b.index(homograph)

            tok_id_a = int(ids_a[0, idx_a].item())
            tok_id_b = int(ids_b[0, idx_b].item())
            assert tok_id_a == tok_id_b

            static_a = model.embeddings.word_embeddings.weight[tok_id_a]
            static_b = model.embeddings.word_embeddings.weight[tok_id_b]
            static_cos = float(F.cosine_similarity(static_a.unsqueeze(0), static_b.unsqueeze(0)).item())

            out_a = model(input_ids=ids_a, attention_mask=mask_a).last_hidden_state[0, idx_a]
            out_b = model(input_ids=ids_b, attention_mask=mask_b).last_hidden_state[0, idx_b]
            ctx_cos = float(F.cosine_similarity(out_a.unsqueeze(0), out_b.unsqueeze(0)).item())

            results.append(
                HomographAuditCase(
                    homograph=homograph,
                    sentence_a=sent_a,
                    sentence_b=sent_b,
                    static_cosine=round(static_cos, 6),
                    contextual_cosine=round(ctx_cos, 6),
                    contextual_separation=round(static_cos - ctx_cos, 6),
                )
            )
    return results


def run_pooling_pad_audit(model: BertModel, tok: Tokenizer, pad_tokens_added: int = 12) -> PoolingPadAudit:
    """Prove unmasked mean pooling is corrupted by <PAD> tokens whereas attention-masked pooling is invariant."""
    sample = "تحويل مالي فوري إلى محفظة العميل البنكية في الرياض"
    ids_raw, mask_raw, _ = _encode_ids(tok, sample, pad_extra=0)
    ids_pad, mask_pad, _ = _encode_ids(tok, sample, pad_extra=pad_tokens_added)

    with torch.no_grad():
        h_raw = model(input_ids=ids_raw, attention_mask=mask_raw).last_hidden_state
        h_pad = model(input_ids=ids_pad, attention_mask=mask_pad).last_hidden_state

        unmasked_raw = h_raw.mean(dim=1)
        unmasked_pad = h_pad.mean(dim=1)
        masked_raw = attention_masked_mean_pool(h_raw, mask_raw)
        masked_pad = attention_masked_mean_pool(h_pad, mask_pad)

        unmasked_diff = float((unmasked_raw - unmasked_pad).abs().max().item())
        masked_diff = float((masked_raw - masked_pad).abs().max().item())
        unmasked_cos = float(F.cosine_similarity(unmasked_raw, unmasked_pad).item())
        masked_cos = float(F.cosine_similarity(masked_raw, masked_pad).item())

    return PoolingPadAudit(
        pad_tokens_added=pad_tokens_added,
        unmasked_max_abs_diff=round(unmasked_diff, 8),
        masked_max_abs_diff=round(masked_diff, 8),
        unmasked_cosine_to_unpadded=round(unmasked_cos, 6),
        masked_cosine_to_unpadded=round(masked_cos, 6),
    )


def _pairwise_upper_cosines(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    unit = mat / np.clip(norms, 1e-12, None)
    sim = unit @ unit.T
    tri = np.triu_indices(sim.shape[0], k=1)
    return sim[tri]


def run_anisotropy_and_matryoshka_audit(model: BertModel, tok: Tokenizer) -> AnisotropyMatryoshkaReport:
    """Measure contextual embedding anisotropy before/after mean centering and Matryoshka prefix truncation."""
    sentences = [t for t, _ in TRAIN_DATASET[:24]]
    embs: list[np.ndarray] = []
    with torch.no_grad():
        for sent in sentences:
            ids, mask, _ = _encode_ids(tok, sent)
            h = model(input_ids=ids, attention_mask=mask).last_hidden_state
            pooled = attention_masked_mean_pool(h, mask)[0].cpu().numpy()
            embs.append(pooled)

    raw_mat = np.stack(embs, axis=0)
    # Center embeddings (All-but-the-Top step 1: remove common mean direction causing anisotropy cone)
    centered_mat = raw_mat - raw_mat.mean(axis=0, keepdims=True)

    raw_cos = _pairwise_upper_cosines(raw_mat)
    cen_cos = _pairwise_upper_cosines(centered_mat)

    # Rotate centered vectors into full-rank PCA variance-ordered basis (Matryoshka d=48 -> 24 -> 12)
    _, _, vt = np.linalg.svd(centered_mat, full_matrices=True)
    mrl_mat = centered_mat @ vt.T
    full_dim = mrl_mat.shape[1]
    dims = [full_dim, full_dim // 2, full_dim // 4]

    full_cos = _pairwise_upper_cosines(mrl_mat)
    full_unit = mrl_mat / np.clip(np.linalg.norm(mrl_mat, axis=1, keepdims=True), 1e-12, None)
    full_sim = full_unit @ full_unit.T
    np.fill_diagonal(full_sim, -2.0)
    full_top1 = np.argmax(full_sim, axis=1)

    pair_corrs: list[float] = []
    top1_agrees: list[float] = []
    for d in dims:
        sub = mrl_mat[:, :d]
        sub_cos = _pairwise_upper_cosines(sub)
        corr = float(np.corrcoef(full_cos, sub_cos)[0, 1])
        sub_unit = sub / np.clip(np.linalg.norm(sub, axis=1, keepdims=True), 1e-12, None)
        sub_sim = sub_unit @ sub_unit.T
        np.fill_diagonal(sub_sim, -2.0)
        sub_top1 = np.argmax(sub_sim, axis=1)
        agree = float(np.mean(sub_top1 == full_top1))
        pair_corrs.append(round(corr, 4))
        top1_agrees.append(round(agree, 4))

    raw_mean = float(np.mean(raw_cos))
    cen_mean = float(np.mean(cen_cos))
    return AnisotropyMatryoshkaReport(
        raw_mean_pair_cosine=round(raw_mean, 4),
        centered_mean_pair_cosine=round(cen_mean, 4),
        anisotropy_reduction=round(raw_mean - cen_mean, 4),
        raw_pair_cosines=[round(float(v), 4) for v in raw_cos],
        centered_pair_cosines=[round(float(v), 4) for v in cen_cos],
        matryoshka_dims=dims,
        matryoshka_pair_corr=pair_corrs,
        matryoshka_top1_agreement=top1_agrees,
    )


def run_representations_lab(config: RepresentationsLabConfig | None = None) -> RepresentationsLabReport:
    """Run all Station 02 sparse, Monroe log-odds, contextual BERT, pooling, and anisotropy audits."""
    cfg = config or RepresentationsLabConfig()
    sparse_cmp = benchmark_sparse_tfidf_vs_char_word(seed=cfg.seed)
    monroe_terms = compute_monroe_log_odds(TRAIN_DATASET, prior_strength=1.0, top_k_per_class=4)
    model, tok = build_offline_bert_and_tokenizer(cfg)
    homographs = run_homograph_disambiguation_audit(model, tok)
    pad_audit = run_pooling_pad_audit(model, tok, pad_tokens_added=cfg.pad_tokens_to_append)
    aniso_mrl = run_anisotropy_and_matryoshka_audit(model, tok)

    return RepresentationsLabReport(
        sparse_comparison=sparse_cmp,
        monroe_top_terms=monroe_terms,
        homograph_cases=homographs,
        pooling_pad_audit=pad_audit,
        anisotropy_matryoshka=aniso_mrl,
    )


def plot_representations_diagnostics(
    report: RepresentationsLabReport,
    out_path: Path | None = None,
) -> matplotlib.figure.Figure:
    """Render 2x2 diagnostic figure covering sparse TF-IDF, Monroe Log-Odds, pooling/homographs, and anisotropy."""
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0), dpi=120)

    # Panel 1: Word-only vs Char(3-5)+Word TF-IDF on Arabic dialects/morphology
    sc = report.sparse_comparison
    x = np.arange(2)
    w = 0.34
    axes[0, 0].bar(x - w / 2, [sc.word_only_accuracy, sc.word_only_macro_f1], w, label="Word TF-IDF Only", color="#94A3B8")
    axes[0, 0].bar(x + w / 2, [sc.char_word_accuracy, sc.char_word_macro_f1], w, label="Char(3-5) + Word TF-IDF", color="#059669")
    axes[0, 0].set_ylim(0.0, 1.12)
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(["Accuracy", "Macro-F1"])
    axes[0, 0].set_title(f"Arabic Dialect/Morphology Test (+{sc.macro_f1_gain:.2f} Macro-F1)")
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0, 0].legend(frameon=False)

    # Panel 2: Top Monroe Log-Odds z-scores (English & ASCII-safe labels + class tag)
    top_terms = sorted(report.monroe_top_terms, key=lambda t: t.z_score, reverse=True)[:9]
    y_pos = np.arange(len(top_terms))
    labels = [f"[{t.class_name.split('_')[0]}] #{i+1} (n={t.count_in_class})" for i, t in enumerate(top_terms)]
    z_vals = [t.z_score for t in top_terms]
    axes[0, 1].barh(y_pos, z_vals, color="#2563EB")
    axes[0, 1].set_yticks(y_pos)
    axes[0, 1].set_yticklabels(labels, fontsize=8.5)
    axes[0, 1].invert_yaxis()
    axes[0, 1].set_xlabel("Monroe Log-Odds z-score")
    axes[0, 1].set_title("Top Discriminative Features (Monroe Dirichlet Prior)")
    axes[0, 1].grid(axis="x", linestyle="--", alpha=0.4)

    # Panel 3: Homograph polysemy collapse vs Pad pooling corruption
    hc = report.homograph_cases
    pa = report.pooling_pad_audit
    bar_labels = [
        "Homograph 1\nStatic",
        "Homograph 1\nContextual",
        "Homograph 2\nStatic",
        "Homograph 2\nContextual",
        "Pad Cosine\nUnmasked",
        "Pad Cosine\nMasked",
    ]
    bar_vals = [
        hc[0].static_cosine,
        hc[0].contextual_cosine,
        hc[1].static_cosine,
        hc[1].contextual_cosine,
        pa.unmasked_cosine_to_unpadded,
        pa.masked_cosine_to_unpadded,
    ]
    bar_colors = ["#DC2626", "#059669", "#DC2626", "#059669", "#D97706", "#2563EB"]
    axes[1, 0].bar(np.arange(len(bar_labels)), bar_vals, color=bar_colors)
    axes[1, 0].set_ylim(0.0, 1.12)
    axes[1, 0].set_xticks(np.arange(len(bar_labels)))
    axes[1, 0].set_xticklabels(bar_labels, fontsize=8)
    axes[1, 0].set_ylabel("Cosine Similarity")
    axes[1, 0].set_title(
        f"Homograph Disambiguation & Pad Invariance (Masked diff={pa.masked_max_abs_diff:.1e})"
    )
    axes[1, 0].grid(axis="y", linestyle="--", alpha=0.4)

    # Panel 4: Anisotropy distribution before vs after mean centering + Matryoshka summary
    am = report.anisotropy_matryoshka
    axes[1, 1].hist(am.raw_pair_cosines, bins=18, alpha=0.65, label=f"Raw (mean={am.raw_mean_pair_cosine:.2f})", color="#DC2626")
    axes[1, 1].hist(am.centered_pair_cosines, bins=18, alpha=0.65, label=f"Centered (mean={am.centered_mean_pair_cosine:.2f})", color="#059669")
    axes[1, 1].axvline(0.0, color="#111827", linestyle=":", linewidth=1.0)
    axes[1, 1].set_xlabel("Random-Pair Cosine Similarity")
    axes[1, 1].set_ylabel("Pair Count")
    mrl_txt = " | ".join(
        f"d={d}: r={r:.2f}" for d, r in zip(am.matryoshka_dims, am.matryoshka_pair_corr, strict=True)
    )
    axes[1, 1].set_title(f"Anisotropy Mean-Centering & Matryoshka ({mrl_txt})", fontsize=9)
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1, 1].legend(frameon=False, fontsize=8.5)

    fig.suptitle(
        "Station 02 Diagnostics: Sparse Char+Word TF-IDF & Monroe Log-Odds vs Offline BertModel Representations",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Track 04 Station 02 text representations & embeddings lab.")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic chart.")
    args = parser.parse_args()

    if args.out is not None:
        matplotlib.use("Agg")

    report = run_representations_lab()
    sc = report.sparse_comparison
    print("=== Sparse Baseline: Word-Only vs Char(3-5)+Word TF-IDF ===")
    print(
        f"Word-Only  : acc={sc.word_only_accuracy:.2%}, macro_f1={sc.word_only_macro_f1:.4f}\n"
        f"Char+Word  : acc={sc.char_word_accuracy:.2%}, macro_f1={sc.char_word_macro_f1:.4f} "
        f"(gain={sc.macro_f1_gain:+.4f})"
    )
    print("\n=== Top Monroe Log-Odds Terms ===")
    for item in report.monroe_top_terms[:6]:
        print(f"  [{item.class_name}] {item.term} -> z={item.z_score:.3f} (in={item.count_in_class}, out={item.count_in_other})")

    print("\n=== Homograph Disambiguation (Static vs Offline BertModel) ===")
    for h in report.homograph_cases:
        print(
            f"  '{h.homograph}': static_cos={h.static_cosine:.4f} vs contextual_cos={h.contextual_cosine:.4f} "
            f"(separation={h.contextual_separation:.4f})"
        )

    pa = report.pooling_pad_audit
    print("\n=== Attention-Masked Mean Pooling vs Unmasked Pad Corruption ===")
    print(
        f"  +{pa.pad_tokens_added} <PAD>: unmasked_diff={pa.unmasked_max_abs_diff:.6f} (cos={pa.unmasked_cosine_to_unpadded:.4f}) | "
        f"masked_diff={pa.masked_max_abs_diff:.2e} (cos={pa.masked_cosine_to_unpadded:.6f})"
    )

    am = report.anisotropy_matryoshka
    print("\n=== Anisotropy & Matryoshka Prefix Truncation ===")
    print(
        f"  Mean random-pair cosine: raw={am.raw_mean_pair_cosine:.4f} -> centered={am.centered_mean_pair_cosine:.4f} "
        f"(drop={am.anisotropy_reduction:.4f})"
    )
    print(f"  Matryoshka dims={am.matryoshka_dims}, pair_corr={am.matryoshka_pair_corr}, top1_agree={am.matryoshka_top1_agreement}")

    if args.out is not None:
        fig = plot_representations_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostics plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
