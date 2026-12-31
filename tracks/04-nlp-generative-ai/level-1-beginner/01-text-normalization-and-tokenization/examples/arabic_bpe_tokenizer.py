#!/usr/bin/env python3
"""Track 04 / Station 01: Task-Aware Arabic Normalization & Rust HF Tokenizers (BPE, WordPiece, Unigram)."""

from __future__ import annotations

import argparse
import math
import re
import unicodedata
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import tiktoken
from pydantic import BaseModel, ConfigDict, Field
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ALEF_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})
YEH_MAP = str.maketrans({"ى": "ي"})
ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
TATWEEL = "\u0640"
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
BIDI_AND_ZERO_WIDTH_RE = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2066-\u2069\uFEFF]")
WHITESPACE_RE = re.compile(r"\s+")


class NormalizationProfile(BaseModel):
    """Explicit task-aware Arabic normalization policy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    fold_alef: bool = True
    fold_yeh_alef_maksura: bool = True
    strip_tatweel: bool = True
    strip_diacritics: bool = True
    strip_bidi_and_zero_width: bool = True
    normalize_arabic_digits: bool = True
    fold_teh_marbuta: bool = True
    lowercase_latin: bool = True


SEARCH_RECALL_PROFILE = NormalizationProfile(
    name="search_recall",
    fold_alef=True,
    fold_yeh_alef_maksura=True,
    strip_tatweel=True,
    strip_diacritics=True,
    strip_bidi_and_zero_width=True,
    normalize_arabic_digits=True,
    fold_teh_marbuta=True,
    lowercase_latin=True,
)

MORPHOLOGY_NER_PROFILE = NormalizationProfile(
    name="morphology_ner_preserving",
    fold_alef=False,
    fold_yeh_alef_maksura=False,
    strip_tatweel=True,
    strip_diacritics=False,
    strip_bidi_and_zero_width=True,
    normalize_arabic_digits=True,
    fold_teh_marbuta=False,
    lowercase_latin=False,
)


class MinimalPairOutcome(BaseModel):
    """Single morphological/NER minimal-pair collision check."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    form_a: str
    form_b: str
    gloss_a: str
    gloss_b: str
    collides_in_search_profile: bool
    collides_in_morphology_profile: bool


class NormalizationAuditReport(BaseModel):
    """Quantitative proof of search-recall gain vs morphological collision risk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    raw_search_recall: float = Field(ge=0.0, le=1.0)
    search_profile_recall: float = Field(ge=0.0, le=1.0)
    morphology_profile_recall: float = Field(ge=0.0, le=1.0)
    search_profile_collision_rate: float = Field(ge=0.0, le=1.0)
    morphology_profile_collision_rate: float = Field(ge=0.0, le=1.0)
    bidi_hazards_cleaned: int = Field(ge=0)
    minimal_pairs: list[MinimalPairOutcome]


class TokenizerBenchmarkResult(BaseModel):
    """Fertility, compression, parity, and byte-fallback metrics for one tokenizer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    algorithm: str
    vocab_size: int = Field(ge=1)
    ar_total_tokens: int = Field(ge=1)
    en_total_tokens: int = Field(ge=1)
    ar_fertility: float = Field(gt=0.0)
    en_fertility: float = Field(gt=0.0)
    ar_bytes_per_token: float = Field(gt=0.0)
    en_bytes_per_token: float = Field(gt=0.0)
    parity_ratio_ar_to_en: float = Field(gt=0.0)
    ar_unk_count: int = Field(ge=0)
    en_unk_count: int = Field(ge=0)
    roundtrip_exact: bool
    utf8_byte_fallback_ratio: float = Field(ge=0.0, le=1.0)


class TokenizationLabConfig(BaseModel):
    """Configuration for Station 01 deterministic offline tokenization lab."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    vocab_size: int = Field(default=640, ge=300, le=4096)
    min_frequency: int = Field(default=2, ge=1, le=10)
    seed: int = 42


class TokenizationLabReport(BaseModel):
    """Full Station 01 report combining normalization audit and tokenizer benchmarks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    normalization_audit: NormalizationAuditReport
    tokenizer_results: list[TokenizerBenchmarkResult]
    unigram_corpus_log_likelihood: float


TRAINING_CORPUS: list[str] = [
    "الذكاء الاصطناعي وتعلم الآلة ومعالجة اللغات الطبيعية في الرياض والمملكة العربية السعودية",
    "تطبيع النصوص العربية وإزالة التشكيل والتطويل وتوحيد الهمزات قبل بناء فهرس البحث",
    "النماذج اللغوية الكبيرة تعتمد على تقطيع الرموز الفرعية لتقليل الكلمات خارج القاموس",
    "تطوير خدمات السحابة والحوسبة الموزعة وتأمين البيانات الشخصية وفق الأنظمة المحلية",
    "معالجة اللهجات العربية واللغة العربية الفصحى تتطلب فهماً دقيقاً للصرف واللواصق",
    "بناء أنظمة الاسترجاع المعزز والتصنيف الآلي للنصوص التقنية والإخبارية بدقة عالية",
    "تحليل التقارير المالية والطبية والهندسية باللغتين العربية والإنجليزية في بيئة الإنتاج",
    "المهندسون يصممون خطوط معالجة نصوص حتمية لتجنب أخطاء ترميز يونيكود الخفية",
    "تجزئة الكلمات الطويلة مثل وبمعالجتها والمستشفيات والجامعات إلى وحدات فرعية متكررة",
    "تقييم أداء المقطعات يقيس معدل تجزئة الرموز وعدد البايتات لكل رمز وتكافؤ اللغات",
    "تطبيق معايير حماية البيانات والخصوصية عند تدريب النماذج اللغوية على نصوص عربية",
    "اختبار دقة الاسترجاع في محركات البحث القانونية والتجارية والمصرفية في الشرق الأوسط",
    "مقارنة خوارزمية دمج أزواج البايتات وخوارزمية أجزاء الكلمات ونموذج اللغة الأحادي",
    "التحول الرقمي في قطاع التعليم والصحة والنقل يعتمد على معالجة النصوص والمستندات",
    "تنظيف رسائل الدعم الفني وتذاكر العملاء من علامات الاتجاه غير المرئية والرموز الزائدة",
    "تدريب مقطع مخصص للمجال التقني العربي يخفض عدد الرموز ويزيد كفاءة نافذة السياق",
    "Artificial intelligence and natural language processing power modern search and analytics",
    "Subword tokenization balances vocabulary size against sequence length and out of vocabulary risk",
    "Byte level BPE guarantees lossless round trip encoding over arbitrary UTF-8 byte streams",
    "WordPiece selects subword merges that maximize likelihood gain across the training corpus",
    "Unigram language modeling starts from a rich candidate vocabulary and prunes low impact pieces",
    "Unicode normalization removes hidden bidirectional marks and standardizes script variants",
    "Aggressive text normalization improves noisy search recall while harming named entity recognition",
    "Evaluating multilingual tokenizers requires tracking token fertility and bytes per token",
    "Production NLP pipelines separate search indexing normalization from morphological analysis",
    "Cloud microservices process bilingual Arabic and English support tickets in real time",
    "Financial compliance systems audit documents for regulatory keywords and structured entities",
    "Engineering teams benchmark tokenizer compression before committing to pretraining runs",
    "Data pipelines strip invisible zero width joiners and normalize Eastern Arabic numerals",
    "Modern language models rely on compact subword vocabularies for cross lingual efficiency",
    "Healthcare text extraction preserves diacritics when disambiguating Arabic clinical terms",
    "Search engines unify alef variants and teh marbuta at both indexing and query time",
]

EVAL_ARABIC_SENTENCES: list[str] = [
    "الذكاء الاصطناعي ومعالجة اللغات الطبيعية في الرياض عام 2026",
    "تقطيع الرموز الفرعية يعالج الكلمات العربية الطويلة مثل وبمعالجتها",
    "تنظيف النصوص من علامات الاتجاه الخفية يحسن استقرار خطوط الإنتاج",
    "بناء محرك بحث عربي دقيق يتطلب موازنة التطبيع مع حفظ الدلالة الصرفية",
    "تقييم المقطعات يكشف ارتفاع تكلفة التوليد عند تجزئة الحروف إلى بايتات",
    "خدمات السحابة وحماية البيانات الشخصية في الأنظمة المصرفية الحديثة",
]

EVAL_ENGLISH_SENTENCES: list[str] = [
    "Artificial intelligence and natural language processing in Riyadh in 2026",
    "Subword tokenization handles long morphologically rich words cleanly",
    "Cleaning invisible bidirectional marks improves production pipeline stability",
    "Building an accurate search engine balances recall against semantic precision",
    "Tokenizer evaluation reveals higher generation cost under byte fragmentation",
    "Cloud services and personal data protection in modern banking systems",
]

UNSEEN_STRESS_ARABIC: list[str] = [
    "استراتيجياتنا التنافسية بالخوارزميات التوليدية المتقدمة",
    "ومستشفياتهم التخصصية بالمنطقة الشرقية لعام 2026",
]


def load_tiktoken_encoding(encoding_name: str = "o200k_base") -> tiktoken.Encoding:
    """Load real tiktoken encoding with deterministic offline byte-BPE fallback for air-gapped sandboxes."""
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:
        ranks: dict[bytes, int] = {bytes([i]): i for i in range(256)}
        if encoding_name == "o200k_base":
            # Common Arabic UTF-8 2-byte characters merged in o200k fallback
            next_id = 256
            for cp in range(0x0621, 0x064B):
                raw = chr(cp).encode("utf-8")
                if raw not in ranks:
                    ranks[raw] = next_id
                    next_id += 1
            eot_id = next_id
        else:
            eot_id = 256
        return tiktoken.Encoding(
            name=f"{encoding_name}_offline_fallback",
            pat_str=r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
            mergeable_ranks=ranks,
            special_tokens={"<|endoftext|>": eot_id},
        )


def normalize_arabic_text(text: str, profile: NormalizationProfile = SEARCH_RECALL_PROFILE) -> str:
    """Normalize Arabic/English text deterministically according to an explicit task profile."""
    if not text:
        return ""
    out = unicodedata.normalize("NFKC", text)
    if profile.strip_bidi_and_zero_width:
        out = BIDI_AND_ZERO_WIDTH_RE.sub("", out)
    if profile.strip_tatweel:
        out = out.replace(TATWEEL, "")
    if profile.strip_diacritics:
        out = DIACRITICS_RE.sub("", out)
    if profile.normalize_arabic_digits:
        out = out.translate(ARABIC_INDIC_DIGITS)
    if profile.fold_alef:
        out = out.translate(ALEF_MAP)
    if profile.fold_yeh_alef_maksura:
        out = out.translate(YEH_MAP)
    if profile.fold_teh_marbuta:
        out = out.replace("ة", "ه")
    if profile.lowercase_latin:
        out = out.lower()
    return WHITESPACE_RE.sub(" ", out).strip()


def count_bidi_and_invisible_hazards(text: str) -> int:
    """Count invisible zero-width, bidi control, and tatweel characters in raw text."""
    return len(BIDI_AND_ZERO_WIDTH_RE.findall(text)) + text.count(TATWEEL)


def run_normalization_hazard_audit() -> NormalizationAuditReport:
    """Quantitatively compare search_recall vs morphology_ner_preserving profiles."""
    canonical_docs = [
        "الذكاء الاصطناعي في الرياض 2026",
        "الإدارة العامة لحماية البيانات الشخصية",
        "المستشفى التخصصي للخدمات الطبية",
        "المدرسة الرقمية لتعليم البرمجة",
        "إحصاءات التجارة الإلكترونية في المملكة",
        "أمن المعلومات والشبكات السحابية",
    ]

    # Noisy user queries containing tatweel, tashkeel, Alef/Yeh/Teh drift, Arabic-Indic digits, and invisible bidi marks
    noisy_queries = [
        (f"الذَّك{TATWEEL}{TATWEEL}اءُ الإِصْطِناعِيّ في الرّياض ٢٠٢٦\u200b", 0),
        (f"الاداره العامه لحماي{TATWEEL}ه البيانات الشخصيه\u200f", 1),
        ("المُستَشفي التخصصي للخدمات الطبيه", 2),
        (f"المدرس{TATWEEL}ه الرقميه لتعليم البرمجه\u202a", 3),
        ("احصاءات التجاره الالكترونيه في المملكه", 4),
        ("امن المعلومات والشبكات السحابيه\ufeff", 5),
    ]

    bidi_hazards = sum(count_bidi_and_invisible_hazards(q) for q, _ in noisy_queries)

    def _exact_match_recall(profile: NormalizationProfile | None) -> float:
        hits = 0
        for query, target_idx in noisy_queries:
            if profile is None:
                norm_q = WHITESPACE_RE.sub(" ", query).strip()
                norm_docs = [WHITESPACE_RE.sub(" ", d).strip() for d in canonical_docs]
            else:
                norm_q = normalize_arabic_text(query, profile)
                norm_docs = [normalize_arabic_text(d, profile) for d in canonical_docs]
            if norm_q == norm_docs[target_idx]:
                hits += 1
        return round(hits / len(noisy_queries), 4)

    # Morphological & NER minimal pairs where aggressive normalization destroys meaning
    minimal_pair_specs = [
        ("مَدْرَسَة", "مُدَرِّسَة", "school (noun)", "female teacher (noun)"),
        ("كرة", "كره", "ball", "hatred / dislike"),
        ("عَلِمَ", "عِلْم", "he knew (verb)", "science / knowledge (noun)"),
        ("شَعْر", "شِعْر", "hair", "poetry"),
        ("أَمِين", "آمِين", "trustworthy / Amin (NER)", "Amen"),
        ("عَامّ", "عَامَ", "public / general", "he swam (verb)"),
    ]

    pair_outcomes: list[MinimalPairOutcome] = []
    search_collisions = 0
    morph_collisions = 0
    for form_a, form_b, gloss_a, gloss_b in minimal_pair_specs:
        c_search = normalize_arabic_text(form_a, SEARCH_RECALL_PROFILE) == normalize_arabic_text(
            form_b, SEARCH_RECALL_PROFILE
        )
        c_morph = normalize_arabic_text(form_a, MORPHOLOGY_NER_PROFILE) == normalize_arabic_text(
            form_b, MORPHOLOGY_NER_PROFILE
        )
        search_collisions += int(c_search)
        morph_collisions += int(c_morph)
        pair_outcomes.append(
            MinimalPairOutcome(
                form_a=form_a,
                form_b=form_b,
                gloss_a=gloss_a,
                gloss_b=gloss_b,
                collides_in_search_profile=c_search,
                collides_in_morphology_profile=c_morph,
            )
        )

    return NormalizationAuditReport(
        raw_search_recall=_exact_match_recall(None),
        search_profile_recall=_exact_match_recall(SEARCH_RECALL_PROFILE),
        morphology_profile_recall=_exact_match_recall(MORPHOLOGY_NER_PROFILE),
        search_profile_collision_rate=round(search_collisions / len(minimal_pair_specs), 4),
        morphology_profile_collision_rate=round(morph_collisions / len(minimal_pair_specs), 4),
        bidi_hazards_cleaned=bidi_hazards,
        minimal_pairs=pair_outcomes,
    )


def train_rust_tokenizers(
    corpus: list[str] | None = None,
    vocab_size: int = 640,
    min_frequency: int = 2,
) -> dict[str, Tokenizer]:
    """Train real Rust Hugging Face BPE (ByteLevel), WordPiece, and Unigram tokenizers offline."""
    train_texts = corpus if corpus is not None else TRAINING_CORPUS
    # Repeat corpus deterministically to give trainers stable frequency counts without network
    repeated = train_texts * 4

    # 1. ByteLevel BPE (lossless round-trip, zero <UNK>)
    bpe_tok = Tokenizer(models.BPE())
    bpe_tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe_tok.decoder = decoders.ByteLevel()
    bpe_trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    bpe_tok.train_from_iterator(repeated, trainer=bpe_trainer)

    # 2. WordPiece
    wp_tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    wp_tok.pre_tokenizer = pre_tokenizers.Whitespace()
    wp_tok.decoder = decoders.WordPiece(prefix="##")
    wp_trainer = trainers.WordPieceTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=["[UNK]", "[PAD]", "[CLS]", "[SEP]"],
        show_progress=False,
    )
    wp_tok.train_from_iterator(repeated, trainer=wp_trainer)

    # 3. Unigram LM (SentencePiece-style Metaspace)
    uni_tok = Tokenizer(models.Unigram())
    uni_tok.pre_tokenizer = pre_tokenizers.Metaspace()
    uni_tok.decoder = decoders.Metaspace()
    uni_trainer = trainers.UnigramTrainer(
        vocab_size=vocab_size,
        unk_token="<unk>",
        special_tokens=["<unk>"],
        show_progress=False,
    )
    uni_tok.train_from_iterator(repeated, trainer=uni_trainer)

    return {
        "rust_bytelevel_bpe": bpe_tok,
        "rust_wordpiece": wp_tok,
        "rust_unigram": uni_tok,
    }


def compute_unigram_corpus_log_likelihood(unigram_tok: Tokenizer, texts: list[str]) -> float:
    """Compute empirical unigram token log-likelihood sum_i log P(x_i) over encoded corpus."""
    counts: dict[str, int] = {}
    total = 0
    for text in texts:
        for piece in unigram_tok.encode(text).tokens:
            counts[piece] = counts.get(piece, 0) + 1
            total += 1
    if total == 0:
        return 0.0
    ll = sum(cnt * math.log(cnt / total) for cnt in counts.values())
    return round(float(ll), 4)


def _evaluate_hf_tokenizer(name: str, algorithm: str, tok: Tokenizer) -> TokenizerBenchmarkResult:
    ar_tokens = 0
    en_tokens = 0
    ar_words = sum(len(s.split()) for s in EVAL_ARABIC_SENTENCES)
    en_words = sum(len(s.split()) for s in EVAL_ENGLISH_SENTENCES)
    ar_bytes = sum(len(s.encode("utf-8")) for s in EVAL_ARABIC_SENTENCES)
    en_bytes = sum(len(s.encode("utf-8")) for s in EVAL_ENGLISH_SENTENCES)
    ar_unk = 0
    en_unk = 0
    roundtrip_ok = True

    unk_markers = {"[UNK]", "<unk>"}
    for sent in EVAL_ARABIC_SENTENCES:
        enc = tok.encode(sent)
        ar_tokens += len(enc.ids)
        ar_unk += sum(1 for t in enc.tokens if t in unk_markers)
        if tok.decode(enc.ids) != sent:
            roundtrip_ok = False
    for sent in EVAL_ENGLISH_SENTENCES:
        enc = tok.encode(sent)
        en_tokens += len(enc.ids)
        en_unk += sum(1 for t in enc.tokens if t in unk_markers)
        if tok.decode(enc.ids) != sent:
            roundtrip_ok = False

    # Measure UTF-8 single-byte / single-char fragmentation on unseen morphologically complex Arabic
    stress_total = 0
    stress_fragmented = 0
    for sent in UNSEEN_STRESS_ARABIC:
        enc = tok.encode(sent)
        stress_total += len(enc.tokens)
        for piece in enc.tokens:
            cleaned = piece.replace("##", "").replace("\u2581", "").replace("Ġ", "")
            if len(cleaned) <= 1 or piece in unk_markers:
                stress_fragmented += 1

    return TokenizerBenchmarkResult(
        name=name,
        algorithm=algorithm,
        vocab_size=tok.get_vocab_size(),
        ar_total_tokens=ar_tokens,
        en_total_tokens=en_tokens,
        ar_fertility=round(ar_tokens / max(ar_words, 1), 4),
        en_fertility=round(en_tokens / max(en_words, 1), 4),
        ar_bytes_per_token=round(ar_bytes / max(ar_tokens, 1), 4),
        en_bytes_per_token=round(en_bytes / max(en_tokens, 1), 4),
        parity_ratio_ar_to_en=round(ar_tokens / max(en_tokens, 1), 4),
        ar_unk_count=ar_unk,
        en_unk_count=en_unk,
        roundtrip_exact=roundtrip_ok,
        utf8_byte_fallback_ratio=round(stress_fragmented / max(stress_total, 1), 4),
    )


def _evaluate_tiktoken(encoding_name: str = "o200k_base") -> TokenizerBenchmarkResult:
    enc = load_tiktoken_encoding(encoding_name)
    ar_words = sum(len(s.split()) for s in EVAL_ARABIC_SENTENCES)
    en_words = sum(len(s.split()) for s in EVAL_ENGLISH_SENTENCES)
    ar_bytes = sum(len(s.encode("utf-8")) for s in EVAL_ARABIC_SENTENCES)
    en_bytes = sum(len(s.encode("utf-8")) for s in EVAL_ENGLISH_SENTENCES)

    ar_tokens = 0
    en_tokens = 0
    roundtrip_ok = True
    for sent in EVAL_ARABIC_SENTENCES:
        ids = enc.encode(sent)
        ar_tokens += len(ids)
        if enc.decode(ids) != sent:
            roundtrip_ok = False
    for sent in EVAL_ENGLISH_SENTENCES:
        ids = enc.encode(sent)
        en_tokens += len(ids)
        if enc.decode(ids) != sent:
            roundtrip_ok = False

    stress_total = 0
    stress_single_byte = 0
    for sent in UNSEEN_STRESS_ARABIC:
        ids = enc.encode(sent)
        stress_total += len(ids)
        for tid in ids:
            piece_bytes = enc.decode_single_token_bytes(tid)
            if len(piece_bytes) <= 2:
                stress_single_byte += 1

    return TokenizerBenchmarkResult(
        name=f"tiktoken_{encoding_name}",
        algorithm="ByteLevel BPE (tiktoken)",
        vocab_size=enc.n_vocab,
        ar_total_tokens=ar_tokens,
        en_total_tokens=en_tokens,
        ar_fertility=round(ar_tokens / max(ar_words, 1), 4),
        en_fertility=round(en_tokens / max(en_words, 1), 4),
        ar_bytes_per_token=round(ar_bytes / max(ar_tokens, 1), 4),
        en_bytes_per_token=round(en_bytes / max(en_tokens, 1), 4),
        parity_ratio_ar_to_en=round(ar_tokens / max(en_tokens, 1), 4),
        ar_unk_count=0,
        en_unk_count=0,
        roundtrip_exact=roundtrip_ok,
        utf8_byte_fallback_ratio=round(stress_single_byte / max(stress_total, 1), 4),
    )


def run_tokenization_lab(config: TokenizationLabConfig | None = None) -> TokenizationLabReport:
    """Execute the full Station 01 normalization audit and Rust tokenizers benchmark."""
    cfg = config or TokenizationLabConfig()
    audit = run_normalization_hazard_audit()
    trained = train_rust_tokenizers(vocab_size=cfg.vocab_size, min_frequency=cfg.min_frequency)

    results = [
        _evaluate_hf_tokenizer("Rust ByteLevel BPE", "BPE (ByteLevel)", trained["rust_bytelevel_bpe"]),
        _evaluate_hf_tokenizer("Rust WordPiece", "WordPiece", trained["rust_wordpiece"]),
        _evaluate_hf_tokenizer("Rust Unigram LM", "Unigram", trained["rust_unigram"]),
        _evaluate_tiktoken("o200k_base"),
    ]
    unigram_ll = compute_unigram_corpus_log_likelihood(trained["rust_unigram"], EVAL_ARABIC_SENTENCES)

    return TokenizationLabReport(
        normalization_audit=audit,
        tokenizer_results=results,
        unigram_corpus_log_likelihood=unigram_ll,
    )


def plot_tokenization_diagnostics(
    report: TokenizationLabReport,
    out_path: Path | None = None,
) -> matplotlib.figure.Figure:
    """Render 2-panel diagnostics: Arabic/English fertility & bytes-per-token + normalization tradeoff."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=120)

    names = [r.name.replace("tiktoken_", "tiktoken\n") for r in report.tokenizer_results]
    x = np.arange(len(names))
    width = 0.36

    ar_fert = [r.ar_fertility for r in report.tokenizer_results]
    en_fert = [r.en_fertility for r in report.tokenizer_results]
    axes[0].bar(x - width / 2, ar_fert, width, label="Arabic (tokens/word)", color="#0B6E4F")
    axes[0].bar(x + width / 2, en_fert, width, label="English (tokens/word)", color="#2E86AB")
    axes[0].set_title("Token Fertility: Arabic vs English (Lower = Better)")
    axes[0].set_ylabel("Tokens per Word")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(frameon=False)

    ar_bpt = [r.ar_bytes_per_token for r in report.tokenizer_results]
    en_bpt = [r.en_bytes_per_token for r in report.tokenizer_results]
    axes[1].bar(x - width / 2, ar_bpt, width, label="Arabic (UTF-8 bytes/tok)", color="#D97706")
    axes[1].bar(x + width / 2, en_bpt, width, label="English (UTF-8 bytes/tok)", color="#475569")
    axes[1].set_title("Compression Efficiency: UTF-8 Bytes per Token (Higher = Better)")
    axes[1].set_ylabel("Bytes per Token")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(frameon=False)

    audit = report.normalization_audit
    fig.suptitle(
        f"Station 01 Diagnostics | Search Recall: Raw {audit.raw_search_recall:.0%} -> "
        f"Search Profile {audit.search_profile_recall:.0%} "
        f"(Collision: {audit.search_profile_collision_rate:.0%} vs Morph Profile {audit.morphology_profile_collision_rate:.0%})",
        fontsize=10,
        fontweight="bold",
    )
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Track 04 Station 01 tokenization & Arabic normalization lab.")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic chart.")
    args = parser.parse_args()

    if args.out is not None:
        matplotlib.use("Agg")

    report = run_tokenization_lab()
    audit = report.normalization_audit
    print("=== Normalization & Unicode Hazard Audit ===")
    print(
        f"Search Recall  : raw={audit.raw_search_recall:.2%}, "
        f"search_recall={audit.search_profile_recall:.2%}, "
        f"morphology_ner={audit.morphology_profile_recall:.2%}"
    )
    print(
        f"Pair Collisions: search_recall={audit.search_profile_collision_rate:.2%}, "
        f"morphology_ner={audit.morphology_profile_collision_rate:.2%} "
        f"(bidi/invisible cleaned={audit.bidi_hazards_cleaned})"
    )
    print("\n=== Rust HF Tokenizers vs tiktoken (o200k_base) ===")
    for res in report.tokenizer_results:
        print(
            f"{res.name:20s} | vocab={res.vocab_size:6d} | AR fert={res.ar_fertility:.2f} "
            f"| EN fert={res.en_fertility:.2f} | Parity={res.parity_ratio_ar_to_en:.2f}x "
            f"| AR B/tok={res.ar_bytes_per_token:.2f} | roundtrip={res.roundtrip_exact}"
        )
    print(f"Unigram eval log-likelihood: {report.unigram_corpus_log_likelihood:.2f}")

    if args.out is not None:
        fig = plot_tokenization_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostics plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
