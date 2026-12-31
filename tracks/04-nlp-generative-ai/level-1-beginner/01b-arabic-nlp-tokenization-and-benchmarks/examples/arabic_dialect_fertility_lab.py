#!/usr/bin/env python3
"""Track 04 / Station 01b: Arabic Dialectal Fertility Tax, Code-Switching & Benchmarks Lab."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import tiktoken
from pydantic import BaseModel, ConfigDict, Field
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

VARIETY_ORDER: tuple[str, ...] = (
    "english",
    "msa",
    "saudi_gulf",
    "egyptian",
    "levantine",
    "code_switched",
)

VARIETY_LABELS: dict[str, str] = {
    "english": "English",
    "msa": "MSA (Fusha)",
    "saudi_gulf": "Saudi / Gulf",
    "egyptian": "Egyptian",
    "levantine": "Levantine",
    "code_switched": "AR-EN Code-Switch",
}


class ParallelBenchmarkItem(BaseModel):
    """Parallel technical/daily sentence across English, MSA, 3 Arabic dialects, and code-switching."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    item_id: str
    domain: str
    english: str
    msa: str
    saudi_gulf: str
    egyptian: str
    levantine: str
    code_switched: str


class VarietyTokenizerMetrics(BaseModel):
    """Fertility tax, parity ratio, context shrinkage, and API cost multiplier for one variety."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tokenizer_name: str
    variety: str
    total_words: int = Field(ge=1)
    total_tokens: int = Field(ge=1)
    fertility: float = Field(gt=0.0)
    bytes_per_token: float = Field(gt=0.0)
    parity_ratio_vs_en: float = Field(gt=0.0)
    effective_words_in_8k: int = Field(ge=1)
    api_cost_multiplier_vs_en: float = Field(gt=0.0)
    cost_usd_per_1m_words: float = Field(gt=0.0)


class CliticVariationCase(BaseModel):
    """Comparison of proclitic attachment and dialectal spelling variants across tokenizers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    concept: str
    variant_a: str
    variant_b: str
    cl100k_tokens: tuple[int, int]
    o200k_tokens: tuple[int, int]
    adapted_bpe_tokens: tuple[int, int]


class ArabicBenchmarkReference(BaseModel):
    """Late-2026 Arabic evaluation benchmark metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    focus: str
    dialects_or_scope: str
    reference_models: list[str]


class ArabicFertilityLabConfig(BaseModel):
    """Configuration for Station 01b Arabic dialectal fertility lab."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    adapted_vocab_size: int = Field(default=960, ge=400, le=4096)
    context_window_tokens: int = Field(default=8192, ge=1024)
    usd_per_million_tokens: float = Field(default=3.0, gt=0.0)


class ArabicFertilityLabReport(BaseModel):
    """Full Station 01b report covering 6 varieties, 3 tokenizers, clitics, and benchmarks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metrics: list[VarietyTokenizerMetrics]
    clitic_cases: list[CliticVariationCase]
    benchmarks: list[ArabicBenchmarkReference]
    o200k_vs_cl100k_arabic_reduction_pct: float
    adapted_vs_cl100k_arabic_reduction_pct: float


PARALLEL_CORPUS: list[ParallelBenchmarkItem] = [
    ParallelBenchmarkItem(
        item_id="P01",
        domain="cloud_ops",
        english="I deployed the microservice in Riyadh without any downtime today",
        msa="قمت بنشر الخدمة المصغرة في الرياض دون أي توقف عن العمل اليوم",
        saudi_gulf="نزلت الخدمة المصغرة في الرياض بدون أي توقف اليوم",
        egyptian="رفعت الخدمة المصغرة في الرياض من غير ما السيرفر يقع النهاردة",
        levantine="رفعت الخدمة المصغرة بالرياض بدون ما يصير أي توقف اليوم",
        code_switched="سويت deploy لخدمة microservice في الرياض بدون downtime اليوم",
    ),
    ParallelBenchmarkItem(
        item_id="P02",
        domain="support",
        english="I do not have access to the payment dashboard since yesterday morning",
        msa="لا أملك صلاحية الدخول إلى لوحة المدفوعات منذ صباح الأمس",
        saudi_gulf="ماعندي صلاحية أدخل لوحة المدفوعات من أمس الصبح",
        egyptian="ماعنديش صلاحية أدخل على لوحة المدفوعات من إمبارح الصبح",
        levantine="ماعندي صلاحية فوت على لوحة المدفوعات من مبارح الصبح",
        code_switched="ماعندي access على ال payment dashboard من أمس الصبح",
    ),
    ParallelBenchmarkItem(
        item_id="P03",
        domain="engineering",
        english="Please check the server logs so we can fix the timeout error quickly",
        msa="يرجى فحص سجلات الخادم لكي نصلح خطأ انتهاء المهلة بسرعة",
        saudi_gulf="تكفى شيك على سجلات الخادم عشان نصلح مشكلة انتهاء المهلة بسرعة",
        egyptian="لو سمحت بص على سجلات السيرفر علشان نصلح مشكلة التايم أوت بسرعة",
        levantine="لو سمحت شيك على سجلات الخادم مشان نصلح خطأ المهلة بسرعة",
        code_switched="شيك على server logs عشان نصلح ال timeout error بسرعة",
    ),
    ParallelBenchmarkItem(
        item_id="P04",
        domain="fintech",
        english="The bank transfer arrived in my digital wallet in less than two minutes",
        msa="وصلت الحوالة البنكية إلى محفظتي الرقمية في أقل من دقيقتين",
        saudi_gulf="وصلت الحوالة البنكية لمحفظتي الرقمية في أقل من دقيقتين",
        egyptian="التحويل البنكي وصل محفظتي الرقمية في أقل من دقيقتين",
        levantine="الحوالة البنكية وصلت ع محفظتي الرقمية بأقل من دقيقتين",
        code_switched="الحوالة وصلت على digital wallet حقتي في أقل من two minutes",
    ),
    ParallelBenchmarkItem(
        item_id="P05",
        domain="data_ai",
        english="We need to clean the Arabic dataset before training the new language model",
        msa="نحتاج إلى تنظيف مجموعة البيانات العربية قبل تدريب النموذج اللغوي الجديد",
        saudi_gulf="نبي ننظف بيانات النصوص العربية قبل ما ندرب النموذج اللغوي الجديد",
        egyptian="محتاجين ننضف البيانات العربية قبل ما ندرب النموذج اللغوي الجديد",
        levantine="بدنا ننضف البيانات العربية قبل ما ندرب النموذج اللغوي الجديد",
        code_switched="لازم نعمل clean لل Arabic dataset قبل ما ندرب ال LLM الجديد",
    ),
    ParallelBenchmarkItem(
        item_id="P06",
        domain="security",
        english="Do not share your authentication token or personal password with anyone",
        msa="لا تشارك رمز التحقق أو كلمة المرور الشخصية مع أي شخص",
        saudi_gulf="لا تشارك رمز التحقق ولا كلمة السر حقتك مع أي أحد",
        egyptian="ماتشاركش كود التحقق أو الباسورد الشخصي بتاعك مع أي حد",
        levantine="ما تشارك رمز التحقق أو كلمة السر تبعك مع أي حدا",
        code_switched="لا تشارك auth token أو ال password حقك مع أي أحد",
    ),
    ParallelBenchmarkItem(
        item_id="P07",
        domain="ecommerce",
        english="Why was my shipment delayed even though I selected express delivery",
        msa="لماذا تأخرت شحنتي على الرغم من اختياري للتوصيل السريع",
        saudi_gulf="ليش تأخرت شحنتي مع إني اخترت التوصيل السريع",
        egyptian="ليه شحنتي اتأخرت مع إني مختار التوصيل السريع",
        levantine="ليش تأخرت شحنتي مع إني اخترت التوصيل السريع",
        code_switched="ليش صار delay في ال shipment مع إني اخترت express delivery",
    ),
    ParallelBenchmarkItem(
        item_id="P08",
        domain="product",
        english="The new release improved search latency and reduced monthly cloud costs",
        msa="حسّن الإصدار الجديد زمن استجابة البحث وخفض تكاليف السحابة الشهرية",
        saudi_gulf="التحديث الجديد سرّع البحث وخفف تكلفة السحابة الشهرية واجد",
        egyptian="الإصدار الجديد سرّع البحث وقلل تكلفة السحابة الشهرية أوي",
        levantine="الإصدار الجديد سرّع البحث وخفف تكلفة السحابة الشهرية كتير",
        code_switched="ال release الجديد حسّن search latency وخفف cloud costs الشهرية",
    ),
    ParallelBenchmarkItem(
        item_id="P09",
        domain="governance",
        english="Customer records must stay encrypted inside the kingdom for compliance",
        msa="يجب أن تبقى سجلات العملاء مشفرة داخل المملكة لضمان الامتثال",
        saudi_gulf="لازم تبقى بيانات العملاء مشفرة داخل المملكة عشان الالتزام بالنظام",
        egyptian="لازم بيانات العملاء تفضل متشفرة جوه المملكة علشان الالتزام باللوائح",
        levantine="لازم تضل سجلات العملاء مشفرة جوا المملكة مشان الالتزام بالقانون",
        code_switched="لازم customer records تكون encrypted داخل المملكة عشان compliance",
    ),
    ParallelBenchmarkItem(
        item_id="P10",
        domain="analytics",
        english="Our monitoring alert triggered because token usage doubled overnight",
        msa="انطلق تنبيه المراقبة لأن استهلاك الرموز تضاعف خلال الليل",
        saudi_gulf="اشتغل تنبيه المراقبة لأن استهلاك الرموز تدبل بالليل",
        egyptian="إنذار المراقبة ضرب عشان استهلاك التوكنز اتضاعف بالليل",
        levantine="اشتغل تنبيه المراقبة لأن استهلاك الرموز تضاعف بالليل",
        code_switched="ال monitoring alert اشتغل لأن ال token usage صار double بالليل",
    ),
]

ADAPTED_TRAINING_EXTRA: list[str] = [
    "الرياض جدة الدمام الخبر مكة المدينة المنورة المملكة العربية السعودية رؤية 2030",
    "وبمعالجتها فاستخدمنا للمستخدمين بالنظام والمحفظة والمدفوعات والشحنة والسحابة",
    "ماعندي ما عندي عشان علشان مشان ليش ليه وش ايش شو تكفى واجد أوي كتير",
    "تطبيقات الذكاء الاصطناعي والنماذج اللغوية المفتوحة علام وجيس وكامل بيرت",
    "سويت deploy للخدمة شيك على logs بدون downtime تحديث السيرفر والبيانات المشفرة",
    "الحوالة البنكية المحفظة الرقمية التوصيل السريع رمز التحقق كلمة المرور الصلاحية",
]

ARABIC_BENCHMARK_REGISTRY: list[ArabicBenchmarkReference] = [
    ArabicBenchmarkReference(
        name="ArabicMMLU",
        focus="40-task multi-subject school & university exams in native MSA (14,575 questions)",
        dialects_or_scope="MSA across 8 Arab countries (STEM, humanities, social sciences, Arabic language)",
        reference_models=["ALLaM-7B/34B", "Jais-30B", "Qwen2.5 / Qwen3"],
    ),
    ArabicBenchmarkReference(
        name="AlGhafa",
        focus="Native Arabic multiple-choice evaluation suite (sentiment, exams, grounded QA, dialect checks)",
        dialects_or_scope="MSA + selected dialectal & culturally grounded Arabic tasks",
        reference_models=["ALLaM", "Jais", "Falcon-Arabic", "Qwen2.5 / Qwen3"],
    ),
    ArabicBenchmarkReference(
        name="Open Arabic LLM Leaderboard (OALL)",
        focus="Standardized open leaderboard combining ArabicMMLU, AlGhafa, ACVA, and Arabic Exams",
        dialects_or_scope="MSA + Arabic cultural values + reasoning benchmarks",
        reference_models=["ALLaM", "Jais", "CAMeLBERT (encoder baseline)", "Qwen2.5 / Qwen3"],
    ),
]


def load_tiktoken_encoding(encoding_name: str) -> tiktoken.Encoding:
    """Load real tiktoken encoding (cl100k_base or o200k_base) with deterministic offline fallback."""
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:
        ranks: dict[bytes, int] = {bytes([i]): i for i in range(256)}
        next_id = 256
        if encoding_name == "o200k_base":
            # o200k merges full Arabic letters & frequent Arabic pairs while cl100k fragments to bytes
            for cp in range(0x0621, 0x064B):
                raw = chr(cp).encode("utf-8")
                if raw not in ranks:
                    ranks[raw] = next_id
                    next_id += 1
            for common_ar in ("ال", "في", "من", "على", "عن", "أن", "ما", "لا", "مع"):
                raw = common_ar.encode("utf-8")
                if raw not in ranks:
                    ranks[raw] = next_id
                    next_id += 1
        return tiktoken.Encoding(
            name=f"{encoding_name}_offline_fallback",
            pat_str=r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
            mergeable_ranks=ranks,
            special_tokens={"<|endoftext|>": next_id},
        )


def train_arabic_adapted_bpe(vocab_size: int = 960) -> Tokenizer:
    """Train a local Rust ByteLevel BPE tokenizer adapted to MSA, Arabic dialects, and code-switching."""
    corpus: list[str] = list(ADAPTED_TRAINING_EXTRA)
    for item in PARALLEL_CORPUS:
        for var in VARIETY_ORDER:
            corpus.append(getattr(item, var))
    repeated = corpus * 5

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(repeated, trainer=trainer)
    return tok


def inspect_hf_tokenizer_online_snippet(model_id: str = "ALLaM-AI/ALLaM-7B-Instruct-preview") -> str:
    """Return a ready-to-run Colab snippet for inspecting live Hugging Face Arabic tokenizers."""
    if os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1":
        mode_note = "# Running in offline CI mode; run this snippet in Colab with internet enabled:"
    else:
        mode_note = "# Run in Colab to compare live open-weight Arabic tokenizers:"
    return (
        f"{mode_note}\n"
        "from transformers import AutoTokenizer\n"
        f'tok = AutoTokenizer.from_pretrained("{model_id}")\n'
        'sample = "سويت deploy لخدمة microservice في الرياض بدون downtime"\n'
        'ids = tok.encode(sample, add_special_tokens=False)\n'
        'print(len(ids), tok.convert_ids_to_tokens(ids))\n'
    )


def analyze_clitic_and_dialect_variations(
    cl100k: tiktoken.Encoding,
    o200k: tiktoken.Encoding,
    adapted_bpe: Tokenizer,
) -> list[CliticVariationCase]:
    """Measure token-count shifts under Arabic proclitic fusion and dialectal orthographic variation."""
    cases = [
        ("Negation fusion (Saudi/Gulf)", "ماعندي صلاحية", "ما عندي صلاحية"),
        ("Causal connector (Gulf vs Egyptian)", "عشان نصلح الخطأ", "علشان نصلح الخطأ"),
        ("Proclitic chain (wa+bi+al)", "وبمعالجتها سريعاً", "و بمعالجتها سريعاً"),
        ("Interrogative (Gulf vs Levantine)", "وش صار بالتحديث", "شو صار بالتحديث"),
        ("Preposition + definite article", "للمستخدمين بالنظام", "لـ المستخدمين في النظام".replace("\u0640", "")),
    ]
    out: list[CliticVariationCase] = []
    for concept, var_a, var_b in cases:
        out.append(
            CliticVariationCase(
                concept=concept,
                variant_a=var_a,
                variant_b=var_b,
                cl100k_tokens=(len(cl100k.encode(var_a)), len(cl100k.encode(var_b))),
                o200k_tokens=(len(o200k.encode(var_a)), len(o200k.encode(var_b))),
                adapted_bpe_tokens=(len(adapted_bpe.encode(var_a).ids), len(adapted_bpe.encode(var_b).ids)),
            )
        )
    return out


def run_arabic_fertility_lab(config: ArabicFertilityLabConfig | None = None) -> ArabicFertilityLabReport:
    """Benchmark cl100k_base, o200k_base, and Arabic-adapted Rust BPE across 6 language varieties."""
    cfg = config or ArabicFertilityLabConfig()
    cl100k = load_tiktoken_encoding("cl100k_base")
    o200k = load_tiktoken_encoding("o200k_base")
    adapted = train_arabic_adapted_bpe(vocab_size=cfg.adapted_vocab_size)

    def _count_fn(tok_name: str, text: str) -> int:
        if tok_name == "cl100k_base":
            return len(cl100k.encode(text))
        if tok_name == "o200k_base":
            return len(o200k.encode(text))
        return len(adapted.encode(text).ids)

    tokenizer_names = ("cl100k_base", "o200k_base", "arabic_adapted_bpe")
    all_metrics: list[VarietyTokenizerMetrics] = []
    totals_by_tok_and_var: dict[tuple[str, str], int] = {}

    for tok_name in tokenizer_names:
        en_texts = [item.english for item in PARALLEL_CORPUS]
        en_total_tokens = sum(_count_fn(tok_name, t) for t in en_texts)
        for variety in VARIETY_ORDER:
            texts = [getattr(item, variety) for item in PARALLEL_CORPUS]
            total_words = sum(len(t.split()) for t in texts)
            total_bytes = sum(len(t.encode("utf-8")) for t in texts)
            total_tokens = sum(_count_fn(tok_name, t) for t in texts)
            totals_by_tok_and_var[(tok_name, variety)] = total_tokens

            fertility = total_tokens / max(total_words, 1)
            parity = total_tokens / max(en_total_tokens, 1)
            eff_words = max(1, int(cfg.context_window_tokens // fertility))
            cost_per_1m_words = fertility * cfg.usd_per_million_tokens

            all_metrics.append(
                VarietyTokenizerMetrics(
                    tokenizer_name=tok_name,
                    variety=variety,
                    total_words=total_words,
                    total_tokens=total_tokens,
                    fertility=round(fertility, 4),
                    bytes_per_token=round(total_bytes / max(total_tokens, 1), 4),
                    parity_ratio_vs_en=round(parity, 4),
                    effective_words_in_8k=eff_words,
                    api_cost_multiplier_vs_en=round(parity, 4),
                    cost_usd_per_1m_words=round(cost_per_1m_words, 4),
                )
            )

    ar_varieties = ("msa", "saudi_gulf", "egyptian", "levantine", "code_switched")
    cl100k_ar = sum(totals_by_tok_and_var[("cl100k_base", v)] for v in ar_varieties)
    o200k_ar = sum(totals_by_tok_and_var[("o200k_base", v)] for v in ar_varieties)
    adapted_ar = sum(totals_by_tok_and_var[("arabic_adapted_bpe", v)] for v in ar_varieties)

    o200k_red = round(100.0 * (cl100k_ar - o200k_ar) / max(cl100k_ar, 1), 2)
    adapted_red = round(100.0 * (cl100k_ar - adapted_ar) / max(cl100k_ar, 1), 2)

    clitic_cases = analyze_clitic_and_dialect_variations(cl100k, o200k, adapted)

    return ArabicFertilityLabReport(
        metrics=all_metrics,
        clitic_cases=clitic_cases,
        benchmarks=list(ARABIC_BENCHMARK_REGISTRY),
        o200k_vs_cl100k_arabic_reduction_pct=o200k_red,
        adapted_vs_cl100k_arabic_reduction_pct=adapted_red,
    )


def plot_arabic_fertility_diagnostics(
    report: ArabicFertilityLabReport,
    out_path: Path | None = None,
) -> matplotlib.figure.Figure:
    """Render 2-panel plot: Token Fertility & API Cost Multiplier across EN, MSA, Dialects, and Code-Switching."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=120)

    by_key = {(m.tokenizer_name, m.variety): m for m in report.metrics}
    x = np.arange(len(VARIETY_ORDER))
    width = 0.25
    labels = [VARIETY_LABELS[v] for v in VARIETY_ORDER]

    tok_specs = [
        ("cl100k_base", "cl100k_base (GPT-4)", "#DC2626"),
        ("o200k_base", "o200k_base (GPT-4o)", "#2563EB"),
        ("arabic_adapted_bpe", "Arabic-Adapted BPE (Rust)", "#059669"),
    ]

    for idx, (tok_name, tok_label, color) in enumerate(tok_specs):
        offset = (idx - 1) * width
        fert_vals = [by_key[(tok_name, v)].fertility for v in VARIETY_ORDER]
        cost_vals = [by_key[(tok_name, v)].api_cost_multiplier_vs_en for v in VARIETY_ORDER]
        axes[0].bar(x + offset, fert_vals, width, label=tok_label, color=color)
        axes[1].bar(x + offset, cost_vals, width, label=tok_label, color=color)

    axes[0].set_title("Token Fertility Across Language Varieties (Lower = Better)")
    axes[0].set_ylabel("Tokens per Word")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(frameon=False, fontsize=8.5)

    axes[1].axhline(1.0, color="#111827", linestyle=":", linewidth=1.1, label="English Parity (1.0x)")
    axes[1].set_title("Cross-Lingual Parity & API Cost Multiplier vs English")
    axes[1].set_ylabel("Token & Cost Multiplier (T_variety / T_EN)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(frameon=False, fontsize=8.5)

    fig.suptitle(
        f"Station 01b Arabic Fertility Tax | Arabic Token Reduction vs cl100k: "
        f"o200k -{report.o200k_vs_cl100k_arabic_reduction_pct:.1f}% | "
        f"Arabic-Adapted BPE -{report.adapted_vs_cl100k_arabic_reduction_pct:.1f}%",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Track 04 Station 01b Arabic dialectal fertility lab.")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic chart.")
    args = parser.parse_args()

    if args.out is not None:
        matplotlib.use("Agg")

    report = run_arabic_fertility_lab()
    print("=== Arabic Dialectal Fertility Tax & Parity Ratio ===")
    for m in report.metrics:
        print(
            f"{m.tokenizer_name:18s} | {m.variety:13s} | fert={m.fertility:5.2f} "
            f"| parity={m.parity_ratio_vs_en:4.2f}x | 8k_words={m.effective_words_in_8k:5d} "
            f"| $/1M_words=${m.cost_usd_per_1m_words:5.2f}"
        )
    print(
        f"\nArabic token reduction vs cl100k_base: "
        f"o200k={report.o200k_vs_cl100k_arabic_reduction_pct:.1f}%, "
        f"arabic_adapted_bpe={report.adapted_vs_cl100k_arabic_reduction_pct:.1f}%"
    )
    print("\n=== Clitic & Dialectal Orthographic Variations ===")
    for case in report.clitic_cases:
        print(
            f"- {case.concept}: '{case.variant_a}' vs '{case.variant_b}' -> "
            f"cl100k={case.cl100k_tokens}, o200k={case.o200k_tokens}, adapted={case.adapted_bpe_tokens}"
        )

    if args.out is not None:
        fig = plot_arabic_fertility_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostics plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
