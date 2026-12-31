[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى التالي: المتوسط](../level-2-intermediate/README.md)

---

# المستوى الأول: المبتدئ — `Level 1: Beginner`

> **المسار:** اللغة والذكاء التوليدي (`NLP & Generative AI`) · **المحطات:** `01`، `01b`، `02` – `04` (5 محطات) · **المشروع الختامي:** [`project-text-classifier-or-summarizer`](project-text-classifier-or-summarizer/README.md)

يرسّخ هذا المستوى المهارات التأسيسية لمعالجة اللغات الطبيعية وبداية الذكاء التوليدي: التطبيع الواعي بالمهمة للنصوص العربية ومقطّعات `tokenizers` (`BPE` و`WordPiece` و`Unigram`)، وتحليل ضريبة التقطيع العربي واللهجات السعودية والمصرية والشامية والتبديل اللغوي ومقاييس `ArabicMMLU` و`AlGhafa`، وتمثيلات `TF-IDF (char+word)` مع `Monroe Log-Odds` وتضمينات `BertModel` السياقية المقنّعة، وتقييم التوليد والتصنيف عبر `chrF++` و`rapidfuzz` واختبارات `CheckList` السلوكية، والنماذج اللغوية السببية (`Qwen2ForCausalLM` و`KV-Cache` و`BPB` و`Min-p`).

> **ملاحظة دمج منهجي (إزالة التكرار):** دُمجت محطة هندسة الأوامر (`Prompting`) لتوحيد المنهج وتفادي التكرار داخل [**المسار 01 — المحطة 03: تصميم الأوامر والمخرجات المهيكلة**](../../01-ai-engineering/level-1-beginner/03-prompt-design-and-structured-output/README.md)؛ راجعها هناك إن رغبت في تعميق أنماط التوجيه والمخرجات المهيكلة.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **01** | [تطبيع النصوص وتقطيعها (Tokenization) — **Text normalization and tokenization**](01-text-normalization-and-tokenization/README.md) | Colab Notebook | [`arabic_bpe_tokenizer.py`](01-text-normalization-and-tokenization/examples/arabic_bpe_tokenizer.py) |
| **01b** | [معالجة العربية وتقطيع اللهجات والمقاييس العربية — **Arabic NLP, dialectal tokenization & benchmarks**](01b-arabic-nlp-tokenization-and-benchmarks/README.md) | Colab Notebook | [`arabic_dialect_fertility_lab.py`](01b-arabic-nlp-tokenization-and-benchmarks/examples/arabic_dialect_fertility_lab.py) |
| **02** | [تمثيلات النصوص والتضمينات (Embeddings) — **Text representations and embeddings**](02-text-representations-and-embeddings/README.md) | Colab Notebook | [`tfidf_and_embeddings_search.py`](02-text-representations-and-embeddings/examples/tfidf_and_embeddings_search.py) |
| **03** | [مهام معالجة اللغة ومقاييس تقييمها — **NLP tasks and metrics**](03-nlp-tasks-and-metrics/README.md) | Colab Notebook | [`nlp_evaluation_metrics.py`](03-nlp-tasks-and-metrics/examples/nlp_evaluation_metrics.py) |
| **04** | [أساسيات النماذج اللغوية — **Language models basics**](04-language-models-basics/README.md) | Colab Notebook | [`ngram_lm_sampling.py`](04-language-models-basics/examples/ngram_lm_sampling.py) |
| **المشروع** | [**مشروع المستوى: مصنّف نصوص أو ملخص ذكي — Text classifier or summarizer**](project-text-classifier-or-summarizer/README.md) | Capstone Project | [`starter/nlp_triage_pkg/evaluate.py`](project-text-classifier-or-summarizer/starter/nlp_triage_pkg/evaluate.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 01](01-text-normalization-and-tokenization/README.md)
