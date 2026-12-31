[فهرس المسار](../../README.md) · [المستوى المتوسط](../README.md) · [المحطة السابقة: تقييم جودة النصوص المولّدة](../10-generation-evaluation/README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي: المتقدم](../../level-3-advanced/README.md)

---

# مشروع المستوى المتوسط — `Grounded RAG Assistant` | حزمة استخراج الكيانات و`CRF` والتوليد المقيّد عبر `FSM` والتقييم الموثّق

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`04-nlp-generative-ai`) — مشروع المستوى المتوسط (`Level 2 Capstone`) |
| **الوقت الواقعي** | **480 دقيقة (`8 ساعات`)** (`120 د` بناء مستخرج الكيانات ثنائي اللغة `BertForTokenClassification` + `LinearChainCRF` ومحاذاة `-100` عبر `word_ids()` ومقياس `Strict Span F1` + `120 د` بناء التوليد المقيّد عبر `Qwen2ForCausalLM` و`FSMConstrainedLogitsProcessor` و`Min-p` وتطابق `KV-Cache` + `120 د` قياس `BPB` العادل بين المقطّعات ومقياس `sacrebleu` `chrF++` وحفظ `SafeTensors` مع بصمة `SHA-256` وكشف العبث + `120 د` اختبارات `pytest` وتوثيق معرض الأعمال) |
| **بيئة التشغيل** | `CPU` محلي (حزمة `Python` معيارية عبر `starter/pyproject.toml` بلا أي اتصال شبكي، مع حفظ `SafeTensors` واختبارات `pytest` حتمية) |
| **المتطلبات السابقة** | إكمال محطات المستوى المتوسط (`06` و`07` و`08` و`10`) |
| **الحزم الفعلية** | `torch>=2.5`، `transformers>=4.46`، `tokenizers>=0.20`، `safetensors>=0.4`، `sacrebleu>=2.4`، `pydantic>=2.9`، `numpy>=1.26` |
| **الشهادة المقترحة** | [Google Cloud Generative AI Leader](https://cloud.google.com/learn/certification/generative-ai-leader) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/nlp_seq_gen_pkg/`](starter/nlp_seq_gen_pkg/__init__.py) · [`starter/nlp_seq_gen_pkg/artifacts_and_cli.py`](starter/nlp_seq_gen_pkg/artifacts_and_cli.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |

---

## 1. المشكلة الهندسية ونطاق المشروع

يركّز هذا المشروع الختامي على صميم مهارات **المستوى المتوسط في مسار اللغة والذكاء التوليدي (`NLP & Generative AI`)** داخل حزمة معيارية إنتاجية (`nlp_seq_gen_pkg`) تحوّل المستندات العربية والإنجليزية إلى كيانات مستخرجة بدقة وتقارير `JSON` موثّقة ومقيّمة إحصائياً ومحفوظة بأمان، دون تكرار أنظمة قواعد المتجهات المغطاة في المسار الهندسي:

> **ربط المسارات (`Vector-DB RAG`):** إذا كان هدفك بناء خدمة `RAG` إنتاجية كاملة تعتمد على قواعد المتجهات والاسترجاع الهجين و`FastAPI`، فراجع [مشروع المستوى المتوسط في المسار 01 (`project-document-qa-rag-citations`)](../../../01-ai-engineering/level-2-intermediate/project-document-qa-rag-citations/README.md) و[المحطة `08`: خطوط `RAG` والاستشهادات](../../../01-ai-engineering/level-2-intermediate/08-rag-pipelines-and-citations/README.md). أما هنا فنُتقن طبقة **النماذج اللغوية والتسلسلات والمخرجات المقيّدة والتقييم والحفظ الآمن** التي تقوم عليها كل تطبيقات الذكاء التوليدي المتقدمة.

1. **استخراج الكيانات ثنائي اللغة بمحاذاة `-100` و`Linear-Chain CRF` (`ner_crf.py`):** تشغيل مشفّر **`BertForTokenClassification`** من `BertConfig` صريح مع مقطّع `Rust WordPiece` المحلي واستخدام `word_ids()` لإسناد وسوم `BIO` إلى أول مقطع فرعي لكل كلمة فقط وتجاهل الباقي (`-100`)، ثم تدريب طبقة **`LinearChainCRF`** بحساب `Forward LogSumExp` وفك **`Viterbi`** لضمان **`0`** انتقالات `BIO` غير قانونية وقياس **`Strict Entity Span F1`**.
2. **التوليد المقيّد بآلة الحالة المحدودة مع `KV-Cache` وتقييم `BPB` و`chrF++` (`constrained_gen.py`):** تشغيل **`Qwen2ForCausalLM`** من `Qwen2Config` صريح مع **`FSMConstrainedLogitsProcessor`** و**`MinPLogitsProcessor`** و`use_cache=True` (مع التحقق العددي من تطابق `KV-Cache` بدقة `< 1e-4`) لتوليد تقارير `GroundedEntityReport` مطابقة لعقد **`Pydantic v2 (extra="forbid")`** بنسبة **`100%`**، مع قياس **`BPB` (`Bits-Per-Byte`)** العادل بين المقطّعات ومقياس **`sacrebleu` `chrF++`** الصرفي العربي.
3. **أمن الحفظ والاستعادة عبر `SafeTensors` وبصمة `SHA-256` والواجهة الطرفية (`artifacts_and_cli.py`):** حفظ أوزان كلا النموذجين بصيغة **`safetensors.torch`** (بلا `pickle`) وحساب بصمة **`SHA-256`** والتحقق من كشف أي عبث بالملفات ومن تطابق الأوزان والمخرجات (`torch.allclose`) بعد إعادة التحميل، وتصدير تقرير `L2NLPBenchmarkReport`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **استخراج الكيانات المسماة بالعربية (`NER`)** | **مشفّر `BERT/ModernBERT` + محاذاة `-100` عبر `word_ids()` + `Linear-Chain CRF` + `Strict Span F1`** | استخدم استخراجاً توليدياً مقيّداً عبر `FSM` عند الحاجة لأنواع كيانات مفتوحة تتغير باستمرار | قياس جودة `NER` بدقة الرموز (`Token Accuracy`) أو ترك `argmax` ينتج انتقالات `O -> I-ORG` |
| **ضمان عقود `JSON` الموثّقة في التوليد** | **`FSMConstrainedLogitsProcessor` (أو `XGrammar`/`Outlines`) + `Min-p` + `Pydantic v2 (extra="forbid")`** | أضف خطوة تفكير حرة أولى (`Two-Pass`) إذا تطلّب التقرير استدلالاً متعدد الخطوات | الاعتماد على تعبيرات `regex` بعد التوليد أو تجاهل الحقول الزائدة عبر `extra="ignore"` |
| **مقارنة النماذج العربية وتقييم التوليد** | **`BPB` العادل بين المقطّعات + `sacrebleu` `chrF++ (word_order=2)`** | أضف `LLM-as-a-Judge` معاير بالتبديل عند تقييم الصياغة المفتوحة متعددة الجمل | مقارنة `Perplexity` خام بين نموذجين بمقطّعات مختلفة أو الاكتفاء بمقياس `BLEU` للعربية |
| **تخزين ونقل أوزان `Transformers` في الإنتاج** | **`safetensors.torch` + التحقق المسبق من بصمة `SHA-256` قبل التحميل** | أضف توقيعاً رقمياً عبر `Sigstore` في بيئات النشر المنظّمة | تحميل ملفات `.pt` / `pickle` غير موثّقة البصمة أو تخطي فحص التطابق بعد الاستعادة |

---

## 2. المعمارية والرياضيات الحاكمة (`KaTeX`)

```mermaid
flowchart LR
    DOCS["Bilingual Arabic/EN Docs<br/>(DOC-01 .. DOC-10)"] --> NER["1. ner_crf.py<br/>Rust WordPiece (-100) + BertForTokenClassification<br/>Linear-Chain CRF + Viterbi (0 Illegal BIO)"]
    NER --> GEN["2. constrained_gen.py<br/>Qwen2ForCausalLM + FSMConstrainedLogitsProcessor<br/>Min-p + KV-Cache -> Pydantic v2 JSON (100%)"]
    GEN --> EVAL["Tokenizer-Fair BPB<br/>+ Arabic sacrebleu chrF++"]
    NER --> SAFE["3. artifacts_and_cli.py<br/>SafeTensors + SHA-256 + Tamper Gate"]
    GEN --> SAFE
    EVAL --> RPT["L2NLPBenchmarkReport (Pydantic v2 CLI)"]
    SAFE --> RPT
```

### المعادلات الحاكمة لخط المعالجة المتكامل

1. **دالة الخسارة الاحتمالية السالبة في طبقة `Linear-Chain CRF`:**

$$\mathcal{L}_{\text{CRF}}(x, y) = \log \sum_{y' \in \mathcal{Y}^T} \exp\!\left(s(x, y')\right) - s(x, y)$$

2. **التوزيع المقنّع بآلة الحالة المحدودة ومقياس `Bits-Per-Byte` العادل بين المقطّعات:**

$$p_{\text{FSM}}(v \mid s) = \frac{\mathbb{I}[v \in \mathcal{A}(s)]\,\exp(z_v / T)}{\sum_{u \in \mathcal{A}(s)} \exp(z_u / T)}, \qquad \text{BPB} = \frac{-\sum_{t=1}^{N}\log p(x_t \mid x_{<t})}{B_{\text{UTF-8}} \cdot \ln 2}$$

---

## 3. أعطال أنظمة التسلسلات والتوليد المقيّد ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تضخّم خسارة المقاطع الفرعية العربية في `NER`** | تدنّي `Strict Span F1` رغم ارتفاع دقة الرموز | إسناد وسوم `BIO` لجميع المقاطع الفرعية بدلاً من الأول فقط | استخدام `word_ids()` وتعيين `-100` للمقاطع التابعة و`[CLS]`/`[SEP]` |
| **2. تسرب وسوم `I-ORG` يتيمة بعد `O`** | انكسار استخراج الكيانات في مرحلة ما بعد المعالجة | فك `argmax` مستقل لكل رمز دون نمذجة انتقالات `BIO` | دمج `LinearChainCRF` بقناع الانتقالات القانونية وفك `Viterbi` |
| **3. انحراف `KV-Cache` أو كسر مخطط `JSON`** | تباين `logits` مع `use_cache=True` أو رفض `Pydantic` | غياب اختبار تطابق الذاكرة المؤقتة أو عدم تقييد `logits` | اختبار `verify_kv_cache_parity < 1e-4` وفرض `FSMConstrainedLogitsProcessor` |
| **4. تلف صامت أو عبث بملف الأوزان** | تدهور مفاجئ أو ثغرة تنفيذ شيفرة عند التحميل | الاعتماد على `pickle` دون تحقق من بصمة الملف | الحفظ عبر `safetensors.torch` وفحص `SHA-256` قبل `load_file` |

---

## 4. بنية ملفات البداية والتشغيل (`starter/`)

يوفر مجلد [`starter/`](starter/) حزمة `Python` معيارية قابلة للتثبيت والاختبار الفوري دون اتصال بالشبكة:
- [`starter/README.md`](starter/README.md) — دليل التشغيل السريع وهيكلة حزمة `nlp_seq_gen_pkg`.
- [`starter/pyproject.toml`](starter/pyproject.toml) — تعريف الحزمة وتبعياتها ومجموعة `dev` (`PEP 735`).
- [`starter/nlp_seq_gen_pkg/ner_crf.py`](starter/nlp_seq_gen_pkg/ner_crf.py) — استخراج الكيانات ثنائي اللغة (`BertForTokenClassification` + `LinearChainCRF` + `-100` + `Strict Span F1`).
- [`starter/nlp_seq_gen_pkg/constrained_gen.py`](starter/nlp_seq_gen_pkg/constrained_gen.py) — التوليد المقيّد (`Qwen2ForCausalLM` + `FSMConstrainedLogitsProcessor` + `Min-p` + `KV-Cache` + `BPB` + `chrF++`).
- [`starter/nlp_seq_gen_pkg/artifacts_and_cli.py`](starter/nlp_seq_gen_pkg/artifacts_and_cli.py) — حفظ واستعادة `SafeTensors` مع بصمة `SHA-256` وتقرير `L2NLPBenchmarkReport` والواجهة الطرفية.

```bash
# التشغيل الكامل للمشروع من مجلد المشروع
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 starter/nlp_seq_gen_pkg/artifacts_and_cli.py

# تشغيل حزمة اختبارات القبول الكاملة
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_capstone.py
```

---

## 5. معيار التقييم الذاتي (`100-Point Rubric`)

| المعيار | الوزن | الوصف ومؤشر القبول الآلي |
| :--- | :---: | :--- |
| **محاذاة `-100` و`Linear-Chain CRF` و`Strict Span F1`** | 30% | تحقق `word_ids()` -> `-100` وضمان `0` انتقالات `BIO` غير قانونية و`Strict Span F1 >= 0.85` |
| **التوليد المقيّد `FSM` وتطابق `KV-Cache` و`Min-p`** | 30% | امتثال `100%` لعقد `GroundedEntityReport` (`extra="forbid"`) وتطابق `KV-Cache < 1e-4` |
| **التقييم العادل عبر `BPB` و`sacrebleu` `chrF++`** | 20% | حساب `BPB` الحقيقي على بايتات `UTF-8` وتفوّق `chrF++` على `BLEU` في النصوص العربية |
| **سلامة `SafeTensors` وبصمة `SHA-256` ونظافة الحزمة** | 20% | تطابق أوزان ومخرجات النموذجين بعد الاستعادة (`atol=1e-6`) وكشف العبث ونجاح `pytest` بنسبة `100%` |

---

## 6. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

- [Hugging Face Transformers — Token Classification Guide](https://huggingface.co/docs/transformers/tasks/token_classification) — المرجع الرسمي لمحاذاة المقاطع الفرعية (`word_ids()` و`-100`) وتدريب نماذج استخراج الكيانات.
- [Hugging Face Transformers — Text Generation & LogitsProcessor API](https://huggingface.co/docs/transformers/main_classes/text_generation) — التوثيق الرسمي لقائمة `LogitsProcessorList` و`KV-Cache` واستراتيجيات فكّ التشفير.
- [Hugging Face SafeTensors Documentation](https://huggingface.co/docs/safetensors/en/index) — التوثيق الرسمي لحفظ واستعادة أوزان النماذج بأمان بلا `pickle`.
- [seqeval — Strict Entity-Level Span F1 Evaluation](https://github.com/chakki-works/seqeval) — المرجع المعياري لتقييم كيانات `BIO` على مستوى الامتداد الصارم.
- [Pydantic v2 Documentation](https://docs.pydantic.dev/latest/) — التوثيق الرسمي لعقود البيانات الصارمة (`ConfigDict(extra="forbid")`).
- [Willard & Louf (2023) — Efficient Guided Generation for Large Language Models (Outlines)](https://arxiv.org/abs/2307.09702) — الورقة التأسيسية لفكّ التشفير المقيّد بآلة الحالة المحدودة.
- [Nguyen et al. (ICLR 2025) — Turning Up the Heat: Min-p Sampling](https://arxiv.org/abs/2407.01082) — الورقة المرجعية لترشيح `Min-p` التكيّفي في التوليد اللغوي.

---

## 7. قائمة تسليم المشروع ومعرض الأعمال (`Portfolio`)

- [ ] اجتياز جميع الاختبارات في [`tests/test_capstone.py`](tests/test_capstone.py) دون أخطاء أو تحذيرات في أقل من `6` ثوانٍ.
- [ ] نشر حزمة `nlp_seq_gen_pkg` على GitHub مع تقرير `L2NLPBenchmarkReport` وبصمات `SafeTensors` (`SHA-256`).
- [ ] تحقيق `>= 80/100` في معيار التقييم الذاتي وتحديث [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المتقدم](../../level-3-advanced/README.md).

[فهرس المسار](../../README.md) · [المستوى المتوسط](../README.md) · [المستوى التالي: المتقدم](../../level-3-advanced/README.md)
