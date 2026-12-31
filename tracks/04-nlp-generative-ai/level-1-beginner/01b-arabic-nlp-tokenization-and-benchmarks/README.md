[المحطة السابقة: تطبيع النصوص وتقطيعها](../01-text-normalization-and-tokenization/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تمثيلات النصوص والتضمينات](../02-text-representations-and-embeddings/README.md)

---

# المحطة 01b — `Arabic NLP, Dialectal Tokenization & Benchmarks` | معالجة العربية وتقطيع اللهجات والمقاييس العربية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-1-beginner/01b-arabic-nlp-tokenization-and-benchmarks/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` بحتمية كاملة ورسوم `PNG` تشخيصية مدمجة) |
| **الوقت الواقعي** | **120 دقيقة** (`25 د` تحليل ضريبة التقطيع العربي وانكماش نافذة السياق + `40 د` قياس الفصحى واللهجات السعودية والمصرية والشامية والتبديل اللغوي عبر `cl100k` و`o200k` ومقطّع `Rust` مخصص + `30 د` تحليل اللواصق والتهجئة اللهجية وإتمام `# TODO` + `25 د` خريطة المقاييس والنماذج العربية وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 01 — تطبيع النصوص وتقطيعها](../01-text-normalization-and-tokenization/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/arabic_dialect_fertility_lab.py`](examples/arabic_dialect_fertility_lab.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_arabic_nlp_fertility_checkpoint.py`](tests/test_arabic_nlp_fertility_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تواجه الفرق الهندسية التي تبني تطبيقات عربية على النماذج اللغوية العالمية تحدياً عملياً يتجاوز جودة الترجمة: **ضريبة التقطيع العربي (`Arabic Token Fertility Tax`)**. عندما يُدرَّب مقطّع النموذج بغالبية ساحقة من النصوص الإنجليزية (مثل `cl100k_base`)، تحتاج الجملة العربية الواحدة إلى `3x` حتى `4x` ضعف عدد الرموز مقارنة بالمعنى نفسه بالإنجليزية؛ ويتضاعف هذا الأثر في اللهجات العربية (السعودية والخليجية والمصرية والشامية) والكتابة المختلطة بالتبديل اللغوي (`Code-Switching`) مثل رسائل المطورين ودعم العملاء.

يقيس هذا المختبر الظاهرة بالأرقام الدقيقة محلياً دون أي مكالمات شبكية:
- **مجموعة بيانات متوازية من 6 تنويعات لغوية:** مقارنة الجمل التقنية واليومية ذاتها عبر **الإنجليزية (`English`)**، و**العربية الفصحى المعاصرة (`MSA`)**، و**اللهجة السعودية والخليجية (`Saudi/Gulf`)**، و**اللهجة المصرية (`Egyptian`)**، و**اللهجة الشامية (`Levantine`)**، و**التبديل اللغوي العربي الإنجليزي (`AR-EN Code-Switching`)**.
- **قياس ثلاثي المقطّعات:** مقارنة `tiktoken` (`cl100k_base` مقابل `o200k_base`) ضد مقطّع **`Rust ByteLevel BPE`** مدرّب ومكيّف للنصوص العربية واللهجية؛ وإثبات خفض رموز العربية بنحو `52%` عند الانتقال من `cl100k_base` إلى `o200k_base`، وبأكثر من `64%` عبر المقطّع العربي المكيّف.
- **تشريح اللواصق وتنوع التهجئة اللهجية:** قياس أثر التصاق السوابق العربية (`و` و`ف` و`ب` و`ل` و`ال` مثل `وبمعالجتها` و`للمستخدمين`) وتباين التهجئة اللهجية (`ماعندي` مقابل `ما عندي`، و`عشان` مقابل `علشان`، و`وش` مقابل `شو`) على انفجار عدد الرموز.
- **تأطير مشهد المقاييس والنماذج المفتوحة للعربية (2026):** ربط نتائج التقطيع بمقاييس التقييم المعيارية (**`ArabicMMLU`** و**`AlGhafa`** و**`Open Arabic LLM Leaderboard`**) وبالنماذج مفتوحة الأوزان (**`ALLaM`** و**`Jais`** و**`CAMeLBERT`** و**`Qwen2.5`/`Qwen3`**) مع مقتطف `Colab` جاهز لفحص مقطّعات `Hugging Face` الحية.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **استدعاء واجهات برمجة سحابية على نصوص عربية ولهجية** | **اختيار نماذج بمقطّعات حديثة متعددة اللغات (`o200k_base` أو `Qwen2.5`/`Qwen3` أو `ALLaM`) مع تسعير محسوب لكل `1M` كلمة عربية لا لكل رمز** | إذا تجاوزت الفاتورة العربية ميزانية الخدمة، استضف نموذجاً عربي التوجه مفتوح الأوزان مثل `ALLaM` أو `Qwen3` | مقارنة أسعار واجهات النماذج بسعر الرمز الواحد دون ضربه في معامل التكافؤ العربي $\rho_{\text{AR/EN}}$ |
| **تصنيف سريع أو استخراج كيانات (`NER`) على الفصحى واللهجات** | **عائلة `CAMeLBERT` (`MSA` / `DA` / `Mix`) بقاموس عربي أصيل وزمن استجابة ملي ثانية** | انتقل إلى نموذج توليدي كبير (`ALLaM` / `Qwen`) فقط للمهام التوليدية المعقدة أو التلخيص الحر | استخدام نموذج إنجليزي المقطّع لمهام التصنيف العربي عالية الكثافة |
| **ضبط دقيق أو تدريب مستمر لمجال عربي خاص (قانوني أو مصرفي أو صحي)** | **فحص `Fertility` على عينة حقيقية من اللهجة والمجال قبل التدريب، والنظر في توسيع القاموس (`Vocabulary Expansion`) كما في `ALLaM`** | اكتفِ بتقنية `LoRA` دون تعديل القاموس إذا كان `Fertility` النموذج الأساسي أقل من `1.8` على بياناتك | تدريب نموذج طويل السياق على بيانات عربية بمقطّع قديم يتجاوز فيه `Fertility` القيمة `3.5` |

> **متى تضاعف ضريبة التقطيع العربي فاتورة واجهات البرمجة وتخنق نافذة السياق؟**
> 1. **الوهم المالي لسعر الرمز الواحد:** نموذج يبدو أرخص بنسبة `30%` لكل مليون رمز لكنه يملك معامل تكافؤ عربي $\rho = 3.5$ يصبح فعلياً **أغلى بأكثر من الضعف** من نموذج حديث بمعامل $\rho = 1.5$ على المحتوى العربي نفسه.
> 2. **انكماش نافذة السياق الفعلية (`Context-Window Shrinkage`):** نافذة `8,192` رمزاً تتسع لقرابة `8,000` كلمة إنجليزية على `cl100k_base`، لكنها تنكمش إلى نحو `2,050` كلمة عربية فقط في اللهجات السعودية والمصرية — ما يقطع مستندات `RAG` العربية مبكراً ويرفع زمن التوليد (`TTFT` و`OTPS`).
> 3. **تضخم التباين في التهجئة غير المعيارية:** كتابة المستخدمين لللهجة بطرق متعددة (`ماعندي` / `ما عندي`، `علشان` / `عشان`) تشتّت دمج `BPE` فتفقد الكلمة تمثيلها الموحد وتتحول إلى شظايا حروف منفصلة.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    CORP["Parallel 6-Variety Corpus<br/>(EN · MSA · Saudi/Gulf · Egyptian · Levantine · Code-Switch)"] --> T1["cl100k_base<br/>(Legacy BPE)"]
    CORP --> T2["o200k_base<br/>(Modern Multilingual BPE)"]
    CORP --> T3["Arabic-Adapted BPE<br/>(Rust tokenizers)"]
    T1 --> TAX["Fertility · Parity rho · 8k Shrinkage · Cost Multiplier"]
    T2 --> TAX
    T3 --> TAX
    TAX --> BENCH["Arabic Evaluation Framing<br/>(ArabicMMLU · AlGhafa · OALL · ALLaM / Jais / CAMeLBERT)"]
```

### 1. نسبة التكافؤ عبر اللغات (`Cross-Lingual Parity Ratio`)

لأي تنويعة عربية $v \in \{\text{MSA}, \text{Saudi}, \text{Egyptian}, \text{Levantine}, \text{Code-Switch}\}$ محاذية للنص الإنجليزي نفسه:

$$\rho_v = \frac{T_v}{T_{\text{EN}}}, \qquad F_v = \frac{T_v}{W_v}$$

حيث $T_v$ مجموع الرموز و$W_v$ مجموع الكلمات في التنويعة $v$.

### 2. انكماش نافذة السياق الفعلية (`Effective Context-Window Shrinkage`)

في نافذة سياق طولها $L$ رمزاً (مثل $L = 8{,}192$)، يبلغ الحد الأقصى الفعلي لعدد الكلمات التي تستوعبها النافذة:

$$W_{\text{eff}}(L, v) = \left\lfloor \frac{L}{F_v} \right\rfloor$$

### 3. مضاعف التكلفة الفعلي لكل مليون كلمة (`Effective API Cost Multiplier`)

عند تسعير مزود الخدمة بمبلغ $c$ دولار لكل مليون رمز إدخال، تصبح التكلفة الفعلية لمعالجة مليون كلمة من التنويعة $v$ ومضاعف التكلفة مقارنة بالإنجليزية:

$$\text{Cost}_{1\text{M words}}(v) = c \cdot F_v, \qquad \text{Cost Multiplier}_v = \frac{T_v}{T_{\text{EN}}} = \rho_v$$

---

## 3. خريطة المقاييس والنماذج المفتوحة للعربية (2026)

| المقياس أو النموذج | الفئة | نطاق التغطية واللهجات | الاستخدام الهندسي الموصى به |
| :--- | :--- | :--- | :--- |
| **`ArabicMMLU`** | مقياس تقييم | 40 مهمة متعددة التخصصات من الاختبارات المدرسية والجامعية في 8 دول عربية (`MSA`) | قياس المعرفة الأكاديمية والعلمية العربية الأصلية غير المترجمة آلياً |
| **`AlGhafa`** | مقياس تقييم | أسئلة اختيار من متعدد عربية أصيلة تشمل الفهم القرائي والمشاعر والثقافة وبعض اللهجات | اختبار الفهم الثقافي واللغوي العربي المتنوع بجانب `ArabicMMLU` |
| **`Open Arabic LLM Leaderboard`** | لوحة قياس موحّدة | تجمع `ArabicMMLU` و`AlGhafa` و`ACVA` والامتحانات العربية في تقييم قابل للمقارنة | مقارنة النماذج المفتوحة (`ALLaM` و`Jais` و`Qwen`) قبل الاعتماد الإنتاجي |
| **`ALLaM` / `Jais` / `Qwen2.5-3`** | نماذج توليدية مفتوحة | العربية والإنجليزية مع قواميس موسّعة للعربية لتقليل `Fertility` | التوليد والردود الذكية و`RAG` وتطبيقات المؤسسات العربية |
| **`CAMeLBERT`** | نماذج تشفير (`Encoder`) | نسخ مخصصة لأنماط `MSA` و`DA` (اللهجات) و`CA` و`Mix` | التصنيف السريع واستخراج الكيانات المسماة وتحليل المشاعر بتكلفة منخفضة |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab**) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: مقارنة `Token Fertility` ومضاعف تكلفة واجهات البرمجة عبر الإنجليزية والفصحى واللهجات السعودية والمصرية والشامية والتبديل اللغوي لكل من `cl100k_base` و`o200k_base` والمقطّع العربي المكيّف، مع مقتطف فحص مقطّع `ALLaM` المباشر وتحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` محلياً:

```bash
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/arabic_dialect_fertility_lab.py --out /tmp/sdc_t04_s01b.png
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_arabic_nlp_fertility_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Petrov et al. — Language Model Tokenizers Introduce Unfairness Between Languages (NeurIPS)](https://arxiv.org/abs/2305.15425) — الورقة المرجعية في قياس معامل التكافؤ عبر اللغات (`Parity Ratio`) وأثر التقطيع على التكلفة ونافذة السياق.
- [Koto et al. — ArabicMMLU: Assessing Massive Multitask Language Understanding in Arabic](https://arxiv.org/abs/2402.12840) — مقياس الفهم متعدد المهام بالعربية الأصيلة عبر 40 تخصصاً.
- [Almazrouei et al. — AlGhafa Evaluation Benchmark for Arabic Language Models (ArabicNLP 2023)](https://aclanthology.org/2023.arabicnlp-1.21/) — مجموعة التقييم العربية المفتوحة لقياس النماذج اللغوية.
- [Open Arabic LLM Leaderboard (Hugging Face Spaces)](https://huggingface.co/spaces/OALL/Open-Arabic-LLM-Leaderboard) — اللوحة المفتوحة القياسية لتتبع أداء النماذج العربية المحدثة.
- [Bari et al. — ALLaM: Large Language Models for Arabic and English](https://arxiv.org/abs/2407.15390) — تصميم نماذج `ALLaM` وتوسيع القاموس العربي دون نسيان الإنجليزية.
- [Sengupta et al. — Jais and Jais-chat: Arabic-Centric Foundation and Instruction-Tuned LLMs](https://arxiv.org/abs/2308.16149) — بناء نموذج عربي التوجه بمقطّع مخصص للعربية والإنجليزية.
- [Inoue et al. — CAMeLBERT: The Interplay of Variant, Size, and Task Type in Arabic Pre-trained Language Models](https://arxiv.org/abs/2103.06678) — أثر تنويع البيانات بين الفصحى واللهجات على نماذج التشفير العربية.

### شروحات فيديو مختارة (YouTube)
- [AI Decoded بالمصري — Tokenization for Arabic (NLP — Part 4)](https://www.youtube.com/watch?v=b1rU7a2LqYs) *(AR — شرح عربي تطبيقي لأثر التقطيع و`tiktoken` على النصوص العربية وزيادة عدد الرموز)*.
- [Hugging Face — Unigram Tokenization](https://www.youtube.com/watch?v=TGZfZVuF9Yc) *(EN — شرح خوارزمية `Unigram` الشائعة في نماذج التقطيع متعدد اللغات)*.

---

[المحطة السابقة: تطبيع النصوص وتقطيعها](../01-text-normalization-and-tokenization/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تمثيلات النصوص والتضمينات](../02-text-representations-and-embeddings/README.md)
