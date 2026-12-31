[المحطة السابقة: واجهات النماذج اللغوية والمخرجات المهيكلة](../08-llm-apis-and-structured-output/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مشروع المستوى المتوسط](../project-grounded-rag-assistant/README.md)

---

# المحطة 10 — `Generation Evaluation` | تقييم التوليد العربي ومعايرة `LLM-as-a-Judge` وترتيب `Bradley-Terry`

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-2-intermediate/10-generation-evaluation/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` بحتمية كاملة باستخدام `sacrebleu` و`rapidfuzz` و`scipy` و`numpy` و`matplotlib` و`pydantic` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` مقارنة `chrF++` ضد `BLEU` و`ROUGE-L` ومقاييس الانهيار التكراري `distinct-1/2` على النصوص العربية + `35 د` تدقيق تحيّز الموضع وتحيّز الإطالة في `LLM-as-a-Judge` ومعايرة التبديل وحساب `Cohen's kappa` + `35 د` ملاءمة نموذج `Bradley-Terry` بالإمكان الأعظم وتحويل `Elo` وفترات ثقة `Bootstrap 95%` وتأطير `ArabicMMLU` و`AlGhafa` و`Chatbot Arena` + `35 د` الدفتر والواجب وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 08 — واجهات النماذج اللغوية والمخرجات المهيكلة](../08-llm-apis-and-structured-output/README.md) · لأساسيات مقاييس `NLP` و`SacreBLEU` راجع [المستوى المبتدئ — المحطة 03](../../level-1-beginner/03-nlp-tasks-and-metrics/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/generation_eval_harness.py`](examples/generation_eval_harness.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_generation_eval_checkpoint.py`](tests/test_generation_eval_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

قياس جودة النصوص المولّدة بالعربية والإنجليزية بمجرد تداخل كلمات ساذج (`Word Overlap`) أو بانطباع يدوي عشوائي (`Vibes Eval`) يُخفي أخطر ثلاثة أعطال في تقييم النماذج اللغوية الحديثة:

1. **العمى الصرفي والانهيار التكراري (`Arabic Morphology & Degeneration Audit`):** تمنح العربية السوابق واللواحق (`بتثبيت` مقابل `تثبّت` و`بالكلمات` مقابل `الكلمات`) أشكالاً سطحية متعددة للمعنى الواحد؛ فيُعاقب مقياس `BLEU` الإجابات العربية الدقيقة ظلماً بينما يلتقط **`chrF++`** (`sacrebleu.corpus_chrf(word_order=2)`) تطابق مقاطع الأحرف والكلمات معاً! وفي المقابل قد ترفع حلقة تكرار مهلوسة بعض تداخل الكلمات السطحي بينما يكشفها فوراً انخفاض **`distinct-1 / distinct-2`** وارتفاع نسبة تكرار الثلاثيات (`repeat_3gram_ratio`).
2. **تدقيق تحيّزات `LLM-as-a-Judge` ومعايرتها (`Position & Verbosity Bias + Cohen's kappa`):** عند استخدام نموذج لغوي كحاكم زوجي (`Pairwise Judge`) لمقارنة إجابتين `A` و`B`، يعاني الحاكم الخام من **تحيّز الموضع (`Position Bias`)** وتفضيل الإجابات الإنشائية المطوّلة قليلة الفائدة (**`Verbosity / Length Bias`**). نكشف هذين التحيّزين كمياً عبر **تناسق التبديل (`A/B` مقابل `B/A`)** و**ارتباط سبيرمان (`scipy.stats.spearmanr`) مع فرق الطول**، ثم نحقّق توافقاً قوياً مع التقييم البشري المرجعي (**`Cohen's kappa >= 0.80`**) عبر **عكس الموضع وحسم التعارض كتعادل (`Swap-Symmetrization`)** وربط التقييم بمعيار دقة موثّق (`Rubric Anchoring`).
3. **ترتيب الساحة التنافسية بنموذج `Bradley-Terry` و`Bootstrap 95% CI`:** بدلاً من نسب الفوز الخام التي تتشوّه عند تفاوت صعوبة الخصوم، تلائم منصات التقييم المعيارية مثل **`Chatbot Arena`** (إلى جانب المعايير العربية المتخصصة مثل **`ArabicMMLU`** و**`AlGhafa`**) معاملات القوة الكامنة $\theta_i$ بالإمكان الأعظم (`scipy.optimize.minimize`) مع تحويل **`Elo`** وبناء **فترات ثقة `Bootstrap 95%`** للتحقق هل الفارق بين نموذجين دالٌ إحصائياً أم مجرد ضوضاء معاينة.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| سيناريو التقييم التوليدي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **مقارنة النصوص العربية والترجمة والتلخيص المرجعي** | **`sacrebleu` `chrF++ (word_order=2)` + `ROUGE-L` + بوابة `distinct-2`** | أضف `COMET` أو مقاييس تضمين دلالية للترجمة المفتوحة متعددة الصياغات | الاعتماد على `BLEU` وحده للنصوص العربية أو ادّعاء أن تداخل الكلمات يقيس الالتزام بالمصدر (`Faithfulness`) |
| **تقييم الإجابات المفتوحة والمقارنة بين نسختي الموجّه النصي (`Prompt`)** | **حاكم `LLM-as-a-Judge` زوجي مع تبديل الموضع (`A/B` و`B/A`) ومعيار تقييم صريح ومعايرة على عينة بشرية (`Cohen's kappa >= 0.75`)** | استخدم تقييماً نقطياً (`Pointwise Rubric`) لتشخيص أبعاد مستقلة عند وجود مئات النماذج | قبول أحكام تمريرة واحدة بلا تبديل موضع أو قياس التوافق مع البشر (`Golden Set`) |
| **ترتيب `3` نماذج فأكثر في لوحة صدارة داخلية أو عامة** | **تقدير `Bradley-Terry MLE` مع تحويل `Elo` وفترات ثقة `Bootstrap 95%`** | استخدم اختبار ماكنيمار (`McNemar`) أو بوتستراب زوجياً عند مقارنة نموذجين فقط على نفس المجموعة | ترتيب النماذج بنسبة الفوز الخام عند عدم تساوي أزواج المواجهات أو إعلان فائز بفترات ثقة متداخلة |
| **تقييم قدرات النماذج اللغوية العربية قبل النشر** | **دمج المعايير العربية الأصلية (`ArabicMMLU` و`AlGhafa`) مع مجموعة مهام المؤسسة الخاصة** | أضف تقييماً بشرياً أعمى باللهجات المحلية للمجالات الحساسة (القانون والطب والمالية) | الاكتفاء بمعايير إنجليزية مترجمة آلياً لا تعكس الصرف والسياق الثقافي العربي |

> **متى يفسد `LLM-as-a-Judge` تقييمك (`Self-Preference & Length Bias`)؟**
> أثبتت دراسة **`Zheng et al. (NeurIPS 2023)`** (`MT-Bench & Chatbot Arena`) أن الحاكم اللغوي غير المعاير يقع في ثلاثة أفخاخ قاتلة: **(1) تحيّز التفضيل الذاتي (`Self-Preference Bias`)** إذ يميل النموذج إلى ترجيح مخرجات عائلته نفسها لأنه يألف توزيعها الإحصائي، **(2) تحيّز الإطالة (`Length / Verbosity Bias`)** حيث يكافئ الحشو الإنشائي المزخرف على حساب الإجابة الموجزة الصحيحة، و**(3) تحيّز الموضع (`Position Bias`)** بتفضيل الإجابة الأولى. **الضابط الهندسي الصارم:** لا تجعل النموذج نفسه حكماً على مخرجاته، ونفّذ دوماً **تبديل الموضع (`Swap-Calibration`)** مع فصل المعايير في جدول تقييم (`Rubric`) وقياس **`Cohen's kappa`** مقابل عينة ذهبية محكّمة بشرياً قبل اعتماد أي ترقية نموذجية أو تعديل على الموجّه النصي (`Prompt`).

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    GEN["Bilingual Outputs<br/>(Arabic / English)"] --> MORPH["1. Morphology & Collapse<br/>chrF++ · BLEU · ROUGE-L · distinct-2"]
    GEN --> JUDGE["2. Pairwise LLM-as-a-Judge<br/>(A,B) + (B,A) Swap & Rubric Anchor"]
    JUDGE --> KAPPA["Position Consistency · Verbosity Spearman r<br/>Cohen's kappa vs Human Gold"]
    JUDGE --> BT["3. Bradley-Terry MLE Arena<br/>scipy.optimize.minimize (BFGS)"]
    BT --> ELO["Arena Elo + 95% Bootstrap CIs<br/>(ArabicMMLU / AlGhafa / Arena Framing)"]
```

### 1. مقياس `chrF++` الصرفي (`Character + Word n-gram F-score`)

$$\text{chrF++} = \left(1 + \beta^2\right) \frac{\text{chrP} \cdot \text{chrR}}{\beta^2 \cdot \text{chrP} + \text{chrR}}, \qquad \beta = 2$$

حيث تُحسب الدقة والاستدعاء بمتوسط توافقي على `character 1..6-grams` مضافاً إليها `word 1..2-grams` (`word_order=2`)، مما يحمي التقييم العربي من ظلم السوابق واللواحق الصرفية.

### 2. معامل اتفاق كوهين (`Cohen's kappa`) المصحّح للصدفة

$$\kappa = \frac{p_o - p_e}{1 - p_e}, \qquad p_e = \sum_{c \in \{\text{A}, \text{B}, \text{tie}\}} P_{\text{human}}(c)\,P_{\text{judge}}(c)$$

### 3. نموذج `Bradley-Terry` بالإمكان الأعظم وتحويل `Chatbot Arena Elo`

$$P(i \succ j) = \sigma(\theta_i - \theta_j) = \frac{1}{1 + e^{-(\theta_i - \theta_j)}}$$

$$\mathcal{L}(\theta) = -\sum_{i < j}\Big[\,w_{ij}\log\sigma(\theta_i - \theta_j) + w_{ji}\log\sigma(\theta_j - \theta_i)\,\Big], \qquad \sum_{i=1}^{M}\theta_i = 0$$

$$\text{Elo}_i = 1000 + \frac{400}{\ln 10}\,\hat{\theta}_i$$

---

## 3. أعطال تقييم التوليد الشائعة ودليل التشخيص السريع

| العطل التقييمي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انخفاض مصطنع لدرجات النماذج العربية** | حصول صياغة عربية دقيقة على `BLEU < 30` رغم صحة المعنى | اعتماد `BLEU` على مطابقة الكلمات الحرفية وتجاهله للصرف واللواحق | اعتماد `sacrebleu` `chrF++ (word_order=2)` مع `ROUGE-L` ومقاييس دلالية |
| **2. تسلّل حلقات التكرار في التوليد** | درجات تداخل مقبولة رغم تكرار نفس العبارة عدة مرات | غياب فحص التنوع المعجمي في بوابة التقييم | فرض بوابة `distinct-2 >= 0.50` و`repeat_3gram_ratio < 0.30` |
| **3. انقلاب الفائز عند عكس ترتيب الإجابات** | فوز النموذج الأضعف عندما يُعرض في الخانة الأولى أو بحشو أطول | تحيّز الموضع وتحيّز الإطالة في `LLM-as-a-Judge` | فرض تبديل `(A, B)` و`(B, A)` وحسم التعارض كتعادل ومعايرة `Cohen's kappa` |
| **4. قرارات ترقية مبنية على ضوضاء معاينة** | ترقية نموذج يتقدم بفارق `12` نقطة `Elo` فقط على عينة صغيرة | إهمال عدم اليقين الإحصائي في الترتيب الزوجي | حساب فترات ثقة `Bootstrap 95%` فوق `Bradley-Terry MLE` ورفض الفروق المتداخلة |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab**) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: فجوة `chrF++` مقابل `BLEU` وكشف الانهيار التكراري عبر `distinct-2`، ومقارنة تحيّز الموضع والإطالة و`Cohen's kappa` قبل وبعد المعايرة، ولوحة صدارة `Bradley-Terry Elo` مع فترات ثقة `Bootstrap 95%`، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` محلياً دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 examples/generation_eval_harness.py --out /tmp/sdc_t04_s10.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 pytest -v tests/test_generation_eval_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Zheng et al. (NeurIPS 2023) — Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) — الورقة التأسيسية لتحليل تحيّز الموضع والإطالة والتفضيل الذاتي ومواءمة الحكّام مع البشر.
- [Chiang et al. (ICML 2024) — Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference](https://arxiv.org/abs/2403.04132) — المنهجية الإحصائية الرسمية لتقدير `Bradley-Terry MLE` وتحويل `Elo` وفترات ثقة البوتستراب.
- [Popović (WMT 2017) — chrF++: Words Helping Character n-grams](https://aclanthology.org/W17-4770/) — الورقة المرجعية لمقياس `chrF++` المناسب للغات الغنية صرفياً كالعربية.
- [Koto et al. (ACL 2024) — ArabicMMLU: Assessing Massive Multitask Language Understanding in Arabic](https://arxiv.org/abs/2402.12840) — المعيار العربي الأصيل متعدد التخصصات عبر `40` مادة دراسية.
- [Almazrouei et al. (ArabicNLP 2023) — AlGhafa Evaluation Benchmark for Arabic Language Models](https://aclanthology.org/2023.arabicnlp-1.21/) — مجموعة التقييم العربية الأصلية لقياس الفهم والاستدلال بعيداً عن الترجمة الآلية.
- [SacreBLEU Official Repository (GitHub)](https://github.com/mjpost/sacrebleu) — التنفيذ المرجعي القابل للتكرار لمقاييس `chrF++` و`BLEU`.
- [SciPy Documentation — `scipy.optimize.minimize`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html) — التوثيق الرسمي لخوارزميات التحسين المستخدمة في تقدير الإمكان الأعظم لنموذج `Bradley-Terry`.
- [Promptfoo — Open-Source LLM Evaluation Docs](https://www.promptfoo.dev/docs/intro/) — أتمتة اختبارات التوليد ومقارنة نسخ الموجّه النصي (`Prompt`) في `CI`.

### شروحات فيديو مختارة (YouTube)
- [Stanford Online — LLM-as-a-Judge: How to Grade AI Agents (CS329Z)](https://www.youtube.com/watch?v=J61-q-mk9y0) *(EN — محاضرة أكاديمية معمّقة حول تصميم معايير التحكيم والمقارنة الزوجية وكشف التحيّزات)*.
- [Evidently AI — How to Create an LLM Judge and Align with Human Labels](https://www.youtube.com/watch?v=kP_aaFnXLmY) *(EN — تطبيق عملي خطوة بخطوة لمعايرة حاكم `LLM` وقياس توافقه مع التصنيفات البشرية)*.
- [Arena — How to Evaluate LLMs: The Statistics Behind Arena's Rankings](https://www.youtube.com/watch?v=CnWt0Zarfoc) *(EN — تشريح إحصائي لكيفية بناء تصنيفات `Chatbot Arena` باستخدام `Bradley-Terry` وفترات الثقة)*.

---

[المحطة السابقة: واجهات النماذج اللغوية والمخرجات المهيكلة](../08-llm-apis-and-structured-output/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مشروع المستوى المتوسط](../project-grounded-rag-assistant/README.md)
