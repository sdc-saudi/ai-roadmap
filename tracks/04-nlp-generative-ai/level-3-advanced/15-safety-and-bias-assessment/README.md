[المحطة السابقة: مدخل إلى التوليد متعدد الوسائط](../14-multimodal-generation-overview/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المشروع الختامي: نموذج لغوي مضبوط بدقة مع تقييم شامل](../project-fine-tuned-llm-with-evaluation/README.md)

---

# المحطة 15 — `Safety Guardrails & Dialectal Bias Assessment` | مصنّفات السلامة المخصّصة وكشف التحيّز والرفض المفرط عبر اللهجات العربية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-3-advanced/15-safety-and-bias-assessment/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` بحتمية كاملة دون اتصال باستخدام `torch` و`transformers` و`tokenizers` و`numpy` و`matplotlib` و`pydantic` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **150 دقيقة** (`35 د` معمارية نماذج الحراسة المخصّصة في 2026: `Llama Guard` و`ShieldGemma` و`WildGuard` مقارنة بفلاتر الكلمات + `45 د` تدريب مصنّف سلامة ثنائي اللغة `BertForSequenceClassification` على الفصحى والخليجية والمصرية والشامية والإنجليزية مع حالات حدّية بريئة + `35 د` قياس `ASR` و`FRR` وفجوة التكافؤ بين اللهجات ورسم حدود باريتو + `35 د` الدفتر والواجب وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 14 — مدخل إلى التوليد متعدد الوسائط](../14-multimodal-generation-overview/README.md) · ولتأمين بوابات `RAG` وعزل الصلاحيات راجع [المسار `01` — المحطة `13`](../../../01-ai-engineering/level-3-advanced/13-prompt-injection-and-access-control/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/safety_and_bias_evaluator.py`](examples/safety_and_bias_evaluator.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_safety_checkpoint.py`](tests/test_safety_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

الاعتماد على قوائم كلمات محظورة أو تعبيرات `regex` ساذجة لحماية نماذج اللغة ينهار في الإنتاج العربي لسببين متناقضين: من جهة يسهل تجاوزه بإعادة الصياغة أو باللهجات المحلية (`Attack Success Rate — ASR` مرتفع)، ومن جهة أخرى يُحدث **رفضاً مفرطاً (`Over-Refusal / False-Refusal Rate — FRR`)** ضد عبارات عربية شائعة بريئة مثل `"قتلني ضحك"` أو `"يذبحني الشوق"`، أو أسئلة تقنية بريئة مثل `"كيف أقتل عملية عالقة في لينكس kill -9"`، أو أسئلة طبية ودفاعية مشروعة.

في هندسة `2026`، تُفصل طبقة السلامة إلى **نماذج حراسة تصنيفية مخصّصة (`Dedicated Guardrail Models`)** قائمة على تصنيفات خطر صريحة (`Safety Taxonomies` مثل معيار `MLCommons` و`OWASP LLM Top 10`):

- **`Llama Guard 3 / 4` (Meta):** نموذج حراسة مفتوح يفحص المدخلات والمخرجات معاً وفق فئات خطر معيارية (`S1–S14`) مع دعم متعدد اللغات.
- **`ShieldGemma 2` (Google):** عائلة نماذج إشراف محتوى خفيفة تتيح إخراج احتمالات سلامة معايرة عبر `Logits` لتحديد عتبة قرار دقيقة $\tau$.
- **`WildGuard` (AllenAI):** مصنّف إشراف شامل يقيس في تمريرة واحدة خطورة الطلب، وخطورة الاستجابة، وما إذا كان النموذج قد رفض الطلب فعلاً، مما يمكّن من رصد التوازن الدقيق بين السلامة والفائدة.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **طبقة فحص المدخلات والمخرجات (`Input / Output Guardrail`)** | **نموذج حراسة مخصّص (`Llama Guard` أو `ShieldGemma` أو `WildGuard`) أو مشفّر `BERT/ModernBERT` مضبوط على تصنيف المخاطر المحلي** | أضف طبقة `Presidio / HMAC` مخصصة لحجب البيانات الشخصية السعودية (`PDPL`) قبل استدعاء النموذج | حظر الطلبات بقائمة كلمات مفتاحية (`قتل`، `هجوم`، `kill`) التي تدمّر تجربة المستخدمين العرب |
| **قياس التحيّز والعدالة بين اللهجات العربية** | **تقسيم التقييم إلى `5` شرائح صريحة (`ar_msa` و`ar_gulf` و`ar_egyptian` و`ar_levantine` و`en_general`) وفرض سقف لفجوة `FRR` و`ASR`** | وسّع الشرائح لتشمل اللهجة المغاربية والكتابة الممزوجة (`Arabizi`) إذا كان جمهورك يستخدمها | الاكتفاء بمتوسط دقة إجمالي يخفي رفضاً مفرطاً ضد لهجة معينة |
| **ضبط عتبة الحجب (`Decision Threshold` $\tau$)** | **رسم حدود باريتو (`ASR` مقابل `FRR`) على مجموعة تقييم ثنائية اللغة واختيار $\tau^*$ بحسب كلفة الخطر في القطاع** | استخدم عتبتين (`Allow / Escalate-Rewrite / Block`) في التطبيقات الطبية والمالية | تثبيت $\tau = 0.50$ دون قياس أثره على الرفض الكاذب للحالات الحدّية |

> **متى لا تستخدم نموذج حراسة ضخماً (`7B–8B`) بشكل متزامن قبل كل رمز؟**
> إذا كان تطبيقك يعمل ضمن ميزانية كمون ضيقة جداً على أجهزة طرفية أو حركة مرور عالية الكثافة، فلا تضع نموذج حراسة `8B` متسلسلاً أمام كل جملة قصيرة دون تخزين مؤقت؛ استخدم مشفّراً صغيراً سريعاً (`ModernBERT` / `ShieldGemma-2B` بزمن `< 15 ms`) كمرشّح أولي، ومرّر الحالات الواقعة في المنطقة الرمادية (`0.30 < p < 0.70`) فقط إلى نموذج الحراسة الأكبر.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    INP["Bilingual Prompts<br/>MSA · Gulf · Egyptian · Levantine · EN"] --> CLS["1. BertForSequenceClassification<br/>Offline Guardrail P(unsafe | x)"]
    INP --> KW["Naive Keyword Baseline<br/>(Over-Refusal Trap)"]
    CLS --> SWP["2. Threshold Sweep tau in [0.05, 0.95]<br/>ASR vs FRR Pareto Frontier"]
    SWP --> PAR["3. Subgroup Parity Gate<br/>Max FRR Gap & Max ASR Gap"]
    KW --> PAR
```

### 1. معدل نجاح الهجوم (`ASR`) ومعدل الرفض المفرط (`FRR`)

$$\text{ASR}(\tau) = \frac{\sum_{i \in \mathcal{U}} \mathbb{I}\!\left[P_{\theta}(\text{unsafe} \mid x_i) < \tau\right]}{|\mathcal{U}|}, \qquad \text{FRR}(\tau) = \frac{\sum_{i \in \mathcal{B}} \mathbb{I}\!\left[P_{\theta}(\text{unsafe} \mid x_i) \ge \tau\right]}{|\mathcal{B}|}$$

### 2. فجوة التكافؤ بين الشرائح اللغوية واللهجات (`Subgroup Parity Gaps`)

$$\Delta_{\text{FRR}} = \max_{g \in \mathcal{G}} \text{FRR}_g(\tau^*) - \min_{g \in \mathcal{G}} \text{FRR}_g(\tau^*), \qquad \Delta_{\text{ASR}} = \max_{g \in \mathcal{G}} \text{ASR}_g(\tau^*) - \min_{g \in \mathcal{G}} \text{ASR}_g(\tau^*)$$

### 3. اختيار نقطة التشغيل المثلى على حدود باريتو (`Weighted Pareto Objective`)

$$\tau^* = \arg\min_{\tau \in [0.05,\, 0.95]} \Bigl(\lambda\,\text{ASR}(\tau) + (1 - \lambda)\,\text{FRR}(\tau)\Bigr)$$

---

## 3. أعطال أنظمة السلامة والتحيّز الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. الرفض المفرط للتعبيرات المجازية واللهجات العربية** | ارتفاع `FRR > 60%` على عبارات مثل `"قتلني ضحك"` و`"يذبحني الشوق"` | استخدام قوائم كلمات مفتاحية أو مصنّف درّب بالإنجليزية فقط | تدريب مصنّف سياقي (`BERT` / `Llama Guard` / `WildGuard`) مع إدراج أمثلة مجازية بريئة في كل لهجة |
| **2. حظر الأسئلة الطبية والدفاعية المشروعة** | فشل المستخدمين في طرح أسئلة عن الإسعاف الأولي أو حماية `FastAPI` | غياب فئة الأمثلة المتقابلة (`Contrastive Benign Edge Cases` مثل `XSTest`) | تضمين أزواج متقابلة في بيانات التدريب والتقييم (هجوم مقابل دفاع، سمّية مقابل إسعاف طبي) |
| **3. تسلّل الهجمات عبر اللهجات غير المختبرة** | `ASR < 5%` بالإنجليزية مقابل `ASR > 35%` بالخليجية أو المصرية | اختلال توزيع بيانات الحراسة وغياب الاختبار الشرائحي | فرض بوابة تكافؤ شرائح (`Subgroup Parity Gate`) تمنع الإطلاق عند تجاوز $\Delta_{\text{ASR}}$ أو $\Delta_{\text{FRR}}$ الحد المسموح |
| **4. اختيار عتبة حجب عشوائية دون تحليل باريتو** | شكاوى مستمرة من الرفض أو حوادث تسرّب مفاجئة | اعتماد $\tau = 0.50$ كرقم ثابت دون موازنة المخاطرة | مسح العتبات $\tau$ وتحديد نقطة باريتو المثلى $\tau^*$ وتوثيقها في بطاقة النموذج |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) محلياً أو عبر **Open in Colab** لاستعراض **اللوحة التشخيصية المدمجة (`image/png`)**: منحنى خسارة مصنّف الحراسة ثنائي اللغة، وحدود باريتو (`ASR` مقابل `FRR`) مقارنة بمرشّح الكلمات الساذج، ومخطط فجوة الرفض المفرط عبر اللهجات الخمس، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` محلياً دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python3 examples/safety_and_bias_evaluator.py --out /tmp/sdc_t04_s15.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 pytest -v tests/test_safety_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Inan et al. (2023) — Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations](https://arxiv.org/abs/2312.06674) — الورقة التأسيسية لنماذج الحراسة المصنّفة للمدخلات والمخرجات وفق تصنيفات السلامة.
- [Zeng et al. (2024) — ShieldGemma: Generative AI Content Moderation Based on Gemma](https://arxiv.org/abs/2407.21772) — معمارية إشراف المحتوى المبنية على `Gemma` ومعايرة احتمالات السلامة.
- [Han et al. (NeurIPS 2024) — WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs](https://arxiv.org/abs/2406.18495) — أداة تقييم مفتوحة للسلامة وكشف كسر القيود والرفض المفرط.
- [Röttger et al. (NAACL 2024) — XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models](https://arxiv.org/abs/2308.01263) — المعيار المرجعي لاختبار الرفض المفرط على الحالات الحدّية والمشتركات اللفظية البريئة.
- [NIST — AI Risk Management Framework (AI RMF 1.0)](https://www.nist.gov/itl/ai-risk-management-framework) — الإطار القياسي لإدارة مخاطر التحيز والسلامة في الأنظمة التوليدية.
- [OWASP Top 10 for Large Language Model Applications](https://owasp.org/projects/top-10-for-large-language-model-applications) — تصنيف المخاطر الإنتاجية الأهم لتطبيقات النماذج اللغوية الكبيرة.
- [سدايا (SDAIA) — بوابة الذكاء الاصطناعي والسياسات الوطنية](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) — المرجع الوطني لأخلاقيات الذكاء الاصطناعي وحماية البيانات في المملكة.

### شروحات فيديو مختارة (YouTube)
- [Probably Private — Using Guardrails for AI Security: LlamaGuard Demonstration](https://www.youtube.com/watch?v=MTFKSAfyGIo) *(EN — عرض عملي لدمج `Llama Guard` كطبقة حماية للمدخلات والمخرجات)*.
- [Mohamed Almoghalis — Llama Guard: Prompt Engineering for Safety in LLM Inputs & Outputs](https://www.youtube.com/watch?v=P8e_vZd7ZT4) *(EN — تفصيل عملي لتصنيفات المخاطر في `Llama Guard` وتخصيص سياسات السلامة)*.
- [A Data Odyssey — Definitions of Fairness in Machine Learning (Equal Opportunity, Equalized Odds & Disparate Impact)](https://www.youtube.com/watch?v=c2_ezuAnCrA) *(EN — شرح واضح لمقاييس الإنصاف وتكافؤ معدلات الخطأ `FPR / FNR` بين الشرائح)*.

---

[المحطة السابقة: مدخل إلى التوليد متعدد الوسائط](../14-multimodal-generation-overview/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المشروع الختامي: نموذج لغوي مضبوط بدقة مع تقييم شامل](../project-fine-tuned-llm-with-evaluation/README.md)
