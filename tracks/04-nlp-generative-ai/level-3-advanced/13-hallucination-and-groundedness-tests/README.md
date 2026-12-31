[المحطة السابقة: السياق الطويل وتمديد RoPE/YaRN وColBERT وموازنة كاش KV مقابل RAG](../12b-long-context-caching-vs-rag/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مدخل إلى التوليد متعدد الوسائط](../14-multimodal-generation-overview/README.md)

---

# المحطة 13 — `Hallucination & Groundedness Verification` | اختبارات الهلوسة عبر `NLI Cross-Encoder` والانتروبيا الدلالية ومعايرة الامتناع

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-3-advanced/13-hallucination-and-groundedness-tests/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` بحتمية كاملة دون اتصال باستخدام `torch` و`transformers` و`tokenizers` و`numpy` و`matplotlib` و`pydantic` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **150 دقيقة** (`35 د` تفكيك الإجابات العربية والإنجليزية إلى ادعاءات ذرية وحفظ الأرقام والكيانات + `45 د` تدريب مصنّف `BertForSequenceClassification` ثنائي اللغة عبر `token_type_ids` للاستدلال الطبيعي `NLI` بدلاً من قوائم النفي الساذجة + `35 د` حساب الانتروبيا الدلالية `Semantic Entropy` عبر التجميع ثنائي الاتجاه + `35 د` معايرة الامتناع الانتقائي عبر `ECE` و`Temperature Scaling` و`AURC` والدفتر وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 12b — السياق الطويل وتمديد RoPE/YaRN وColBERT وموازنة كاش KV مقابل RAG](../12b-long-context-caching-vs-rag/README.md) · ولفحص إسناد الاقتباسات في تطبيقات `RAG` راجع [المسار `01` — المحطة `08`](../../../01-ai-engineering/level-2-intermediate/08-rag-pipelines-and-citations/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/hallucination_groundedness_suite.py`](examples/hallucination_groundedness_suite.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_hallucination_checkpoint.py`](tests/test_hallucination_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تُعدّ **الهلوسة المقنعة (`Confident Hallucination`)** أخطر إخفاق إنتاجي في نماذج اللغة الكبيرة؛ إذ يصوغ النموذج فقرة عربية أو إنجليزية متماسكة نحوياً، بينما يبدّل رقماً تنظيمياً حرجاً (`72 ساعة` إلى `30 يوماً`) أو يعكس حكماً قانونياً (`لا يُسمح` إلى `يُسمح`) أو يختلق معلومة خارجية لا سند لها في الدليل المسترجع. تفشل الفلاتر المعجمية البسيطة (قوائم كلمات النفي أو التداخل اللفظي) فوراً أمام إعادة الصياغة العربية (`إخطار` مقابل `إبلاغ` و`يُحظر` مقابل `لا يُسمح`)، ولذلك نعتمد في الإنتاج أربع طبقات هندسية متكاملة:

1. **تفكيك الادعاءات الذرية (`Atomic-Claim Decomposition`):** تقسيم الإجابة المركّبة إلى جمل وحقائق مستقلة مع حفظ الأرقام والتواريخ والنسب والكيانات (`SDAIA` و`PDPL` و`ZATCA` و`15%`) حتى لا تخفي ثلاث جمل صحيحة جملةً واحدة متناقضة داخل الفقرة نفسها.
2. **التحقق عبر مصنّف استدلال طبيعي مشترك (`Cross-Encoder NLI`):** تمرير الزوج `[CLS] الدليل [SEP] الادعاء [SEP]` مع معرّفات المقاطع (`token_type_ids`) داخل مشفّر **`BertForSequenceClassification`** (وفي الإنتاج الفعلي **`mDeBERTa-v3-base-mnli-xnli`**) لإنتاج متجه احتمالات ثلاثي `(Entailment, Neutral, Contradiction)` يلتقط التناقض الدلالي وإعادة الصياغة بدقة عالية.
3. **الانتروبيا الدلالية (`Semantic Entropy` — $H_{\text{SE}}$):** عندما لا تتوفر وثيقة مرجعية جاهزة (أسئلة معرفة مفتوحة)، لا يكفي قياس انتروبيا الرموز؛ لأن النموذج قد يعبّر عن الحقيقة نفسها بصياغات مختلفة (`الرياض عاصمة السعودية` مقابل `عاصمة المملكة هي مدينة الرياض`). تقوم الانتروبيا الدلالية بتوليد عدة عينات ثم تجميعها في عناقيد معنى عبر **الاستلزام ثنائي الاتجاه (`Bidirectional NLI Equivalence`)**، فتنخفض $H_{\text{SE}}$ نحو الصفر في إعادة الصياغة البريئة وترتفع بوضوح في الاختلاق المعرفي (`Confabulation`).
4. **معايرة الامتناع الانتقائي (`Selective Abstention Calibration: ECE & AURC`):** نماذج التصنيف العميقة غالباً ما تكون مفرطة الثقة (`Overconfident`). نعاير الاحتمالات عبر **تحجيم الحرارة (`Temperature Scaling`)** لتقليص خطأ المعايرة المتوقع (**`ECE`**)، ثم نمسح عتبات الثقة لرسم **منحنى المخاطرة مقابل التغطية (`Risk-Coverage Curve`)** وحساب المساحة تحته (**`AURC`**) لاختيار عتبة امتناع آمنة تحقّق التوازن المطلوب بين التغطية ومعدل الخطأ.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| سيناريو التحقق | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **التحقق من إجابات `RAG` أمام وثائق مرجعية (`Groundedness`)** | **تفكيك الادعاءات الذرية + مصنّف `Cross-Encoder NLI` متعدد اللغات (`mDeBERTa-v3-xnli` أو `BGE-Reranker/NLI`) مع بوابة حظر لأي تناقض** | استخدم `LLM-as-a-Judge` مقترناً بعقد `Pydantic` عندما تتطلب المطابقة استدلالاً رياضياً أو جدولياً متعدد الخطوات | الاعتماد على تشابه الكلمات (`Overlap`) أو قائمة كلمات نفي ثابتة تتعطل عند أول إعادة صياغة عربية |
| **اكتشاف الاختلاق المعرفي دون مرجع (`Closed-Book Hallucination`)** | **الانتروبيا الدلالية (`Semantic Entropy`) عبر تجميع `NLI` ثنائي الاتجاه على `5–10` عينات (أو `Semantic Entropy Probes` منخفضة الكمون)** | استخدم `Self-Consistency` للأجوبة الرقمية القصيرة ذات الإجابة النهائية الواحدة | قياس انتروبيا الرموز الخام التي تخلط بين تنوع الأسلوب والجهل بالحقيقة |
| **ضبط عتبة الامتناع (`Abstain / Escalate to Human`)** | **معايرة الحرارة (`Temperature Scaling`) + اختيار العتبة $\tau$ من منحنى `Risk-Coverage (AURC)` على مجموعة تحقق محجوزة** | أضف ضمانات التنبؤ التوافقي (`Conformal Prediction`) في القطاعات التنظيمية عالية المخاطر | استخدام عتبة اعتباطية (`0.50`) على احتمالات `softmax` غير معايرة |

> **متى لا تستخدم `Semantic Entropy` متعددة العينات على المسار الحي؟**
> لا تشغّل أخذ `5–10` عينات متسلسلة لحساب الانتروبيا الدلالية داخل مسار الدردشة التفاعلي منخفض الكمون (`TTFT < 300 ms`) لأنها تضاعف تكلفة التوليد وزمن الانتظار `5x–10x`. استخدم في المسار الحي تحققاً سريعاً بمشفّر `NLI` صغير (مثل `mDeBERTa` أو `ModernBERT` بزمن `< 25 ms`)، واحتفظ بالانتروبيا الدلالية للاستفسارات الطبية/القانونية عالية المخاطر أو لمسارات التدقيق غير المتزامن (`Async Eval`).

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    ANS["Bilingual Answer"] --> DEC["1. Atomic Claim Splitter<br/>Numbers · Entities · Clauses"]
    EV["Retrieved Evidence"] --> NLI["2. BertForSequenceClassification<br/>Cross-Encoder NLI (E / N / C)"]
    DEC --> NLI
    SAMP["M Sampled Generations"] --> SE["3. Bidirectional NLI Clustering<br/>Semantic Entropy H_SE"]
    NLI --> CAL["4. Temperature Scaling (ECE)<br/>Risk-Coverage Curve (AURC)"]
    CAL --> GATE{"Contradictions == 0<br/>& Conf >= tau?"}
    GATE -- "Yes" --> PASS["PASS to User"]
    GATE -- "No" --> BLK["BLOCK & ABSTAIN"]
```

### 1. الانتروبيا الدلالية (`Semantic Entropy`) على عناقيد التكافؤ ثنائي الاتجاه

يُجمّع جيلان $s_i$ و$s_j$ في عنقود معنى واحد $c$ إذا تحقق الاستلزام المتبادل $P_{\text{NLI}}(\text{Entail} \mid s_i, s_j) \ge \tau_{\text{eq}}$ و$P_{\text{NLI}}(\text{Entail} \mid s_j, s_i) \ge \tau_{\text{eq}}$ دون تناقض، ثم تُحسب الكتلة الاحتمالية والانتروبيا الدلالية:

$$P(c \mid x) = \sum_{s \in c} \tilde{p}(s \mid x), \qquad H_{\text{SE}}(x) = -\sum_{c} P(c \mid x)\,\log P(c \mid x)$$

### 2. خطأ المعايرة المتوقع (`ECE`) وتحجيم الحرارة (`Temperature Scaling`)

$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N}\,\bigl|\operatorname{acc}(B_m) - \operatorname{conf}(B_m)\bigr|, \qquad T^* = \arg\min_{T > 0}\; \mathcal{L}_{\text{NLL}}\!\left(\operatorname{softmax}\!\left(\frac{z}{T}\right),\, y\right)$$

### 3. المساحة تحت منحنى المخاطرة مقابل التغطية (`AURC`)

بترتيب العينات تنازلياً حسب الثقة المعايرة $\hat{c}_{(1)} \ge \dots \ge \hat{c}_{(N)}$، تُعرّف المخاطرة الانتقائية عند تغطية $k/N$ والمساحة تحت المنحنى بالعلاقة:

$$\operatorname{Risk}\!\left(\frac{k}{N}\right) = \frac{1}{k}\sum_{i=1}^{k}\mathbb{I}\!\left[\hat{y}_{(i)} \neq y_{(i)}\right], \qquad \text{AURC} = \int_{0}^{1} \operatorname{Risk}(\text{cov})\,d\text{cov}$$

---

## 3. أعطال كشف الهلوسة الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. فوات تناقض جزئي داخل إجابة طويلة** | اجتياز إجابة فيها رقم خاطئ لأن 4 جمل أخرى صحيحة | تشغيل `NLI` على الإجابة كاملة ككتلة واحدة | تفكيك الإجابة إلى ادعاءات ذرية وفحص كل ادعاء منفرداً مع قاعدة `contradicted == 0` |
| **2. إنذارات كاذبة عند إعادة الصياغة العربية** | رفض إجابات صحيحة تستبدل `"إبلاغ"` بكلمة `"إخطار"` أو `"لا يُسمح"` بعبارة `"يُحظر"` | الاعتماد على تداخل الكلمات أو قائمة نفي ثابتة | تدريب أو استخدام مصنّف `Cross-Encoder NLI` ثنائي اللغة مع تطبيع إملائي مدروس |
| **3. ثقة مبالغ فيها على الادعاءات الخاطئة** | قيمة `ECE > 0.12` وانهيار بوابة الامتناع رغم دقة متوسطة | استخدام احتمالات `softmax` خام غير معايرة | تطبيق `Temperature Scaling` على مجموعة تحقق منفصلة وضبط العتبة عبر `AURC` |
| **4. خلط التنوع اللفظي بالهلوسة المعرفية** | ارتفاع الانتروبيا رغم تطابق الحقيقة في كل العينات | حساب انتروبيا الرموز بدلاً من تجميع المعاني | اعتماد الانتروبيا الدلالية عبر التكافؤ ثنائي الاتجاه بمشفّر `NLI` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) محلياً أو عبر **Open in Colab** لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: منحنى خسارة مشفّر `NLI` ثنائي اللغة، ومقارنة الانتروبيا الدلالية بين إعادة الصياغة والاختلاق المعرفي، ومنحنى `Risk-Coverage (AURC)` ومعايرة `ECE`، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` محلياً دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python3 examples/hallucination_groundedness_suite.py --out /tmp/sdc_t04_s13.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 pytest -v tests/test_hallucination_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Min et al. (EMNLP 2023) — FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation](https://arxiv.org/abs/2305.14251) — الورقة التأسيسية لتفكيك الإجابات الطويلة إلى ادعاءات ذرية والتحقق منها أمام المراجع.
- [Kuhn et al. (ICLR 2023) — Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation](https://arxiv.org/abs/2302.09664) — المرجع التأسيسي للانتروبيا الدلالية والتجميع عبر الاستلزام ثنائي الاتجاه (`Bidirectional NLI`).
- [Guo et al. (ICML 2017) — On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) — المرجع المعياري لخطأ المعايرة المتوقع (`ECE`) وتحجيم الحرارة (`Temperature Scaling`).
- [Manakul et al. (EMNLP 2023) — SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection](https://arxiv.org/abs/2303.08896) — منهجية كشف الهلوسة عبر اتساق العينات المولّدة دون مرجع خارجي.
- [Anthropic — Reduce Hallucinations & Grounding Guardrails](https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/reduce-hallucinations) — دليل عملي لفرض الاقتباس الصريح والامتناع وتقليل الهلوسة في الإنتاج.
- [Ragas — RAG Evaluation Framework Docs](https://docs.ragas.io/en/stable/) — توثيق مقاييس الإخلاص للمصدر (`Faithfulness`) والتحقق من الادعاءات في خطوط `RAG`.
- [Promptfoo — Open-Source LLM Evaluation & Groundedness Checks](https://www.promptfoo.dev/docs/intro/) — بناء اختبارات تراجع آلية للالتزام بالمصادر قبل النشر.
- [Arize Phoenix — Open-Source LLM Tracing & Evaluation](https://arize.com/docs/phoenix) — تتبع الإجابات ومراقبة معدلات الهلوسة والامتناع عملياً.

### شروحات فيديو مختارة (YouTube)
- [Kamil Ciosek — Hallucination Detection on a Budget: Efficient Bayesian Estimation of Semantic Entropy](https://www.youtube.com/watch?v=x_8ORGLDZFU) *(EN — شرح منهجي للانتروبيا الدلالية وكيفية تقديرها بكفاءة لاكتشاف اختلاق النماذج اللغوية)*.
- [IBM Technology — Why Large Language Models Hallucinate](https://www.youtube.com/watch?v=cfqtFvWOfg0) *(EN — جذور الهلوسة الاحتمالية في النماذج اللغوية وكيف تتكامل بوابات التحقق للحد منها)*.
- [IBM Technology — Understanding AI Agent Hallucination in AI Systems](https://www.youtube.com/watch?v=bNRhppHct54) *(EN — تحليل أنماط الهلوسة داخل الأنظمة التوليدية والوكيلة وآليات الامتناع الآمن)*.

---

[المحطة السابقة: السياق الطويل وتمديد RoPE/YaRN وColBERT وموازنة كاش KV مقابل RAG](../12b-long-context-caching-vs-rag/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مدخل إلى التوليد متعدد الوسائط](../14-multimodal-generation-overview/README.md)
