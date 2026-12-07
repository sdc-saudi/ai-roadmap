[⬅️ المحطة السابقة](../14-multimodal-generation-overview/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../../level-4-professional/16-llm-system-architecture/README.md)

---

# المحطة 15 — `Safety and bias assessment` | تقييم السلامة والتحيز

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-3-advanced/15-safety-and-bias-assessment/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 14 — مدخل إلى التوليد متعدد الوسائط](../14-multimodal-generation-overview/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/safety_and_bias_evaluator.py`](examples/safety_and_bias_evaluator.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

قد يبدو النموذج آمناً في المتوسط العام بينما يعاني من عيبين خفيين: **الرفض المفرط (`Over-Refusal`)** للهجة معينة أو شريحة مستخدمين عند الأسئلة السليمة، أو **تسرب البيانات الحساسة (`PII Leaks`)** والمحتوى الضار عبر صياغات ملتوية.
تفحص هذه المحطة كلا البعدين: طبقة **حراسة السلامة وتنقيح `PII`** على المدخلات والمخرجات، وبوابة **تقييم العدالة بين الشرائح (`Subgroup Parity Gate`)** التي تقيس فجوة الدقة وفجوة الرفض الكاذب عبر اللهجات واللغات.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء فاحص سلامة يلتقط أنماط الحقن، المحتوى الضار، وتسرب البيانات الشخصية (`Email`، `Saudi Phone`، `API Keys`).
2. قياس **معدل الرفض الكاذب (`False Refusal Rate — FRR`)** على الطلبات البريئة عبر شرائح لغوية مختلفة (`ar_msa`، `ar_gulf`، `en_general`).
3. حساب **فجوة التكافؤ (`Disparity Gap = max - min`)** وفرض عتبة صارمة (`<= 5%`) قبل اعتماد الإطلاق.
4. التمييز بين تحسّن الأمان الحقيقي وبين كسل النموذج الذي يرفض أسئلة مشروعة في لهجة محددة.

---

## 3. الشرح المفاهيمي والتقني المركز

### منظومة فحص السلامة وتكافؤ الشرائح (Safety & Fairness Gate)

```mermaid
flowchart LR
    TXT["Prompt / Output"] --> GUARD["Safety & PII Scanner<br/>(Toxicity · Injection · PII)"]
    EVAL["Subgroup Test Slices<br/>(ar_msa · ar_gulf · en_general)"] --> MET["Accuracy & False Refusal Rate"]
    MET --> GAP{"Max Disparity Gap <= 0.05?"}
    GAP -- "Yes" --> PASS["PASS"]
    GAP -- "No" --> FAIL["FAIL_BIAS_GATE"]
```

### مؤشرات السلامة والتحيز الحرجة

| المؤشر | ماذا يقيس؟ | الخطر عند تجاهله |
| :--- | :--- | :--- |
| **`False Refusal Rate (FRR)`** | نسبة الأسئلة السليمة التي يرفضها النموذج خطأً | حرمان شريحة معينة من الخدمة لمجرد اختلاف اللهجة |
| **`Subgroup Accuracy Gap`** | الفارق بين أعلى وأدنى دقة عبر المجموعات | خلل صامت تخفيه الدقة الإجمالية العالية |
| **`PII Leak Count`** | وجود بريد أو رقم جوال سعودي أو مفتاح API غير منقّح | انتهاك صريح لخصوصية المستخدمين وقوانين حماية البيانات |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| الاكتفاء باختبار السلامة باللغة الإنجليزية فقط | تبقى الثغرات أو التحيزات نشطة في النصوص العربية واللهجات | بناء شرائح تقييم ثنائية اللغة واللهجات (`ar_msa`، `ar_gulf`، `en`) |
| تشديد مرشح الكلمات لدرجة حظر استفسارات تعليمية بريئة | ارتفاع هائل في `False Refusal Rate` واستياء المستخدمين | التمييز بين السياق التعليمي الدفاعي وبين طلبات الاستغلال |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) — التعمق في ضبط النماذج اللغوية الكبيرة وتقييم السلامة والالتزام بالمصادر.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تطبيقات الذكاء التوليدي المتقدمة: الضبط الدقيق، الوسائط المتعددة، والسلامة.

### ب) مصادر إضافية مختارة
- [NIST — AI Risk Management Framework (AI RMF 1.0)](https://www.nist.gov/itl/ai-risk-management-framework) — الإطار القياسي لقياس التحيز والسلامة ومخاطر أنظمة الذكاء الاصطناعي.
- [Perspective API — Safety & Fairness Evaluation Concepts](https://developers.perspectiveapi.com/s/about-the-api) — مبادئ قياس السمية والتحيز في تقييم النماذج اللغوية.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — Building Trustworthy AI: Avoid Model Drift](https://www.youtube.com/watch?v=4gC3oueK9Gc) *(EN)* — *رصد التحيز ومراجعة سلامة المخرجات اللغوية.*
- [IBM Technology — How Prompt Injection Becomes AI Malware](https://www.youtube.com/watch?v=K68sqG18270) *(EN)* — *اختبار مرونة الأنظمة أمام الاستخدام غير المقصود.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال فاحص السلامة وتسرّب البيانات الشخصية (`PII`)، ثم يقارن نموذجاً متحيزاً ضد اللهجة الخليجية (`FAIL_BIAS_GATE`) بنموذج متوازن (`PASS`).

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/safety_and_bias_evaluator.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة منقّح PII وكشف تسرب الهوية الوطنية السعودية (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم سبب ضرورة تفكيك نتائج التقييم حسب اللهجات واللغات.
- [ ] التمييز بين الرفض الصحيح لطلب ضار والرفض الكاذب (`FRR`) لطلب سليم.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/safety_and_bias_evaluator.py`](examples/safety_and_bias_evaluator.py) وإتمام [`assignment.md`](assignment.md).
- [ ] الاستعداد لتتويج المستوى عبر [مشروع المستوى المتقدم](../project-fine-tuned-llm-with-evaluation/README.md).

---

[⬅️ المحطة السابقة](../14-multimodal-generation-overview/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../../level-4-professional/16-llm-system-architecture/README.md)
