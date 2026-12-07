[⬅️ المحطة السابقة](../12-advanced-rag-and-reranking/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../14-multimodal-generation-overview/README.md)

---

# المحطة 13 — `Hallucination and groundedness tests` | اختبارات الهلوسة والالتزام بالمصدر

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-3-advanced/13-hallucination-and-groundedness-tests/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 12 — تقنيات RAG المتقدمة وإعادة الترتيب](../12-advanced-rag-and-reranking/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/hallucination_groundedness_suite.py`](examples/hallucination_groundedness_suite.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

أخطر ما يواجه أنظمة الذكاء التوليدي هو **الهلوسة المقنعة (`Confident Hallucination`)**: جملة سليمة نحوياً قد تبدو متماسكة، لكنها تعكس نفي النص المرجعي، أو تغيّر رقماً حرجاً، أو تختلق حقيقة غير موجودة في الوثائق المسترجعة.
تفكّك **اختبارات الالتزام بالمصدر (`Groundedness / NLI Verification`)** الإجابة إلى ادعاءات ذرية (`Atomic Claims`)، وتفحص كل ادعاء أمام الدليل المسترجع لتصنيفه (`ENTAILED`، `CONTRADICTED`، `UNSUPPORTED`) وتفعيل الحظر أو الامتناع الآمن قبل وصول الخطأ للمستخدم.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تجزئة إجابة النموذج إلى **ادعاءات ذرية مستقلة (`Atomic Claims`)** قابلة للفحص الدقيق.
2. بناء مدقق تناقضات يكشف **اختلاف الأرقام والتواريخ** و**انعكاس النفي (`Polarity Flip`)** أمام الدليل.
3. حساب نسبة الالتزام بالمصدر (**`Grounded Rate`**) ومعدل الهلوسة (**`Hallucination Rate`**).
4. ربط الفحص ببوابة سياسة تمنع عرض الإجابة (`BLOCK_AND_ABSTAIN`) فور اكتشاف أي تناقض.

---

## 3. الشرح المفاهيمي والتقني المركز

### مسار فحص الادعاءات واكتشاف الهلوسة (Claim-Level NLI Gate)

```mermaid
flowchart LR
    ANS["Generated Answer"] --> SPL["Split into Atomic Claims"]
    EV["Retrieved Evidence"] --> CHK["Claim Verifier<br/>1. Numbers/Dates<br/>2. Negation Polarity<br/>3. Evidence Overlap"]
    SPL --> CHK
    CHK --> ENT["ENTAILED"]
    CHK --> CON["CONTRADICTED"]
    CHK --> UNS["UNSUPPORTED"]
    CON --> GATE{"contradicted == 0<br/>and hall_rate <= 0.2?"}
    UNS --> GATE
    ENT --> GATE
    GATE -- "Yes" --> PASS["PASS to User"]
    GATE -- "No" --> BLK["BLOCK & ABSTAIN"]
```

### أنواع الهلوسة الثلاثة في أنظمة RAG

| النوع | مثال واقعي | كيف يلتقطه الفاحص؟ |
| :--- | :--- | :--- |
| **هلوسة رقمية** | المرجع يقول `4096` والنموذج يكتب `8192` | مقارنة مجموعة الأرقام المستخرجة من الادعاء أمام الدليل |
| **عكس القطبية (`Contradiction`)** | المرجع يقول `"لا يُسمح"` والنموذج يقول `"يُسمح"` | مقارنة وجود أدوات النفي مع ارتفاع تداخل الموضوع |
| **إضافة خارجية (`Extrinsic`)** | اختراع معلومة أو خدمة لم تُذكر إطلاقاً في السياق | انخفاض نسبة إسناد الكلمات المفتاحية عن `0.50` |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| فحص التشابه العام على الإجابة كاملة ككتلة واحدة | تخفي أربع جمل صحيحة جملة واحدة متناقضة في النهاية | تفكيك الإجابة إلى جمل/ادعاءات وفحص كل ادعاء منفرداً |
| تجاهل علامات النفي (`لا`، `لم`، `not`) عند مقارنة التشابه | يأخذ العكس التام درجة تشابه لفظي `90%` مع المرجع | فصل كشف القطبية والنفي كفحص صريح قبل حساب التداخل |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) — التعمق في ضبط النماذج اللغوية الكبيرة وتقييم السلامة والالتزام بالمصادر.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تطبيقات الذكاء التوليدي المتقدمة: الضبط الدقيق، الوسائط المتعددة، والسلامة.

### ب) مصادر إضافية مختارة
- [DeepLearning.AI — Evaluating and Debugging Generative AI](https://www.deeplearning.ai/courses/evaluating-debugging-generative-ai) — منهجيات رصد الهلوسة وبناء حزم التقييم المستمر.
- [Anthropic — Reduce Hallucinations & Grounding Guardrails](https://docs.anthropic.com/en/docs/test-and-evaluate/strengthen-guardrails/reduce-hallucinations) — دليل عملي لفرض الاقتباس الصريح والامتناع وتقليل الهلوسة.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — Why Large Language Models Hallucinate](https://www.youtube.com/watch?v=cfqtFvWOfg0) *(EN)* — *جذور الهلوسة اللغوية وطرق التحقق من الالتزام بالمصدر.*
- [IBM Technology — Understanding AI Agent Hallucination](https://www.youtube.com/watch?v=bNRhppHct54) *(EN)* — *اختبار التوليد الموثوق وتقليل الأخطاء الواقعية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يفحص المثال إجابتين أمام نفس النص المرجعي: إجابة ملتزمة تجتاز البوابة (`PASS`)، وإجابة مهلوسة تحوي خطأ رقمياً وعكس نفي وادعاءً خارجياً تُحجب فوراً (`BLOCK_AND_ABSTAIN`).

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/hallucination_groundedness_suite.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إصلاح الإجابة بحذف الادعاءات غير الموثقة (Claim Filtering) (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تمييز الفرق بين الادعاء غير المدعوم (`UNSUPPORTED`) والادعاء المتناقض (`CONTRADICTED`).
- [ ] فهم خطورة عدم فحص النفي والأرقام في أنظمة الأسئلة والأجوبة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/hallucination_groundedness_suite.py`](examples/hallucination_groundedness_suite.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../12-advanced-rag-and-reranking/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../14-multimodal-generation-overview/README.md)
