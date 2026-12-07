[⬅️ المحطة السابقة](../09-rag-fundamentals/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../../level-3-advanced/11-fine-tuning-peft-and-lora/README.md)

---

# المحطة 10 — `Generation evaluation` | تقييم جودة النصوص المولّدة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-2-intermediate/10-generation-evaluation/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 09 — أساسيات التوليد المعزز بالاسترجاع (RAG)](../09-rag-fundamentals/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/generation_eval_harness.py`](examples/generation_eval_harness.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في الأنظمة التوليدية لا توجد إجابة وحيدة بصياغة حرفية واحدة؛ فقد تكون الإجابة صحيحة وموثّقة دون أن تطابق النص المرجعي كلمة بكلمة.
لذا يعتمد **تقييم التوليد (`Generation Evaluation`)** على تفكيك الجودة إلى أبعاد مستقلة: **الصلة بالسؤال (`Relevance`)**، **الالتزام بالمصدر (`Faithfulness`)**، **الإيجاز (`Conciseness`)**، و**المقارنة الزوجية (`Pairwise Win-Rate`)** بين نسختين من النظام أو المطالبة (`Prompt`) قبل الترقية.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. فهم أبعاد تقييم النصوص المولّدة: `Relevance`، `Faithfulness`، `Conciseness`.
2. بناء حزمة تقييم آلية (`Eval Harness`) تقارن مخرجات نموذجين كمياً عبر أوزان موحدة.
3. حساب **معدل الفوز الزوجي (`Pairwise Win-Rate`)** مع معالجة حالات التعادل (`Tie Margin`).
4. استخدام بوابة التقييم لاكتشاف الإجابات الإنشائية المطوّلة التي تضيف ادعاءات خارج المصدر.

---

## 3. الشرح المفاهيمي والتقني المركز

### أبعاد تقييم التوليد والمقارنة الزوجية

```mermaid
flowchart LR
    Q["Query + Reference Context"] --> A["Model A Output"]
    Q --> B["Model B Output"]
    A --> MET["Relevance (0.30) + Faithfulness (0.50) + Conciseness (0.20)"]
    B --> MET
    MET --> WIN["Pairwise Comparison -> Win-Rate & Regression Gate"]
```

### لماذا نعطي `Faithfulness` الوزن الأكبر (`50%`)؟
إجابة مطلقة الطلاقة وثيقة الصلة ظاهرياً لكنها تخترع حقائق غير موجودة في السياق تُعد **فاشلة خطيرة** في أنظمة الدعم والشركات؛ بينما يكشف معامل الالتزام بالمصدر نسبة الكلمات/الادعاءات المسندة فعلياً للسياق.

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تقييم الذكاء التوليدي بالانطباع اليدوي (`Vibes Eval`) | تمر تراجعات خطيرة عند تحديث النموذج أو المطالبة (`Prompt`) | تشغيل حزمة تقييم آلية ثابتة (`CI Eval`) مع كل تغيير |
| مكافأة الإجابات الطويلة تلقائياً (`Verbosity Bias`) | يتفوق نموذج ثرثار يكرر الكلام ويضيف هلوسات | تضمين معامل الإيجاز (`Conciseness`) وعتبة الطول المثالي |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Evaluating and Debugging Generative AI](https://www.deeplearning.ai/courses/evaluating-debugging-generative-ai) — الدورة العملية لتصميم مقاييس التقييم وتتبع تجارب النماذج التوليدية.
- [Natural Language Processing Specialization](https://www.deeplearning.ai/specializations/natural-language-processing) — المبادئ التطبيقية لخطوط المعالجة العصبية والاسترجاع والتقييم.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تصميم واجهات النماذج اللغوية وتطبيقات `RAG` وتقييم المخرجات.

### ب) مصادر إضافية مختارة
- [Ragas — Evaluation Framework for RAG & GenAI](https://docs.ragas.io/) — التعريف المرجعي لمقاييس Faithfulness وAnswer Relevance.
- [EleutherAI — lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) — منصة القياس المعياري المفتوحة للنماذج اللغوية الكبيرة.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — Why Large Language Models Hallucinate](https://www.youtube.com/watch?v=cfqtFvWOfg0) *(EN)* — *معايير تقييم جودة التوليد واكتشاف الإجابات المختلقة.*
- [freeCodeCamp.org — Production RAG with LangChain & Vector DBs](https://www.youtube.com/watch?v=mHxLXzYjQRE) *(EN)* — *أتمتة اختبارات التقييم والمقارنة في أنظمة التوليد.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يقارن المثال نظامين (`Model A` الثرثار غير الملتزم مقابل `Model B` الموجز الموثّق) ويحسب الدرجات التفصيلية ومعدل الفوز الزوجي `Pairwise Win-Rate`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/generation_eval_harness.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة بوابة منع التراجع (Regression Gate) ومؤشر التلفيق (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تمييز الفرق بين `Relevance` (علاقة بالسؤال) و`Faithfulness` (إسناد بالسياق).
- [ ] تفسير حساب `Pairwise Win-Rate` مع هامش التعادل.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/generation_eval_harness.py`](examples/generation_eval_harness.py) وإتمام [`assignment.md`](assignment.md).
- [ ] الاستعداد لتتويج المستوى عبر [مشروع المستوى المتوسط](../project-grounded-rag-assistant/README.md).

---

[⬅️ المحطة السابقة](../09-rag-fundamentals/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../../level-3-advanced/11-fine-tuning-peft-and-lora/README.md)
