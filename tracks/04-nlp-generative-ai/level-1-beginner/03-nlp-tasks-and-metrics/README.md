[⬅️ المحطة السابقة](../02-text-representations-and-embeddings/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../04-language-models-basics/README.md)

---

# المحطة 03 — `NLP tasks and metrics` | مهام معالجة اللغة ومقاييس تقييمها

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-1-beginner/03-nlp-tasks-and-metrics/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 02 — تمثيلات النصوص والتضمينات](../02-text-representations-and-embeddings/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/nlp_evaluation_metrics.py`](examples/nlp_evaluation_metrics.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تختلف مهام معالجة اللغة الطبيعية بين **التصنيف واستخراج الكيانات** و**التلخيص والترجمة** و**النمذجة اللغوية**، ولكل مهمة مقياس تقييم مناسب.
استخدام مقياس خاطئ (مثل الاكتفاء بمقياس `Accuracy` على بيانات غير متوازنة أو `Exact Match` على التلخيص) يخفي أعطال النموذج في الإنتاج؛ لذا تبني هذه المحطة مقاييس `Macro-F1` و`BLEU` و`ROUGE-L` و`Perplexity` عملياً من الصفر.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. ربط كل مهمة NLP رئيسية بمقياس التقييم المناسب لها (`Macro-F1`، `BLEU`، `ROUGE-L`، `Perplexity`).
2. حساب الدقة والاستدعاء و**`Macro-F1`** واكتشاف إخفاق الفئات النادرة الذي تخفيه `Accuracy`.
3. تنفيذ مقاييس التشابه التوليدي **`BLEU-N`** (مع معامل الإيجاز `Brevity Penalty`) و**`ROUGE-L`** عبر أطول سلسلة فرعية مشتركة (`LCS`).
4. حساب **`Perplexity`** وفهم علاقته العكسية بثقة النموذج اللغوي في التنبؤ بالتسلسل.

---

## 3. الشرح المفاهيمي والتقني المركز

### خريطة اختيار مقياس التقييم حسب مهمة NLP

```mermaid
flowchart TD
    TASK["مهمة معالجة اللغة (NLP Task)"] --> CLS["تصنيف نصوص / نوايا"]
    TASK --> NER["استخراج كيانات (NER)"]
    TASK --> SUM["تلخيص وترجمة آلية"]
    TASK --> LM["نموذج لغوي توليدي"]
    CLS --> M1["Macro-F1 + Confusion Matrix"]
    NER --> M2["Entity-level Precision / Recall / F1"]
    SUM --> M3["BLEU-N + ROUGE-L (LCS)"]
    LM --> M4["Perplexity = exp(-mean log p)"]
```

### متى نختار كل مقياس؟

| المهمة | المقياس الموصى به | ماذا يقيس فعلاً؟ |
| :--- | :--- | :--- |
| **التصنيف غير المتوازن** | `Macro-F1` | يعطي وزناً متساوياً لكل فئة مهما قلّت عيناتها |
| **الترجمة الآلية** | `BLEU` | دقة تراكب المقاطع (`n-grams`) مع عقوبة الطول القصير |
| **التلخيص الاستخلاصي/التوليدي** | `ROUGE-L` | مدى استرجاع التسلسل المعنوي للمرجع عبر `LCS` |
| **النمذجة اللغوية** | `Perplexity` | متوسط عدد الخيارات المتوقعة لكل رمز (`أقل = أفضل`) |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| التفاخر بدقة `95%` على بيانات تحوي `95%` فئة واحدة | النموذج يتجاهل فئة الحالات الحرجة تماماً (`F1 = 0`) | فرض `Macro-F1` وتقرير تفصيلي لكل فئة (`per_class`) |
| الاعتماد على `BLEU` وحده لتقييم إجابات مفتوحة | يعاقب الصياغات الصحيحة التي تستخدم مرادفات مختلفة | الجمع بين `ROUGE-L` والتقييم الدلالي أو التحقق من الوقائع |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) — التأسيس الشامل لمعالجة اللغات الطبيعية من المتجهات والاحتمالات إلى المحولات.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — سلسلة عملية لبناء تطبيقات الذكاء التوليدي وهندسة الأوامر ونشر النماذج.

### ب) مصادر إضافية مختارة
- [Hugging Face — Evaluate Library Documentation](https://huggingface.co/docs/evaluate/index) — مرجع تطبيقي شامل لمقاييس `BLEU` و`ROUGE` و`F1` و`Perplexity`.
- [Jurafsky & Martin — Speech and Language Processing (SLP3)](https://web.stanford.edu/~jurafsky/slp3/) — التفصيل الرياضي لمقاييس التقييم الاحتمالية والتطابق النصي.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — The Confusion Matrix](https://www.youtube.com/watch?v=Kdsp6soqA7o) *(EN)* — *مقاييس تقييم مهام التصنيف واستخراج الكيانات.*
- [StatQuest — Naive Bayes, Clearly Explained](https://www.youtube.com/watch?v=O2L2Uv9pdDA) *(EN)* — *تصنيف النصوص الإحصائي وتقييم جودته عملياً.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحسب المثال جميع المقاييس الأربعة برمجياً (`Macro-F1`، `BLEU-2`، `ROUGE-L`، `Perplexity`) على أمثلة عربية وإنجليزية مع مقارنة الحالات الجيدة بالرديئة.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/nlp_evaluation_metrics.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة مقياس Token-F1 لإجابات الأسئلة (QA) (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم سبب هبوط `Macro-F1` عند فشل النموذج في الفئات الأقل عدداً.
- [ ] تمييز دور معامل الإيجاز (`Brevity Penalty`) في `BLEU` مقابل `LCS` في `ROUGE-L`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/nlp_evaluation_metrics.py`](examples/nlp_evaluation_metrics.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../02-text-representations-and-embeddings/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../04-language-models-basics/README.md)
