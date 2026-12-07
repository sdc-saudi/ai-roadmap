[⬅️ المحطة السابقة](../04-language-models-basics/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../../level-2-intermediate/06-transformer-nlp-pipelines/README.md)

---

# المحطة 05 — `Prompting and model usage` | هندسة الأوامر واستخدام النماذج

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-1-beginner/05-prompting-and-model-usage/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 04 — أساسيات النماذج اللغوية](../04-language-models-basics/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/prompt_patterns_evaluator.py`](examples/prompt_patterns_evaluator.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تحديد صياغة التوجيه (`Prompt Engineering`) يحوّل النموذج اللغوي من أداة تخمين غير متوقعة إلى مكون برمجي منضبط.
بدلاً من كتابة أوامر غامضة وتعديلها عشوائياً، تعتمد الهندسة الاحترافية للأوامر على أنماط واضحة (**`Zero-Shot`**، **`Few-Shot`**، **`Chain-of-Thought`**، والفواصل الصريحة `<ticket>`، وإلزام تنسيق **`JSON`**) وقياس أثر كل نمط كمياً على مجموعة اختبار ثابتة.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. التفريق العملي بين **`Zero-Shot`** و**`Few-Shot`** و**`Chain-of-Thought + Role`** في الدقة وتكلفة الرموز.
2. استخدام الفواصل الصريحة (`Delimiters` مثل `<ticket>...</ticket>`) لعزل مدخلات المستخدم عن التعليمات.
3. بناء مقيّم أوامر غير متصل (`Prompt Strategy Evaluator`) يقيس الدقة ومعدل الالتزام بالمخطط (`Schema`).
4. اتخاذ قرار هندسي يوازن بين جودة الإخراج وطول الأمر (`Token Cost`).

---

## 3. الشرح المفاهيمي والتقني المركز

### مقارنة أنماط هندسة الأوامر الأربعة

```mermaid
flowchart LR
    P0["Zero-Shot<br/>تعليمة قصيرة بدون أمثلة"] --> P1["Few-Shot<br/>إرفاق 2-3 أمثلة موحدة"]
    P1 --> P2["CoT + Delimiters + JSON<br/>دور + تحليل متدرج + فواصل + عقد JSON"]
    P2 --> EVAL["Prompt Evaluator<br/>Accuracy · Schema Rate · Token Cost"]
```

### دليل اختيار نمط التوجيه المناسب

| النمط | متى يُستخدم؟ | التكلفة بالرموز | ثبات التنسيق |
| :--- | :--- | :---: | :---: |
| **`Zero-Shot`** | مهام بسيطة جداً أو تلخيص سريع غير مهيكل | منخفضة | ضعيف |
| **`Few-Shot`** | توحيد الأسلوب أو التصنيف بين فئات متقاربة | متوسطة | جيد |
| **`CoT + Role + JSON`** | قرارات متعددة الخطوات أو تكامل مع برمجيات خلفية | أعلى نسبياً | ممتاز |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| دمج نص المستخدم مباشرة داخل نص التعليمات بدون فواصل | يسهل حقن الأوامر أو التباس التعليمات مع النص | تغليف المدخلات بوسوم مثل `<ticket>...</ticket>` |
| تعديل المطالبة (`Prompt`) بناءً على مثال واحد فقط نجح أو فشل | تتحسن حالة وتنهار 10 حالات أخرى صامتة | قياس أي تعديل على مجموعة تقييم ثابتة (`Eval Set`) |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [ChatGPT Prompt Engineering for Developers](https://www.deeplearning.ai/courses/chatgpt-prompt-eng) — المصدر العملي الأساسي لأنماط كتابة الأوامر والفواصل والتفكير المتسلسل.
- [Natural Language Processing Specialization](https://www.deeplearning.ai/specializations/natural-language-processing) — السلسلة التأسيسية لبناء أنظمة معالجة اللغة الطبيعية والنماذج التوليدية.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — سلسلة عملية لبناء تطبيقات الذكاء التوليدي وهندسة الأوامر ونشر النماذج.

### ب) مصادر إضافية مختارة
- [Anthropic — Prompt Engineering Overview](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview) — أفضل الممارسات لاستخدام وسوم XML والأمثلة والتحكم في المخرجات.
- [OpenAI — Prompt Engineering Guide](https://platform.openai.com/docs/guides/prompt-engineering) — الاستراتيجيات الست الرسمية لرفع دقة النماذج اللغوية الكبيرة.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — 4 Methods of Prompt Engineering](https://www.youtube.com/watch?v=1c9iyoVIwDs) *(EN)* — *أربعة أساليب عملية لهندسة الأوامر وتوجيه النموذج.*
- [Coursera — Prompt Engineering: A Beginners Guide](https://www.youtube.com/watch?v=OeVzbJ6XwYs) *(EN)* — *بناء قوالب أوامر فعّالة للتلخيص والتصنيف والاستخراج.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يقارن المثال ثلاث استراتيجيات توجيه (`zero_shot`، `few_shot`، `cot_json`) على تذاكر عربية وإنجليزية ويطبع جدول الدقة والالتزام بالمخطط (`Schema`) ومتوسط الكلمات.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/prompt_patterns_evaluator.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة فئة جديدة واختبار مقاومة حقن الأوامر (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز بين تحسن الدقة وتحسن التزام التنسيق عند الانتقال إلى `Few-Shot` و`CoT + JSON`.
- [ ] استخدام الفواصل `<ticket>` لعزل النص القادم من المستخدم.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/prompt_patterns_evaluator.py`](examples/prompt_patterns_evaluator.py) وإتمام [`assignment.md`](assignment.md).
- [ ] الاستعداد لتتويج المستوى عبر [مشروع المستوى المبتدئ](../project-text-classifier-or-summarizer/README.md).

---

[⬅️ المحطة السابقة](../04-language-models-basics/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../../level-2-intermediate/06-transformer-nlp-pipelines/README.md)
