[⬅️ المحطة السابقة](../02-model-apis-tokens-and-context/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../04-ai-ux-and-error-handling/README.md)

---

# المحطة 03 — `Prompt design & structured output` | هندسة الأوامر والمخرجات المهيكلة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/01-ai-engineering/level-1-beginner/03-prompt-design-and-structured-output/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 02 — واجهات النماذج والرموز](../02-model-apis-tokens-and-context/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/structured_extractor.py`](examples/structured_extractor.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في التطبيقات البرمجية الحقيقية، لا يكفي أن يجيب النموذج بفقرة نصية جميلة؛ فالكود الذي يلي استدعاء النموذج يحتاج **بيانات مهيكلة (`Structured Output / JSON`)** ذات مفاتيح وأنواع ثابتة لتخزينها في قاعدة بيانات أو استدعاء دالة أخرى.  
إتقان تصميم الأمر الهندسي (`Prompt`) المنظم مع فرض عقد `JSON Schema` وحلقة إصلاح ذاتي محدودة (`Bounded Repair Retry`) يحوّل النماذج اللغوية من أداة دردشة غير متوقعة إلى مكوّن برمجي موثوق.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. كتابة أوامر (`Prompts`) مهيكلة تفصل بوضوح بين الدور (`Role`)، المهمة، القيود، والأمثلة (`Few-Shot Examples`)، والمدخلات المحصورة (`Delimiters`).
2. استخراج وتنظيف مخرجات `JSON` حتى عند إحاطتها بعلامات Markdown مثل ```` ```json ````.
3. فرض التحقق الصارم من المفاتيح والأنواع والقيم المسموحة (`Enums & Bounds`) بعد استجابة النموذج.
4. بناء حلقة إصلاح ذاتي بمحاولة واحدة (`1-Retry Error Feedback`) تُمرر فيها رسالة خطأ التحقق للنموذج ليصحح المخرج.

---

## 3. الشرح المفاهيمي والتقني المركز

### دورة الاستخراج المهيكل والتحقق وإصلاح الخطأ

```mermaid
flowchart LR
    IN["Raw Text + JSON Schema"] --> LLM["1. Model Call"]
    LLM --> PARSE["2. Extract & Parse JSON"]
    PARSE --> VAL{"3. Schema & Enum Valid?"}
    VAL -- "Yes" --> OK["Typed Dict / Record"]
    VAL -- "No (Attempt 1)" --> FIX["4. Retry with Validation Error"]
    FIX --> PARSE
    VAL -- "No (Max Retries)" --> FB["Safe Fallback / Error"]
```

### مكونات الأمر الهندسي الموثوق (`Prompt`)

| المكوّن | الهدف الهندسي | مثال مختصر |
| :--- | :--- | :--- |
| **Role & Objective** | تحديد الدور والمخرج المطلوب بدقة | `Extract ticket metadata into JSON only.` |
| **Strict Schema + Enums** | حصر المفاتيح والقيم المسموحة | `priority in ["low", "medium", "high"]` |
| **Few-Shot Examples** | توضيح الحالات الحدية بالقدوة لا بالشرح الطويل | مثال إدخال عربي + مخرج JSON مثالي |
| **Delimiters** | عزل نص المستخدم عن تعليمات النظام | إحاطة النص بوسم `<ticket>...</ticket>` |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | الحل الهندسي الصحيح |
| :--- | :--- | :--- |
| الاعتماد على عبارة `"Return JSON only"` بدون Schema Validator | يتسلل نص إضافي أو قيمة `priority="urgent"` غير متوقعة | استخدام `Structured Outputs / JSON Schema` مع فحص برمجي صارم |
| إطلاق حلقة Retry غير محدودة عند فشل التحقق | استهلاك متكرر للرموز وتأخير طويل عند تعطل التنسيق | حصر الإصلاح في `1–2` محاولة كحد أقصى مع تمرير سبب الخطأ الدقيق |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Getting Structured LLM Output](https://www.deeplearning.ai/courses/getting-structured-llm-output) — مساق متخصص في فرض العقود المهيكلة والتحقق من مخرجات النماذج.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — دروس هندسة الأوامر (`Prompt Engineering Fundamentals`).
- [Building Systems with the ChatGPT API](https://www.deeplearning.ai/short-courses/building-systems-with-the-chatgpt-api/) — فصل عزل المدخلات والتصنيف المهيكل.

### ب) مصادر إضافية مختارة
- [OpenAI — Structured Outputs Guide](https://platform.openai.com/docs/guides/structured-outputs) — شرح تفصيلي لفرض JSON Schema بنسبة التزام عالية.
- [Prompting Guide — Few-Shot & Delimiters](https://www.promptingguide.ai/) — مرجع عملي لأنماط صياغة الأوامر وتقييمها.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — 4 Methods of Prompt Engineering](https://www.youtube.com/watch?v=1c9iyoVIwDs) *(EN)* — *استراتيجيات صياغة الأوامر وضبط سلوك المخرجات.*
- [Coursera — Prompt Engineering: A Beginners Guide](https://www.youtube.com/watch?v=OeVzbJ6XwYs) *(EN)* — *تطبيقات عملية لتصميم الأوامر والحصول على نتائج مهيكلة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال محرك استخراج مهيكل (`StructuredExtractor`) يستخرج بيانات التذاكر العربية والإنجليزية، وينظّف علامات ```` ```json ````، ويكشف الحقول الناقصة أو خارج القائمة، ثم يشغّل محاولة إصلاح ذاتي واحدة بتغذية الخطأ للنموذج.

1. التشغيل التفاعلي على Colab عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي:
   ```bash
   python3 examples/structured_extractor.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة حقل `language` واختبار الفشل المتعمد (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تصميم أوامر تفصل التعليمات عن المدخلات وتحدّد المخرج وفق `Schema` وأمثلة `Few-Shot`.
- [ ] تنظيف سلاسل JSON المغلفة بعلامات Markdown والتحقق من الأنواع والقيم المسموحة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/structured_extractor.py`](examples/structured_extractor.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../02-model-apis-tokens-and-context/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../04-ai-ux-and-error-handling/README.md)
