[⬅️ المحطة السابقة](../07-ner-classification-and-summarization/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../09-rag-fundamentals/README.md)

---

# المحطة 08 — `LLM APIs and structured output` | واجهات النماذج اللغوية والمخرجات المهيكلة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-2-intermediate/08-llm-apis-and-structured-output/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 07 — استخراج الكيانات والتصنيف والتلخيص](../07-ner-classification-and-summarization/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/structured_llm_adapter.py`](examples/structured_llm_adapter.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

التطبيقات البرمجية وقواعد البيانات لا تقبل نصاً إنشائياً حراً من النموذج اللغوي؛ بل تتطلب **مخرجات مهيكلة (`Structured Output`)** بصيغة `JSON` مطابقة لعقد بيانات محدد (`Schema`).
تبني هذه المحطة محوّلاً موحداً لواجهة النموذج (`LLM Adapter`) مع أداة تنظيف أسوار `Markdown` (` ```json `)، ومدقق أنواع وحدود صارم، وحلقة إعادة محاولة وإصلاح (`Retry-with-Error-Feedback`) تعالج أخطاء النموذج العرضية تلقائياً.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. فصل استدعاء النموذج اللغوي خلف واجهة `Protocol` موحدة تدعم وضع `Offline Mock` ومفتاح API الحقيقي عند توفره.
2. تنظيف استجابات النموذج من علامات ` ```json ` المحيطة قبل التحليل البرمجي.
3. كتابة مدقق **`JSON Schema`** يتحقق من الحقول الإلزامية، أنواع البيانات، القيم المسموحة (`Enums`)، والنطاقات الرقمية.
4. بناء حلقة **إصلاح وتصحيح (`Retry Repair Loop`)** ترسل رسالة الخطأ المحددة للنموذج لإصلاح الإخراج تلقائياً.

---

## 3. الشرح المفاهيمي والتقني المركز

### دورة التحقق من المخرجات المهيكلة وإصلاحها

```mermaid
flowchart LR
    IN["User Input"] --> API["LLMAdapter (Mock / Live Key)"]
    API --> PARSE["Strip Markdown Fences + json.loads"]
    PARSE --> VAL{"Schema Validator<br/>Types · Enums · Range"}
    VAL -- "Valid" --> OUT["Typed Dict / Telemetry (repaired=bool)"]
    VAL -- "Invalid & Retries Left" --> API
    VAL -- "Max Retries Exceeded" --> ERR["Controlled RuntimeError"]
```

### لماذا تفشل استدعاءات JSON في الإنتاج؟
1. **إحاطة النص بأسوار Markdown:** كثير من النماذج تكتب ```` ```json ... ``` ```` رغم طلب JSON خام.
2. **هلوسة قيم خارج القائمة:** إرجاع قيمة `intent: "unknown"` غير موجودة في `ALLOWED_INTENTS`.
3. **خروج الأرقام عن النطاق:** إرجاع `confidence: 1.45` بدلاً من نسبة بين `0.0` و`1.0`.

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| استدعاء `json.loads()` مباشرة دون مدقق أنواع وحدود | ينجح التحليل رغم نقص حقل جوهري أو نوع خاطئ ثم ينهار التطبيق لاحقاً | تمرير الكائن على `validate_nlp_schema()` بعد التحليل مباشرة |
| إعادة المحاولة بدون إرسال سبب الفشل للنموذج | يكرر النموذج الخطأ نفسه في المحاولة الثانية | تمرير `repair_error` الدقيق في رسالة التصحيح |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Microsoft — Generative AI for Beginners (18 videos)](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — دروس عملية في استهلاك واجهات النماذج اللغوية وإخراج JSON المهيكل.
- [Natural Language Processing Specialization](https://www.deeplearning.ai/specializations/natural-language-processing) — المبادئ التطبيقية لخطوط المعالجة العصبية والاسترجاع والتقييم.

### ب) مصادر إضافية مختارة
- [OpenAI — Structured Outputs Guide](https://platform.openai.com/docs/guides/structured-outputs) — الدليل العملي لفرض المخططات الصارمة (`JSON Schema`) في استجابات النماذج.
- [Anthropic — Structured JSON & Tool Use Patterns](https://docs.anthropic.com/en/docs/build-with-claude/tool-use/overview) — استخدام تعريف الأدوات والمخطط (`Schema`) لضمان موثوقية الإخراج.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Development with LLMs (OpenAI, Agents, Chroma)](https://www.youtube.com/watch?v=xZDB1naRUlk) *(EN)* — *توظيف واجهات النماذج اللغوية لضمان مخرجات JSON منظمة.*
- [freeCodeCamp.org — APIs for Beginners (Full Course)](https://www.youtube.com/watch?v=WXsD0ZgxjRw) *(EN)* — *تصميم الاتصالات البرمجية الآمنة وإدارة حدود الاستدعاء.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحاكي المثال استدعاء واجهة LLM يفشل في المحاولة الأولى بسبب مخرجات محاطة بوسوم `Markdown` وقيمة `confidence` غير صالحة، ثم يُصلح الإخراج تلقائياً في المحاولة الثانية.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/structured_llm_adapter.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة فحص الحد الأقصى للكيانات وحالة الفشل التام (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم آلية إزالة أسوار ```json قبل استدعاء `json.loads`.
- [ ] تتبع كيف يمرّر `StructuredOutputClient` سبب الخطأ الدقيق في محاولة الإصلاح.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/structured_llm_adapter.py`](examples/structured_llm_adapter.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../07-ner-classification-and-summarization/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../09-rag-fundamentals/README.md)
